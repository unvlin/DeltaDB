#!/usr/bin/env python3
"""
Experiment 8 v5 (Zero-Reject Transactional Correctness — Phase 1):
Eliminates BOTH remaining Round 5 transactional bugs (B11 & C04) and verifies:
  1. B11 Fix (Manifest-as-Commit-Point Protocol A):
     - Atomic manifest os.replace + fsync_dir is the single commit point.
     - Both recover_store_dir() and WALWriter(..., append_mode=True) verify the entire
       committed prefix [1..committed_lsn, 0..committed_end_offset] (raising
       CommittedWALCorruptionError on any missing/corrupt committed byte/frame) and
       deterministically truncate ANY partial OR complete uncommitted tail strictly beyond
       (committed_lsn, committed_end_offset) + durable_fsync BEFORE replaying or accepting writes.
     - Complete 9-Point Crash Recovery Fault-Injection Matrix (crash_9point_matrix):
       all 9 crash points recover cleanly with zero duplicate execution and max_abs_diff == 0.0.
  2. C04 Fix (Unified reopen_tenant_store(...) Restoring Full Lifecycle State):
     - Restores live state_packed, logical_version, high_watermark (max_seq), deleted tombstones,
       all valid MDC9-verified checkpoints, historical live sessions from verified WAL,
       committed_request_ids dedup map, and active WALWriter bound to current generation.
     - Passes ALL 4 r5-boundary.py cases (delete1, delete11, manifest, control) with 0.0 diff.
     - Passes Full Multi-Restart Lifecycle Chain:
       Write 1..20 (C10, C20 on disk) -> Delete 7 -> Cold Restart #1 -> Delete 11 -> Append 21 ->
       Compact (Gen 1 -> Gen 2) -> Cold Restart #2 -> Delete 1 -> Cold Restart #3 ->
       final state + C10 + C20 == ground truth skipping {1, 7, 11} with max_abs_diff == 0.0.
  3. Regression Guard:
     - Re-verifies ALL B01–B10 (plus B12, B13) core invariants with zero regressions.
"""

from __future__ import annotations

import argparse
import copy
import errno
import fcntl
import hashlib
import json
import os
import random
import struct
import tempfile
import threading
import time
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterator, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import zstandard as zstd

# Force CPU-only execution and bounded thread count
os.environ["CUDA_VISIBLE_DEVICES"] = ""
torch.set_num_threads(4)
try:
    torch.set_num_interop_threads(2)
except RuntimeError:
    pass

# ============================================================================
# Constants & Unified Binary Formats (MDW9 & MDC9)
# ============================================================================
ENCODER_LAYERS = 22
READER_LAYERS = 36
SLOTS = 8
D_LATENT = 512
PACKED_STATE_BYTES = ENCODER_LAYERS * SLOTS * D_LATENT * 4  # 360,448 B = 352 KiB
DEFAULT_MODEL_ID = "memdelta_surrogate_v5"

# MDW9 WAL frame format (36 bytes header):
#   magic(4s), version(H), op_type(H), tenant_id(Q), seq_or_sid(Q), raw_len(I), comp_len(I), crc32(I)
WAL_MAGIC = b"MDW9"
WAL_VERSION = 1
WAL_HEADER_NO_CRC_FMT = "<4sHHQQII"
WAL_HEADER_FMT = "<4sHHQQIII"
WAL_HEADER_NO_CRC_SIZE = struct.calcsize(WAL_HEADER_NO_CRC_FMT)  # 32
WAL_HEADER_SIZE = struct.calcsize(WAL_HEADER_FMT)                # 36

OP_WAL_DELTA = 1  # payload = zstd-compressed packed session delta q_t ([1,22,1,8,512] fp32)
OP_DELETE = 2     # payload = zstd-compressed <Q deleted 1-indexed session id k
OP_WAL_TEXT = 3   # payload = zstd-compressed UTF-8 conversation transcript
LEGAL_WAL_OPS = frozenset({OP_WAL_DELTA, OP_DELETE, OP_WAL_TEXT})

MAX_WAL_RAW_LEN = 64 * 1024 * 1024
MAX_WAL_COMP_LEN = 64 * 1024 * 1024

# MDC9 Checkpoint format (66 bytes header):
#   magic(4s), version(H), tenant_id(Q), ckpt_t(Q), state_version(Q), generation(Q),
#   max_seq(Q), model_id_hash(Q), raw_len(I), comp_len(I), crc32(I)
CKPT_MAGIC = b"MDC9"
CKPT_VERSION = 1
CKPT_HEADER_NO_CRC_FMT = "<4sHQQQQQQII"
CKPT_HEADER_FMT = "<4sHQQQQQQIII"
CKPT_HEADER_NO_CRC_SIZE = struct.calcsize(CKPT_HEADER_NO_CRC_FMT)  # 62
CKPT_HEADER_SIZE = struct.calcsize(CKPT_HEADER_FMT)                # 66

OUT_JSON_DEFAULT = Path(__file__).resolve().parent.parent / "results" / "exp8_v5_lifecycle.json"


# ============================================================================
# Exceptions
# ============================================================================
class CommittedWALCorruptionError(RuntimeError):
    """Raised when corruption or missing committed data is detected in WAL or manifest."""

    def __init__(
        self,
        lsn: int,
        seq_no: int,
        offset: int,
        expected_crc: int,
        actual_crc: int,
        reason: str,
    ) -> None:
        self.lsn = lsn
        self.seq_no = seq_no
        self.offset = offset
        self.expected_crc = expected_crc
        self.actual_crc = actual_crc
        self.reason = reason
        super().__init__(
            f"CommittedWALCorruptionError(lsn={lsn}, seq_no={seq_no}, offset={offset}, "
            f"reason={reason}, expected_crc=0x{expected_crc:08x}, actual_crc=0x{actual_crc:08x})"
        )


class StaleWALGenerationError(RuntimeError):
    """Raised when a WALWriter from an obsolete generation attempts to append or fsync."""

    def __init__(self, writer_gen: int, active_gen: int, reason: str = "stale_wal_generation") -> None:
        self.writer_gen = writer_gen
        self.active_gen = active_gen
        self.reason = reason
        super().__init__(f"StaleWALGenerationError(writer_gen={writer_gen}, active_gen={active_gen}, reason={reason})")


class SimulatedCrashError(RuntimeError):
    """Injected crash exception for deterministic crash-point testing (B09, B11)."""

    def __init__(self, point: str) -> None:
        self.point = point
        super().__init__(f"SimulatedCrashError(point={point})")


# ============================================================================
# Durable Low-Level I/O (B09, B10)
# ============================================================================
def write_all(
    fd: int,
    data: bytes,
    write_fn: Callable[[int, bytes], int] = os.write,
) -> int:
    """Loop until all bytes in `data` are written to `fd`."""
    view = memoryview(data)
    total = len(data)
    written = 0
    while written < total:
        n = write_fn(fd, bytes(view[written:]))
        if n <= 0:
            raise IOError(f"write_all made zero progress at offset {written}/{total}")
        written += n
    return written


def durable_fsync(
    fd: int,
    fsync_fn: Optional[Callable[[int], None]] = None,
) -> None:
    """Power-loss-safe fsync (os.fsync + F_FULLFSYNC on macOS)."""
    if fsync_fn is not None:
        fsync_fn(fd)
        return
    os.fsync(fd)
    if hasattr(fcntl, "F_FULLFSYNC"):
        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)


def fsync_dir(dir_path: Path) -> None:
    """Fsync parent directory after atomic rename or file creation."""
    fd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_id_hash64(model_id: str) -> int:
    digest = hashlib.sha256(model_id.encode("utf-8")).digest()
    return struct.unpack("<Q", digest[:8])[0]


def atomic_write_bytes(
    path: Path,
    data: bytes,
    write_fn: Callable[[int, bytes], int] = os.write,
    fsync_fn: Optional[Callable[[int], None]] = None,
    before_replace_hook: Optional[Callable[[], None]] = None,
    after_replace_hook: Optional[Callable[[], None]] = None,
) -> None:
    """Atomically write bytes via tmp file + write_all + durable_fsync + fsync_dir + os.replace + fsync_dir."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        write_all(fd, data, write_fn=write_fn)
        durable_fsync(fd, fsync_fn=fsync_fn)
    finally:
        os.close(fd)
    fsync_dir(path.parent)
    if before_replace_hook is not None:
        before_replace_hook()
    os.replace(tmp, path)
    fsync_dir(path.parent)
    if after_replace_hook is not None:
        after_replace_hook()


# ============================================================================
# Generation-Based Atomic CRC32-Protected Manifest (Single Commit Point — B11)
# ============================================================================
def _manifest_payload_crc(payload: Dict[str, Any]) -> int:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return zlib.crc32(canonical) & 0xFFFFFFFF


def make_default_manifest(
    generation: int = 1,
    K: int = 10,
    wal_mode: str = "delta_wal",
    writer_seed: int = 42,
    model_id: str = DEFAULT_MODEL_ID,
) -> Dict[str, Any]:
    return {
        "generation": generation,
        "wal_file": f"wal_gen_{generation:06d}.wal",
        "committed_lsn": 0,
        "committed_end_offset": 0,
        "K": K,
        "wal_mode": wal_mode,
        "writer_seed": writer_seed,
        "model_id": model_id,
        "valid_checkpoints": {},      # str(tenant_id) -> sorted list of valid ckpt_t
        "tenant_high_watermark": {},  # str(tenant_id) -> {"max_seq": int, "version": int}
        "deleted_keys": [],           # sorted list of [tenant_id, seq_or_sid]
        "committed_request_ids": {},  # str(tenant_id) -> {request_id: result_dict}
    }


def write_manifest(
    manifest_path: Path,
    payload: Dict[str, Any],
    write_fn: Callable[[int, bytes], int] = os.write,
    fsync_fn: Optional[Callable[[int], None]] = None,
    before_replace_hook: Optional[Callable[[], None]] = None,
    after_replace_hook: Optional[Callable[[], None]] = None,
) -> None:
    crc = _manifest_payload_crc(payload)
    envelope = {"payload": payload, "crc32": f"0x{crc:08x}"}
    raw = json.dumps(envelope, sort_keys=True, indent=2).encode("utf-8")
    atomic_write_bytes(
        manifest_path,
        raw,
        write_fn=write_fn,
        fsync_fn=fsync_fn,
        before_replace_hook=before_replace_hook,
        after_replace_hook=after_replace_hook,
    )


def load_manifest(manifest_path: Path) -> Dict[str, Any]:
    try:
        raw = manifest_path.read_bytes()
        envelope = json.loads(raw.decode("utf-8"))
        payload = envelope["payload"]
        expected_crc = int(envelope["crc32"], 16)
    except Exception as exc:
        raise CommittedWALCorruptionError(0, 0, 0, 0, 0, f"manifest_parse_error:{exc}") from exc
    actual_crc = _manifest_payload_crc(payload)
    if actual_crc != expected_crc:
        raise CommittedWALCorruptionError(0, 0, 0, expected_crc, actual_crc, "manifest_crc32_mismatch")
    return payload


# ============================================================================
# Zstd Codec Wrapper
# ============================================================================
class ZstdCodec:
    def __init__(self, level: int = 3) -> None:
        self.level = level
        self.version = ".".join(str(x) for x in zstd.ZSTD_VERSION)

    def compress(self, data: bytes) -> bytes:
        return zstd.ZstdCompressor(level=self.level).compress(data)

    def decompress(self, data: bytes) -> bytes:
        return zstd.ZstdDecompressor().decompress(data)


# ============================================================================
# Deterministic Surrogate DeltaWriter & LocalTextDeltaEncoder
# ============================================================================
def pack_state(h_unpacked: torch.Tensor, encoder_layers: int = ENCODER_LAYERS) -> torch.Tensor:
    return h_unpacked[:, :encoder_layers, :, :, :].contiguous()


def unpack_state(h_packed: torch.Tensor, reader_layers: int = READER_LAYERS) -> torch.Tensor:
    b, l_enc, one, slots, d = h_packed.shape
    if reader_layers == l_enc:
        return h_packed.contiguous()
    pad = torch.zeros((b, reader_layers - l_enc, one, slots, d), dtype=h_packed.dtype, device=h_packed.device)
    return torch.cat([h_packed, pad], dim=1).contiguous()


class DeltaWriter(nn.Module):
    def __init__(self, d_latent: int = D_LATENT, hidden: int = 356, seed: int = 42) -> None:
        super().__init__()
        self.seed = seed
        g = torch.Generator().manual_seed(seed)
        self.w_in = nn.Parameter(torch.randn(d_latent, hidden, generator=g, dtype=torch.float32) * 0.04)
        self.w_out = nn.Parameter(torch.randn(hidden, d_latent, generator=g, dtype=torch.float32) * 0.04)
        self.w_gate = nn.Parameter(torch.randn(2 * d_latent, d_latent, generator=g, dtype=torch.float32) * 0.04)
        self.b_gate = nn.Parameter(torch.zeros(d_latent, dtype=torch.float32))
        self.eval()

    def update(self, h: Optional[torch.Tensor], q: torch.Tensor) -> torch.Tensor:
        if h is None:
            h = torch.zeros_like(q)
        z = F.silu(torch.matmul(q, self.w_in))
        cand = torch.matmul(z, self.w_out)
        gate = torch.sigmoid(torch.matmul(torch.cat([h, q], dim=-1), self.w_gate) + self.b_gate)
        return (gate * h + (1.0 - gate) * cand).contiguous()


class LocalTextDeltaEncoder:
    def __init__(self, seed: int = 1337, vocab_buckets: int = 4096, emb_dim: int = 64) -> None:
        self.vocab_buckets = vocab_buckets
        self.emb_dim = emb_dim
        g = torch.Generator().manual_seed(seed)
        self.emb_table = torch.randn((vocab_buckets, emb_dim), generator=g, dtype=torch.float32) * 0.2
        self.proj_ls = torch.randn((emb_dim, ENCODER_LAYERS * SLOTS), generator=g, dtype=torch.float32) * 0.15
        self.proj_d = torch.randn((emb_dim, D_LATENT), generator=g, dtype=torch.float32) * 0.15
        self.mix_w = torch.randn((D_LATENT, D_LATENT), generator=g, dtype=torch.float32) * 0.04

    def encode_text_to_packed(self, transcript: str) -> torch.Tensor:
        tokens = transcript.split()
        if not tokens:
            tokens = ["<empty>"]
        idxs = [zlib.crc32(tok.encode("utf-8")) % self.vocab_buckets for tok in tokens]
        idx_t = torch.tensor(idxs, dtype=torch.long)
        with torch.no_grad():
            embs = self.emb_table.index_select(0, idx_t)
            n = embs.shape[0]
            q_len = max(1, n // 4)
            pooled_parts = []
            for qi in range(4):
                s = qi * q_len
                e = n if qi == 3 else min(n, (qi + 1) * q_len)
                chunk = embs[s:e] if s < e else embs[-1:]
                pooled_parts.append(chunk.mean(dim=0))
            h_vec = torch.stack(pooled_parts, dim=0)
            ls_feat = torch.matmul(h_vec, self.proj_ls)
            d_feat = F.silu(torch.matmul(h_vec, self.proj_d))
            mat = torch.matmul(ls_feat.transpose(0, 1), d_feat)
            mat = torch.matmul(mat, self.mix_w) + mat
            q_packed = mat.view(1, ENCODER_LAYERS, 1, SLOTS, D_LATENT)
            q_packed = F.normalize(q_packed, dim=-1).contiguous()
        return q_packed


def generate_realistic_transcript(session_idx: int) -> str:
    rng = random.Random(700000 + session_idx * 9973)
    cities = ["Zurich", "Kyoto", "Seattle", "Lisbon", "Toronto", "Munich", "Seoul", "Austin"]
    domains = ["distributed_systems", "travel_itinerary", "personal_finance", "academic_ml_research"]
    return (
        f"[Session #{session_idx:04d} | City: {rng.choice(cities)} | Domain: {rng.choice(domains)}] "
        + " ".join(f"token_{session_idx}_{i}_{rng.randint(100, 999)}" for i in range(64))
    )


def fast_tensor_checksum(t: torch.Tensor) -> int:
    flat = t.contiguous().view(-1)
    n = flat.numel()
    mid = n // 2
    sample = torch.cat((flat[:1024], flat[mid - 512 : mid + 512], flat[-1024:])).numpy().tobytes()
    return zlib.crc32(sample) & 0xFFFFFFFF


def tensor_sha256(t: Optional[torch.Tensor]) -> str:
    if t is None:
        return hashlib.sha256(b"NONE_STATE").hexdigest()
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def max_abs_diff_packed(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> float:
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return float("inf")
    return float((a - b).abs().max().item())


def make_session_pair(seed: int, scale: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    q_packed = torch.randn((1, ENCODER_LAYERS, 1, SLOTS, D_LATENT), generator=gen, dtype=torch.float32)
    q_packed = F.normalize(q_packed, dim=-1).contiguous() * scale
    q_unpacked = unpack_state(q_packed, reader_layers=READER_LAYERS)
    return q_packed, q_unpacked


def ground_truth_replay(
    dw: DeltaWriter,
    sessions_unpacked: List[Optional[torch.Tensor]],
    deleted: FrozenSet[int],
    up_to_t: Optional[int] = None,
) -> Optional[torch.Tensor]:
    end_t = len(sessions_unpacked) if up_to_t is None else up_to_t
    h: Optional[torch.Tensor] = None
    with torch.no_grad():
        for t in range(1, end_t + 1):
            if t not in deleted:
                q_u = sessions_unpacked[t - 1]
                assert q_u is not None, f"Missing live session {t} during ground-truth replay"
                h = dw.update(h, q_u)
    if h is None:
        return None
    return pack_state(h, encoder_layers=ENCODER_LAYERS).contiguous()


# ============================================================================
# MDW9 WAL Scanning with Manifest-as-Commit-Point Protocol A (B01, B02, B11)
# ============================================================================
@dataclass
class WALRecord:
    lsn: int
    op_type: int
    tenant_id: int
    seq_or_sid: int
    raw_len: int
    comp_size: int
    payload: bytes
    offset: int
    frame_size: int


@dataclass
class WALScanResult:
    records: List[WALRecord]
    file_size_bytes: int
    valid_end_offset: int
    truncated_tail: bool
    corrupt_reason: Optional[str]
    truncated_on_disk: bool = False
    uncommitted_bytes_discarded: int = 0
    wal_read_and_crc_ms: float = 0.0
    zstd_decompress_ms: float = 0.0


def encode_wal_frame(
    op_type: int,
    tenant_id: int,
    seq_or_sid: int,
    payload_bytes: bytes,
    codec: ZstdCodec,
) -> Tuple[bytes, int, int]:
    """Encode one MDW9 frame with full header + payload CRC32."""
    if op_type not in LEGAL_WAL_OPS:
        raise ValueError(f"Illegal WAL op_type={op_type}")
    comp = codec.compress(payload_bytes)
    raw_len = len(payload_bytes)
    comp_len = len(comp)
    hdr_no_crc = struct.pack(
        WAL_HEADER_NO_CRC_FMT,
        WAL_MAGIC,
        WAL_VERSION,
        op_type,
        tenant_id,
        seq_or_sid,
        raw_len,
        comp_len,
    )
    crc = zlib.crc32(hdr_no_crc)
    crc = zlib.crc32(comp, crc) & 0xFFFFFFFF
    frame = hdr_no_crc + struct.pack("<I", crc) + comp
    return frame, comp_len, len(frame)


def scan_wal(
    wal_path: Path,
    codec: ZstdCodec,
    committed_lsn: int = 0,
    committed_end_offset: int = 0,
    truncate_uncommitted_tail: bool = False,
    decompress_payloads: bool = True,
    enforce_commit_boundary: Optional[bool] = None,
) -> WALScanResult:
    """
    Scan MDW9 WAL under Manifest-as-Commit-Point Protocol A (B01, B02, B11):
      1. Verifies EVERY frame/byte in the committed prefix [1..committed_lsn, 0..committed_end_offset].
         Any missing, truncated, or corrupted header/payload/CRC/zstd inside the committed prefix
         raises CommittedWALCorruptionError WITHOUT modifying the file!
      2. When enforce_commit_boundary is active (default True whenever committed_lsn > 0 or
         committed_end_offset > 0, or explicitly passed True for manifest-backed stores even at 0):
         - As soon as lsn == committed_lsn AND pos == committed_end_offset, scanning STOPS!
         - ANY partial OR complete uncommitted frame strictly beyond (committed_lsn, committed_end_offset)
           (such as a frame written and fsynced to WAL before manifest os.replace!) is NOT replayed.
         - If truncate_uncommitted_tail=True and pos < file_size, the WAL file is deterministically
           truncated back to committed_end_offset + durable_fsync BEFORE returning.
    """
    t_read0 = time.perf_counter()
    raw_wal = wal_path.read_bytes()
    file_size = len(raw_wal)
    records: List[WALRecord] = []
    pos = 0
    lsn = 0
    truncated_tail = False
    corrupt_reason: Optional[str] = None
    decomp_total_s = 0.0

    strict_boundary = (
        enforce_commit_boundary
        if enforce_commit_boundary is not None
        else (committed_lsn > 0 or committed_end_offset > 0)
    )

    def _in_committed_region(next_lsn_val: int, cur_pos: int) -> bool:
        return (next_lsn_val <= committed_lsn) or (cur_pos < committed_end_offset)

    while pos < file_size:
        # B11 Protocol A: Stop strictly at the manifest commit point once committed prefix is verified!
        if strict_boundary and lsn == committed_lsn and pos == committed_end_offset:
            truncated_tail = True
            corrupt_reason = "uncommitted_tail_past_manifest_commit_point"
            break

        next_lsn = lsn + 1
        if strict_boundary and next_lsn > committed_lsn and pos != committed_end_offset:
            raise CommittedWALCorruptionError(
                lsn=lsn,
                seq_no=0,
                offset=pos,
                expected_crc=0,
                actual_crc=0,
                reason=f"committed_end_offset_mismatch(pos={pos}!=committed_end_offset={committed_end_offset})",
            )

        if pos + WAL_HEADER_SIZE > file_size:
            if _in_committed_region(next_lsn, pos):
                raise CommittedWALCorruptionError(next_lsn, 0, pos, 0, 0, "truncated_committed_header")
            truncated_tail = True
            corrupt_reason = "uncommitted_truncated_header"
            break

        hdr_no_crc = raw_wal[pos : pos + WAL_HEADER_NO_CRC_SIZE]
        magic, version, op_type, tid, seq_or_sid, raw_len, comp_len, expected_crc = struct.unpack_from(
            WAL_HEADER_FMT, raw_wal, pos
        )

        if magic != WAL_MAGIC:
            if _in_committed_region(next_lsn, pos):
                raise CommittedWALCorruptionError(
                    next_lsn, int(seq_or_sid), pos, expected_crc, 0, f"committed_invalid_magic:{magic!r}"
                )
            truncated_tail = True
            corrupt_reason = "uncommitted_invalid_magic"
            break

        if version != WAL_VERSION:
            if _in_committed_region(next_lsn, pos):
                raise CommittedWALCorruptionError(
                    next_lsn, int(seq_or_sid), pos, expected_crc, 0, f"committed_unknown_version:{version}"
                )
            truncated_tail = True
            corrupt_reason = "uncommitted_unknown_version"
            break

        if op_type not in LEGAL_WAL_OPS:
            if _in_committed_region(next_lsn, pos):
                raise CommittedWALCorruptionError(
                    next_lsn, int(seq_or_sid), pos, expected_crc, 0, f"committed_illegal_op:{op_type}"
                )
            truncated_tail = True
            corrupt_reason = "uncommitted_illegal_op"
            break

        if comp_len > MAX_WAL_COMP_LEN or raw_len > MAX_WAL_RAW_LEN:
            if _in_committed_region(next_lsn, pos):
                raise CommittedWALCorruptionError(
                    next_lsn, int(seq_or_sid), pos, expected_crc, 0, "committed_length_out_of_bounds"
                )
            truncated_tail = True
            corrupt_reason = "uncommitted_length_out_of_bounds"
            break

        frame_end = pos + WAL_HEADER_SIZE + comp_len
        if frame_end > file_size:
            if _in_committed_region(next_lsn, pos):
                raise CommittedWALCorruptionError(
                    next_lsn, int(seq_or_sid), pos, expected_crc, 0, "truncated_committed_payload"
                )
            truncated_tail = True
            corrupt_reason = "uncommitted_truncated_payload"
            break

        comp_payload = raw_wal[pos + WAL_HEADER_SIZE : frame_end]
        actual_crc = zlib.crc32(hdr_no_crc)
        actual_crc = zlib.crc32(comp_payload, actual_crc) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            if _in_committed_region(next_lsn, pos):
                raise CommittedWALCorruptionError(
                    lsn=next_lsn,
                    seq_no=int(seq_or_sid),
                    offset=pos,
                    expected_crc=expected_crc,
                    actual_crc=actual_crc,
                    reason="committed_frame_crc32_mismatch",
                )
            truncated_tail = True
            corrupt_reason = "uncommitted_crc32_mismatch"
            break

        if decompress_payloads:
            t_d0 = time.perf_counter()
            try:
                payload = codec.decompress(comp_payload)
            except Exception as exc:
                if _in_committed_region(next_lsn, pos):
                    raise CommittedWALCorruptionError(
                        next_lsn, int(seq_or_sid), pos, expected_crc, actual_crc, f"committed_zstd_error:{exc}"
                    ) from exc
                truncated_tail = True
                corrupt_reason = "uncommitted_zstd_error"
                break
            decomp_total_s += time.perf_counter() - t_d0
            if len(payload) != raw_len:
                if _in_committed_region(next_lsn, pos):
                    raise CommittedWALCorruptionError(
                        next_lsn, int(seq_or_sid), pos, expected_crc, actual_crc, "committed_raw_len_mismatch"
                    )
                truncated_tail = True
                corrupt_reason = "uncommitted_raw_len_mismatch"
                break
        else:
            payload = comp_payload

        lsn = next_lsn
        records.append(
            WALRecord(
                lsn=lsn,
                op_type=op_type,
                tenant_id=int(tid),
                seq_or_sid=int(seq_or_sid),
                raw_len=int(raw_len),
                comp_size=int(comp_len),
                payload=payload,
                offset=pos,
                frame_size=WAL_HEADER_SIZE + comp_len,
            )
        )
        pos = frame_end

    # B01 MANDATORY CHECK: verify committed boundary BEFORE any truncation!
    if lsn < committed_lsn:
        raise CommittedWALCorruptionError(
            lsn=lsn + 1,
            seq_no=0,
            offset=pos,
            expected_crc=0,
            actual_crc=0,
            reason=f"committed_frames_missing(recovered_lsn={lsn}<committed_lsn={committed_lsn})",
        )
    if pos < committed_end_offset:
        raise CommittedWALCorruptionError(
            lsn=lsn,
            seq_no=0,
            offset=pos,
            expected_crc=0,
            actual_crc=0,
            reason=f"committed_end_offset_shortfall(valid_end_offset={pos}<committed_end_offset={committed_end_offset})",
        )
    if strict_boundary and pos != committed_end_offset:
        raise CommittedWALCorruptionError(
            lsn=lsn,
            seq_no=0,
            offset=pos,
            expected_crc=0,
            actual_crc=0,
            reason=f"committed_end_offset_mismatch(valid_end_offset={pos}!=committed_end_offset={committed_end_offset})",
        )

    total_scan_s = time.perf_counter() - t_read0
    read_and_crc_ms = max(0.0, (total_scan_s - decomp_total_s) * 1000.0)
    decomp_ms = decomp_total_s * 1000.0

    uncommitted_discarded = max(0, file_size - pos)
    truncated_on_disk = False
    if truncate_uncommitted_tail and pos < file_size:
        fd = os.open(str(wal_path), os.O_RDWR)
        try:
            os.ftruncate(fd, pos)
            durable_fsync(fd)
            truncated_on_disk = True
        finally:
            os.close(fd)

    return WALScanResult(
        records=records,
        file_size_bytes=file_size,
        valid_end_offset=pos,
        truncated_tail=truncated_tail,
        corrupt_reason=corrupt_reason,
        truncated_on_disk=truncated_on_disk,
        uncommitted_bytes_discarded=uncommitted_discarded,
        wal_read_and_crc_ms=round(read_and_crc_ms, 4),
        zstd_decompress_ms=round(decomp_ms, 4),
    )


class DirectoryCoordinator:
    def __init__(self, store_dir: Path) -> None:
        self.store_dir = store_dir
        self._lock = threading.RLock()
        self.active_generation: int = 1
        self._writers: List["WALWriter"] = []

    def register_writer(self, writer: "WALWriter") -> None:
        with self._lock:
            self._writers.append(writer)
            if writer.generation > self.active_generation:
                self.active_generation = writer.generation

    def unregister_writer(self, writer: "WALWriter") -> None:
        with self._lock:
            self._writers = [w for w in self._writers if w is not writer]

    def advance_generation(self, new_gen: int) -> None:
        with self._lock:
            self.active_generation = new_gen
            for w in self._writers:
                if w.generation < new_gen:
                    w._mark_stale(new_gen)

    @contextmanager
    def exclusive_lock(self) -> Iterator[None]:
        with self._lock:
            yield


@contextmanager
def _null_ctx() -> Iterator[None]:
    yield


class WALWriter:
    """
    Generation-aware MDW9 WAL writer under Manifest-as-Commit-Point Protocol A (B01–B11):
      - append_mode=True verifies manifest + committed WAL prefix and truncates any uncommitted
        partial OR complete frames strictly beyond (committed_lsn, committed_end_offset) + fsync.
      - fsync() does NOT advance self.committed_lsn / self.committed_offset / self._manifest_cache
        until AFTER manifest atomic os.replace + fsync_dir succeeds!
    """

    def __init__(
        self,
        wal_path: Path,
        codec: ZstdCodec,
        append_mode: bool = False,
        manifest_path: Optional[Path] = None,
        generation: Optional[int] = None,
        coordinator: Optional[DirectoryCoordinator] = None,
        K: int = 10,
        wal_mode: str = "delta_wal",
        writer_seed: int = 42,
        model_id: str = DEFAULT_MODEL_ID,
        write_fn: Callable[[int, bytes], int] = os.write,
        fsync_fn: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.wal_path = wal_path
        self.codec = codec
        self.manifest_path = manifest_path
        self.coordinator = coordinator
        self._write_fn = write_fn
        self._fsync_fn = fsync_fn
        self._stale = False
        self._stale_active_gen = 0
        self._closed = False

        self.raw_bytes = 0
        self.compressed_bytes = 0
        self.fsync_count = 0
        self._pending_records = 0
        self._pending_hwm: Dict[int, int] = {}
        self._pending_ver_inc: Dict[int, int] = {}
        self._pending_deleted: Set[Tuple[int, int]] = set()
        self._pending_req_ids: Dict[int, Dict[str, Any]] = {}
        self._pending_ckpts: Dict[int, Set[int]] = {}

        if append_mode:
            has_manifest = manifest_path is not None and manifest_path.exists()
            if has_manifest:
                manifest = load_manifest(manifest_path)
                self.generation = int(manifest["generation"])
                self.wal_path = manifest_path.parent / str(manifest["wal_file"])
                exp_lsn = int(manifest["committed_lsn"])
                exp_off = int(manifest["committed_end_offset"])
                self._manifest_cache = manifest
            else:
                self.generation = generation if generation is not None else 1
                exp_lsn = 0
                exp_off = 0
                self._manifest_cache = make_default_manifest(
                    generation=self.generation, K=K, wal_mode=wal_mode, writer_seed=writer_seed, model_id=model_id
                )
                self._manifest_cache["wal_file"] = self.wal_path.name

            if self.wal_path.exists():
                scan = scan_wal(
                    self.wal_path,
                    codec,
                    committed_lsn=exp_lsn,
                    committed_end_offset=exp_off,
                    truncate_uncommitted_tail=True,
                    decompress_payloads=False,
                    enforce_commit_boundary=has_manifest,
                )
                self.committed_lsn = len(scan.records)
                self.committed_offset = scan.valid_end_offset
                self.records_written = len(scan.records)
                self._current_offset = scan.valid_end_offset
            else:
                if exp_lsn > 0 or exp_off > 0:
                    raise CommittedWALCorruptionError(1, 0, 0, 0, 0, "wal_file_missing_on_reopen")
                self.committed_lsn = 0
                self.committed_offset = 0
                self.records_written = 0
                self._current_offset = 0

            self.wal_path.parent.mkdir(parents=True, exist_ok=True)
            self.fd = os.open(str(self.wal_path), os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
        else:
            self.generation = generation if generation is not None else 1
            self.wal_path.parent.mkdir(parents=True, exist_ok=True)
            self.fd = os.open(str(self.wal_path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
            self.committed_lsn = 0
            self.committed_offset = 0
            self.records_written = 0
            self._current_offset = 0
            self._manifest_cache = make_default_manifest(
                generation=self.generation, K=K, wal_mode=wal_mode, writer_seed=writer_seed, model_id=model_id
            )
            self._manifest_cache["wal_file"] = self.wal_path.name
            if manifest_path is not None:
                write_manifest(manifest_path, self._manifest_cache)

        if self.coordinator is not None:
            self.coordinator.register_writer(self)

    def _mark_stale(self, new_gen: int) -> None:
        self._stale = True
        self._stale_active_gen = new_gen

    def _check_not_stale(self) -> None:
        if self._stale:
            raise StaleWALGenerationError(self.generation, self._stale_active_gen, "fenced_by_coordinator")
        if self.coordinator is not None and self.coordinator.active_generation != self.generation:
            self._mark_stale(self.coordinator.active_generation)
            raise StaleWALGenerationError(self.generation, self.coordinator.active_generation, "generation_mismatch")
        if self.manifest_path is not None and self.manifest_path.exists():
            m = load_manifest(self.manifest_path)
            m_gen = int(m["generation"])
            if m_gen != self.generation:
                self._mark_stale(m_gen)
                raise StaleWALGenerationError(self.generation, m_gen, "manifest_generation_advanced")

    def append(
        self,
        op_type: int,
        tenant_id: int,
        seq_or_sid: int,
        payload_bytes: bytes,
        request_id: Optional[str] = None,
        request_result: Optional[Dict[str, Any]] = None,
        new_ckpt_t: Optional[int] = None,
        crash_point: Optional[str] = None,
    ) -> Tuple[int, int, int]:
        """Append one MDW9 frame using write_all. Checks stale generation BEFORE writing."""
        ctx = self.coordinator.exclusive_lock() if self.coordinator is not None else _null_ctx()
        with ctx:
            self._check_not_stale()
            if crash_point == "before_wal_write":
                raise SimulatedCrashError("before_wal_write")

            frame, comp_len, frame_len = encode_wal_frame(op_type, tenant_id, seq_or_sid, payload_bytes, self.codec)

            if crash_point == "half_wal_write":
                partial_n = min(len(frame) - 1, max(12, WAL_HEADER_SIZE + 8))
                write_all(self.fd, frame[:partial_n], write_fn=self._write_fn)
                raise SimulatedCrashError("half_wal_write")

            write_all(self.fd, frame, write_fn=self._write_fn)
            self.raw_bytes += len(payload_bytes)
            self.compressed_bytes += frame_len
            self.records_written += 1
            self._pending_records += 1
            self._current_offset += frame_len

            if op_type in (OP_WAL_DELTA, OP_WAL_TEXT):
                prev = self._pending_hwm.get(tenant_id, 0)
                if seq_or_sid > prev:
                    self._pending_hwm[tenant_id] = seq_or_sid
                self._pending_ver_inc[tenant_id] = self._pending_ver_inc.get(tenant_id, 0) + 1
            elif op_type == OP_DELETE:
                self._pending_deleted.add((tenant_id, seq_or_sid))
                self._pending_ver_inc[tenant_id] = self._pending_ver_inc.get(tenant_id, 0) + 1

            if request_id is not None:
                self._pending_req_ids.setdefault(tenant_id, {})[request_id] = request_result or {"seq": seq_or_sid}
            if new_ckpt_t is not None:
                self._pending_ckpts.setdefault(tenant_id, set()).add(int(new_ckpt_t))

            if crash_point == "after_wal_write_before_fsync":
                raise SimulatedCrashError("after_wal_write_before_fsync")
            return self.records_written, comp_len, frame_len

    def fsync(
        self,
        update_manifest: bool = True,
        crash_point: Optional[str] = None,
    ) -> int:
        """
        Durable WAL fsync followed by atomic manifest publish (Single Commit Point).
        NEVER advances self.committed_lsn / self.committed_offset / self._manifest_cache
        if WAL fsync OR manifest publish fails!
        """
        ctx = self.coordinator.exclusive_lock() if self.coordinator is not None else _null_ctx()
        with ctx:
            self._check_not_stale()
            if self._pending_records == 0:
                return 0

            durable_fsync(self.fd, fsync_fn=self._fsync_fn)
            self.fsync_count += 1

            if crash_point == "after_wal_fsync_before_manifest":
                raise SimulatedCrashError("after_wal_fsync_before_manifest")

            # Build candidate manifest WITHOUT mutating self._manifest_cache yet!
            cand = copy.deepcopy(self._manifest_cache)
            hwm_map = cand.setdefault("tenant_high_watermark", {})
            all_tids = set(self._pending_hwm.keys()) | set(self._pending_ver_inc.keys())
            for tid in all_tids:
                tkey = str(tid)
                cur = hwm_map.get(tkey, {"max_seq": 0, "version": 0})
                if tid in self._pending_hwm:
                    cur["max_seq"] = max(int(cur.get("max_seq", 0)), self._pending_hwm[tid])
                cur["version"] = int(cur.get("version", 0)) + int(self._pending_ver_inc.get(tid, 0))
                hwm_map[tkey] = cur

            if self._pending_deleted:
                existing_del = {tuple(x) for x in cand.get("deleted_keys", [])}
                existing_del |= self._pending_deleted
                cand["deleted_keys"] = sorted([list(x) for x in existing_del])

            if self._pending_req_ids:
                req_map = cand.setdefault("committed_request_ids", {})
                for tid, rdict in self._pending_req_ids.items():
                    req_map.setdefault(str(tid), {}).update(rdict)

            if self._pending_ckpts:
                vck = cand.setdefault("valid_checkpoints", {})
                for tid, ck_set in self._pending_ckpts.items():
                    tkey = str(tid)
                    cur_ck = set(vck.get(tkey, []))
                    cur_ck |= ck_set
                    vck[tkey] = sorted(cur_ck)

            cand["committed_lsn"] = self.records_written
            cand["committed_end_offset"] = self._current_offset

            def _before_replace() -> None:
                if crash_point == "after_manifest_tmp_write_before_replace":
                    raise SimulatedCrashError("after_manifest_tmp_write_before_replace")

            def _after_replace() -> None:
                if crash_point == "after_manifest_replace":
                    raise SimulatedCrashError("after_manifest_replace")

            if update_manifest and self.manifest_path is not None:
                write_manifest(
                    self.manifest_path,
                    cand,
                    before_replace_hook=_before_replace,
                    after_replace_hook=_after_replace,
                )

            # Commit in-memory writer state ONLY AFTER manifest atomic replace succeeds!
            flushed = self._pending_records
            self._pending_records = 0
            self._pending_hwm.clear()
            self._pending_ver_inc.clear()
            self._pending_deleted.clear()
            self._pending_req_ids.clear()
            self._pending_ckpts.clear()
            self._manifest_cache = cand
            self.committed_lsn = self.records_written
            self.committed_offset = self._current_offset
            return flushed

    def register_checkpoint_in_manifest(self, tenant_id: int, ckpt_t: int) -> None:
        ctx = self.coordinator.exclusive_lock() if self.coordinator is not None else _null_ctx()
        with ctx:
            self._check_not_stale()
            cand = copy.deepcopy(self._manifest_cache)
            vck = cand.setdefault("valid_checkpoints", {})
            tkey = str(tenant_id)
            cur = set(vck.get(tkey, []))
            cur.add(ckpt_t)
            vck[tkey] = sorted(cur)
            if self.manifest_path is not None:
                write_manifest(self.manifest_path, cand)
            self._manifest_cache = cand

    def close(self, flush: bool = True) -> None:
        if self._closed:
            return
        try:
            if flush and self._pending_records > 0 and not self._stale:
                self.fsync()
        finally:
            self._closed = True
            os.close(self.fd)
            if self.coordinator is not None:
                self.coordinator.unregister_writer(self)


# ============================================================================
# MDC9 Identity-Checked Checkpoints (B12)
# ============================================================================
def ckpt_filename(generation: int, tenant_id: int, ckpt_t: int) -> str:
    return f"gen_{generation:06d}_t{tenant_id}_ckpt_{ckpt_t:04d}.bin"


def write_checkpoint_file(
    ckpt_path: Path,
    ckpt_t: int,
    state_packed: Optional[torch.Tensor],
    codec: ZstdCodec,
    tenant_id: int = 0,
    state_version: int = 0,
    generation: int = 1,
    max_seq: Optional[int] = None,
    model_id: str = DEFAULT_MODEL_ID,
) -> int:
    if state_packed is None:
        raw_bytes = b""
        comp = b""
    else:
        raw_bytes = state_packed.contiguous().numpy().tobytes()
        comp = codec.compress(raw_bytes)
    m_seq = ckpt_t if max_seq is None else max_seq
    m_hash = model_id_hash64(model_id)
    hdr_no_crc = struct.pack(
        CKPT_HEADER_NO_CRC_FMT,
        CKPT_MAGIC,
        CKPT_VERSION,
        tenant_id,
        ckpt_t,
        state_version,
        generation,
        m_seq,
        m_hash,
        len(raw_bytes),
        len(comp),
    )
    crc = zlib.crc32(hdr_no_crc)
    crc = zlib.crc32(comp, crc) & 0xFFFFFFFF
    full_bytes = hdr_no_crc + struct.pack("<I", crc) + comp
    atomic_write_bytes(ckpt_path, full_bytes)
    return len(full_bytes)


def load_checkpoint_file(
    ckpt_path: Path,
    codec: ZstdCodec,
    expected_tenant_id: Optional[int] = None,
    expected_t: Optional[int] = None,
    expected_generation: Optional[int] = None,
    expected_model_id: Optional[str] = DEFAULT_MODEL_ID,
) -> Tuple[bool, Optional[torch.Tensor], Optional[str], int]:
    try:
        raw = ckpt_path.read_bytes()
    except OSError as exc:
        return False, None, f"io_error:{exc}", 0
    n_read = len(raw)
    if n_read < CKPT_HEADER_SIZE:
        return False, None, "ckpt_truncated_header", n_read

    hdr_no_crc = raw[:CKPT_HEADER_NO_CRC_SIZE]
    (
        magic,
        version,
        tid,
        ckpt_t,
        state_ver,
        gen,
        max_seq,
        m_hash,
        raw_len,
        comp_len,
        expected_crc,
    ) = struct.unpack_from(CKPT_HEADER_FMT, raw, 0)

    if magic != CKPT_MAGIC:
        return False, None, f"ckpt_invalid_magic:{magic!r}", n_read
    if version != CKPT_VERSION:
        return False, None, f"ckpt_unknown_version:{version}", n_read
    if n_read != CKPT_HEADER_SIZE + comp_len:
        return False, None, "ckpt_length_mismatch", n_read

    comp = raw[CKPT_HEADER_SIZE:]
    actual_crc = zlib.crc32(hdr_no_crc)
    actual_crc = zlib.crc32(comp, actual_crc) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        return False, None, f"ckpt_crc32_mismatch(expected=0x{expected_crc:08x},actual=0x{actual_crc:08x})", n_read

    if expected_tenant_id is not None and int(tid) != expected_tenant_id:
        return False, None, f"ckpt_tenant_mismatch(got={tid},expected={expected_tenant_id})", n_read
    if expected_t is not None and int(ckpt_t) != expected_t:
        return False, None, f"ckpt_t_mismatch(got={ckpt_t},expected={expected_t})", n_read
    if expected_generation is not None and int(gen) != expected_generation:
        return False, None, f"ckpt_generation_mismatch(got={gen},expected={expected_generation})", n_read
    if expected_model_id is not None and int(m_hash) != model_id_hash64(expected_model_id):
        return False, None, "ckpt_model_id_mismatch", n_read

    if comp_len == 0:
        return True, None, None, n_read
    decomp = codec.decompress(comp)
    if len(decomp) != raw_len:
        return False, None, "ckpt_raw_len_mismatch", n_read
    arr = np.frombuffer(decomp, dtype=np.float32).copy().reshape(1, ENCODER_LAYERS, 1, SLOTS, D_LATENT)
    return True, torch.from_numpy(arr), None, n_read


# ============================================================================
# Generation-Based Atomic Compaction & Multi-Tenant Recovery
# ============================================================================
def compact_generation(
    store_dir: Path,
    codec: ZstdCodec,
    deleted_keys: Set[Tuple[int, int]],
    dw: Optional[DeltaWriter] = None,
    encoder: Optional[LocalTextDeltaEncoder] = None,
    coordinator: Optional[DirectoryCoordinator] = None,
    rebuild_checkpoints: bool = True,
    crash_point: Optional[str] = None,
) -> Dict[str, Any]:
    ctx = coordinator.exclusive_lock() if coordinator is not None else _null_ctx()
    with ctx:
        manifest_path = store_dir / "manifest.json"
        ckpt_dir = store_dir / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        manifest = load_manifest(manifest_path)
        old_gen = int(manifest["generation"])
        new_gen = old_gen + 1
        old_wal_path = store_dir / str(manifest["wal_file"])
        committed_lsn = int(manifest["committed_lsn"])
        committed_end_offset = int(manifest["committed_end_offset"])
        K = int(manifest["K"])
        model_id = str(manifest.get("model_id", DEFAULT_MODEL_ID))

        # B03 + B11: Verify committed WAL prefix strictly up to manifest commit point!
        scan = scan_wal(
            old_wal_path,
            codec,
            committed_lsn=committed_lsn,
            committed_end_offset=committed_end_offset,
            truncate_uncommitted_tail=False,
            decompress_payloads=True,
            enforce_commit_boundary=True,
        )

        all_deleted: Set[Tuple[int, int]] = {tuple(x) for x in manifest.get("deleted_keys", [])}
        for rec in scan.records:
            if rec.op_type == OP_DELETE:
                all_deleted.add((rec.tenant_id, rec.seq_or_sid))
        all_deleted |= set(deleted_keys)

        hwm_map: Dict[str, Dict[str, int]] = {
            k: dict(v) for k, v in manifest.get("tenant_high_watermark", {}).items()
        }
        tenant_live_records: Dict[int, Dict[int, Tuple[int, bytes]]] = {}

        new_wal_name = f"wal_gen_{new_gen:06d}.wal"
        new_wal_path = store_dir / new_wal_name
        new_wal_fd = os.open(str(new_wal_path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        kept = 0
        purged = 0
        new_wal_off = 0
        try:
            for rec in scan.records:
                tkey = str(rec.tenant_id)
                if rec.op_type in (OP_WAL_DELTA, OP_WAL_TEXT):
                    cur_h = hwm_map.get(tkey, {"max_seq": 0, "version": 0})
                    cur_h["max_seq"] = max(int(cur_h.get("max_seq", 0)), rec.seq_or_sid)
                    hwm_map[tkey] = cur_h
                key = (rec.tenant_id, rec.seq_or_sid)
                if key in all_deleted or rec.op_type == OP_DELETE:
                    purged += 1
                    continue
                frame, _, flen = encode_wal_frame(rec.op_type, rec.tenant_id, rec.seq_or_sid, rec.payload, codec)
                write_all(new_wal_fd, frame)
                new_wal_off += flen
                kept += 1
                if rec.op_type in (OP_WAL_DELTA, OP_WAL_TEXT):
                    tenant_live_records.setdefault(rec.tenant_id, {})[rec.seq_or_sid] = (rec.op_type, rec.payload)

            if crash_point == "after_new_wal_write":
                raise SimulatedCrashError("after_new_wal_write")

            durable_fsync(new_wal_fd)
        finally:
            os.close(new_wal_fd)

        fsync_dir(store_dir)
        if crash_point == "after_new_wal_fsync":
            raise SimulatedCrashError("after_new_wal_fsync")

        new_valid_ckpts: Dict[str, List[int]] = {}
        if rebuild_checkpoints and dw is not None:
            all_tids = set(tenant_live_records.keys()) | {int(k) for k in hwm_map.keys()}
            for tid in sorted(all_tids):
                live_map = tenant_live_records.get(tid, {})
                max_seq = int(hwm_map.get(str(tid), {}).get("max_seq", 0))
                if max_seq < K:
                    continue
                h: Optional[torch.Tensor] = None
                built_ts: List[int] = []
                with torch.no_grad():
                    for t in range(1, max_seq + 1):
                        if t in live_map:
                            op_t, pay = live_map[t]
                            if op_t == OP_WAL_TEXT:
                                assert encoder is not None
                                q_p = encoder.encode_text_to_packed(pay.decode("utf-8"))
                            else:
                                arr = np.frombuffer(pay, dtype=np.float32).copy().reshape(
                                    1, ENCODER_LAYERS, 1, SLOTS, D_LATENT
                                )
                                q_p = torch.from_numpy(arr)
                            h = dw.update(h, unpack_state(q_p, reader_layers=READER_LAYERS))
                        if t % K == 0:
                            ck_path = ckpt_dir / ckpt_filename(new_gen, tid, t)
                            write_checkpoint_file(
                                ck_path,
                                ckpt_t=t,
                                state_packed=pack_state(h, encoder_layers=ENCODER_LAYERS) if h is not None else None,
                                codec=codec,
                                tenant_id=tid,
                                state_version=int(hwm_map.get(str(tid), {}).get("version", 0)) + 1,
                                generation=new_gen,
                                max_seq=t,
                                model_id=model_id,
                            )
                            built_ts.append(t)
                if built_ts:
                    new_valid_ckpts[str(tid)] = built_ts

        peak_disk_bytes = sum(p.stat().st_size for p in store_dir.rglob("*") if p.is_file())

        new_manifest = copy.deepcopy(manifest)
        new_manifest["generation"] = new_gen
        new_manifest["wal_file"] = new_wal_name
        new_manifest["committed_lsn"] = kept
        new_manifest["committed_end_offset"] = new_wal_off
        new_manifest["valid_checkpoints"] = new_valid_ckpts
        new_manifest["tenant_high_watermark"] = hwm_map
        new_manifest["deleted_keys"] = sorted([list(x) for x in all_deleted])

        def _before_swap() -> None:
            if crash_point == "before_manifest_swap":
                raise SimulatedCrashError("before_manifest_swap")

        def _after_swap() -> None:
            if coordinator is not None:
                coordinator.advance_generation(new_gen)
            if crash_point == "after_manifest_swap":
                raise SimulatedCrashError("after_manifest_swap")

        write_manifest(
            manifest_path,
            new_manifest,
            before_replace_hook=_before_swap,
            after_replace_hook=_after_swap,
        )

        if old_wal_path.exists() and old_wal_path != new_wal_path:
            old_wal_path.unlink()
        if crash_point == "during_old_gen_cleanup":
            raise SimulatedCrashError("during_old_gen_cleanup")
        for ck_p in ckpt_dir.glob(f"gen_{old_gen:06d}_*.bin"):
            ck_p.unlink()
        fsync_dir(store_dir)
        fsync_dir(ckpt_dir)

        return {
            "old_generation": old_gen,
            "new_generation": new_gen,
            "kept_records": kept,
            "purged_records": purged,
            "compacted_wal_bytes": new_wal_path.stat().st_size,
            "peak_disk_bytes": peak_disk_bytes,
            "valid_checkpoints": new_valid_ckpts,
            "tenant_high_watermark": hwm_map,
        }


def _decode_wal_session_unpacked(
    op_t: int,
    expected_raw_len: int,
    comp_bytes: bytes,
    encoder: LocalTextDeltaEncoder,
    codec: ZstdCodec,
) -> Tuple[torch.Tensor, float, float]:
    """Decompress and decode one verified WAL session frame to unpacked tensor [1,36,1,8,512]."""
    t_d0 = time.perf_counter()
    payload_bytes = codec.decompress(comp_bytes)
    decomp_s = time.perf_counter() - t_d0
    if len(payload_bytes) != expected_raw_len:
        raise CommittedWALCorruptionError(0, 0, 0, 0, 0, "lazy_decompress_raw_len_mismatch")
    reenc_s = 0.0
    if op_t == OP_WAL_TEXT:
        t_e0 = time.perf_counter()
        q_packed = encoder.encode_text_to_packed(payload_bytes.decode("utf-8"))
        reenc_s = time.perf_counter() - t_e0
    else:
        arr = np.frombuffer(payload_bytes, dtype=np.float32).copy().reshape(
            1, ENCODER_LAYERS, 1, SLOTS, D_LATENT
        )
        q_packed = torch.from_numpy(arr)
    return unpack_state(q_packed, reader_layers=READER_LAYERS), decomp_s, reenc_s


def recover_store_dir(
    store_dir: Path,
    dw: DeltaWriter,
    encoder: LocalTextDeltaEncoder,
    codec: ZstdCodec,
    force_c_start_by_tenant: Optional[Dict[int, int]] = None,
    cleanup_orphans: bool = True,
    reconstruct_full_lifecycle: bool = False,
) -> Dict[str, Any]:
    """
    Cold disk-only multi-tenant recovery under Manifest-as-Commit-Point Protocol A (B11, C04).
    - Truncates ANY partial OR complete uncommitted tail past (committed_lsn, committed_end_offset).
    - When reconstruct_full_lifecycle=True (used by reopen_tenant_store), also restores:
      - ALL valid MDC9-verified checkpoints <= max_T (including checkpoints < c_start),
      - Complete historical live sessions tuple [1..max_T] from the verified WAL,
      - Persisted logical_version and committed_request_ids.
    """
    t_total0 = time.perf_counter()
    manifest_path = store_dir / "manifest.json"
    ckpt_dir = store_dir / "ckpts"

    manifest_raw_bytes = manifest_path.stat().st_size
    manifest = load_manifest(manifest_path)
    gen = int(manifest["generation"])
    wal_path = store_dir / str(manifest["wal_file"])
    committed_lsn = int(manifest["committed_lsn"])
    committed_end_offset = int(manifest["committed_end_offset"])
    K = int(manifest["K"])
    model_id = str(manifest.get("model_id", DEFAULT_MODEL_ID))
    valid_ckpts_map: Dict[str, List[int]] = manifest.get("valid_checkpoints", {})
    hwm_map: Dict[str, Dict[str, int]] = manifest.get("tenant_high_watermark", {})
    manifest_deleted: Set[Tuple[int, int]] = {tuple(x) for x in manifest.get("deleted_keys", [])}
    req_ids_map: Dict[str, Dict[str, Any]] = manifest.get("committed_request_ids", {})

    orphan_cleaned = 0
    if cleanup_orphans:
        for p in store_dir.rglob("*.tmp"):
            p.unlink(missing_ok=True)
            orphan_cleaned += 1
        for p in store_dir.glob("wal_gen_*.wal"):
            if p.name != wal_path.name:
                p.unlink(missing_ok=True)
                orphan_cleaned += 1
        if ckpt_dir.exists():
            prefix = f"gen_{gen:06d}_"
            for p in ckpt_dir.glob("gen_*.bin"):
                if not p.name.startswith(prefix):
                    p.unlink(missing_ok=True)
                    orphan_cleaned += 1

    # B01 + B02 + B11: Strictly verify committed prefix and truncate ANY uncommitted tail past manifest!
    scan = scan_wal(
        wal_path,
        codec,
        committed_lsn=committed_lsn,
        committed_end_offset=committed_end_offset,
        truncate_uncommitted_tail=True,
        decompress_payloads=False,
        enforce_commit_boundary=True,
    )
    disk_read_bytes = manifest_raw_bytes + scan.file_size_bytes

    sessions_by_tenant: Dict[int, Dict[int, Tuple[int, int, bytes]]] = {}
    deleted_by_tenant: Dict[int, Set[int]] = {}
    for tid, sid in manifest_deleted:
        deleted_by_tenant.setdefault(int(tid), set()).add(int(sid))

    for rec in scan.records:
        if rec.op_type in (OP_WAL_DELTA, OP_WAL_TEXT):
            sessions_by_tenant.setdefault(rec.tenant_id, {})[rec.seq_or_sid] = (
                rec.op_type,
                rec.raw_len,
                rec.payload,
            )
        elif rec.op_type == OP_DELETE:
            deleted_by_tenant.setdefault(rec.tenant_id, set()).add(int(rec.seq_or_sid))

    all_tids = sorted(
        set(sessions_by_tenant.keys())
        | set(deleted_by_tenant.keys())
        | {int(k) for k in hwm_map.keys()}
        | {int(k) for k in valid_ckpts_map.keys()}
    )

    tenants_out: Dict[int, Dict[str, Any]] = {}
    total_decomp_s = 0.0
    total_reencode_s = 0.0
    total_replay_s = 0.0
    all_corrupted_ckpts: List[Dict[str, Any]] = []

    for tid in all_tids:
        t_sessions = sessions_by_tenant.get(tid, {})
        t_deleted = deleted_by_tenant.get(tid, set())
        hwm_entry = hwm_map.get(str(tid), {"max_seq": 0, "version": 0})
        hwm_seq = int(hwm_entry.get("max_seq", 0))
        logical_version = int(hwm_entry.get("version", 0))
        max_T = max([hwm_seq] + list(t_sessions.keys())) if (t_sessions or hwm_seq > 0) else 0
        if logical_version == 0 and max_T > 0:
            logical_version = max_T

        manifest_ts = sorted(int(x) for x in valid_ckpts_map.get(str(tid), []))
        wal_deleted_ts = [
            rec.seq_or_sid for rec in scan.records if rec.op_type == OP_DELETE and rec.tenant_id == tid
        ]
        if force_c_start_by_tenant is not None and tid in force_c_start_by_tenant:
            desired_c = force_c_start_by_tenant[tid]
            cand_ts = [c for c in manifest_ts if c <= desired_c]
            if desired_c > 0 and desired_c not in cand_ts:
                cand_ts.append(desired_c)
            cand_ts = sorted(set(cand_ts), reverse=True)
        else:
            if wal_deleted_ts:
                earliest_wal_del = min(wal_deleted_ts)
                max_safe_c = ((earliest_wal_del - 1) // K) * K
                cand_ts = sorted([c for c in manifest_ts if c <= max_safe_c], reverse=True)
            else:
                cand_ts = sorted(manifest_ts, reverse=True)

        c_start = 0
        h_rec: Optional[torch.Tensor] = None
        rebuilt_ckpts: Dict[int, Optional[torch.Tensor]] = {}
        t_corrupted_ckpts: List[Dict[str, Any]] = []

        for c_cand in cand_ts:
            if c_cand <= 0:
                continue
            ck_path = ckpt_dir / ckpt_filename(gen, tid, c_cand)
            if not ck_path.exists():
                continue
            ok, ck_tensor, err, n_read = load_checkpoint_file(
                ck_path,
                codec,
                expected_tenant_id=tid,
                expected_t=c_cand,
                expected_generation=gen,
                expected_model_id=model_id,
            )
            disk_read_bytes += n_read
            if ok:
                c_start = c_cand
                rebuilt_ckpts[c_start] = ck_tensor
                h_rec = unpack_state(ck_tensor, reader_layers=READER_LAYERS) if ck_tensor is not None else None
                break
            else:
                entry = {"tenant_id": tid, "ckpt_t": c_cand, "file": ck_path.name, "error": err}
                t_corrupted_ckpts.append(entry)
                all_corrupted_ckpts.append(entry)

        decoded_sessions_map: Dict[int, torch.Tensor] = {}
        sessions_replayed = 0
        with torch.no_grad():
            for t in range(c_start + 1, max_T + 1):
                if t not in t_deleted and t in t_sessions:
                    op_t, expected_raw_len, comp_bytes = t_sessions[t]
                    q_unpacked, d_s, e_s = _decode_wal_session_unpacked(
                        op_t, expected_raw_len, comp_bytes, encoder, codec
                    )
                    total_decomp_s += d_s
                    total_reencode_s += e_s
                    if reconstruct_full_lifecycle:
                        decoded_sessions_map[t] = q_unpacked

                    t_rep0 = time.perf_counter()
                    h_rec = dw.update(h_rec, q_unpacked)
                    total_replay_s += time.perf_counter() - t_rep0
                    sessions_replayed += 1

                if t % K == 0:
                    rebuilt_ckpts[t] = (
                        pack_state(h_rec, encoder_layers=ENCODER_LAYERS).contiguous() if h_rec is not None else None
                    )

        recovered_packed = pack_state(h_rec, encoder_layers=ENCODER_LAYERS).contiguous() if h_rec is not None else None

        # C04 Full Lifecycle Reconstruction: load/verify all remaining valid checkpoints < c_start
        # AND reconstruct the complete historical live sessions tuple [1..max_T] from the verified WAL!
        restored_sessions: Optional[Tuple[Optional[torch.Tensor], ...]] = None
        if reconstruct_full_lifecycle:
            # 1. Reconstruct historical live sessions for t in 1..c_start
            for t in range(1, c_start + 1):
                if t not in t_deleted and t in t_sessions and t not in decoded_sessions_map:
                    op_t, expected_raw_len, comp_bytes = t_sessions[t]
                    q_unpacked, d_s, e_s = _decode_wal_session_unpacked(
                        op_t, expected_raw_len, comp_bytes, encoder, codec
                    )
                    total_decomp_s += d_s
                    total_reencode_s += e_s
                    decoded_sessions_map[t] = q_unpacked

            restored_sessions = tuple(
                (decoded_sessions_map.get(t) if t not in t_deleted else None) for t in range(1, max_T + 1)
            )

            # 2. Load & verify ALL valid checkpoints < c_start from disk with MDC9 identity checks
            needed_earlier_ckpts = [ck_t for ck_t in range(K, c_start, K) if ck_t not in rebuilt_ckpts]
            missing_earlier: List[int] = []
            for ck_t in needed_earlier_ckpts:
                ck_path = ckpt_dir / ckpt_filename(gen, tid, ck_t)
                if ck_t in cand_ts and ck_path.exists():
                    ok, ck_tensor, err, n_read = load_checkpoint_file(
                        ck_path,
                        codec,
                        expected_tenant_id=tid,
                        expected_t=ck_t,
                        expected_generation=gen,
                        expected_model_id=model_id,
                    )
                    disk_read_bytes += n_read
                    if ok:
                        rebuilt_ckpts[ck_t] = ck_tensor
                        continue
                    else:
                        entry = {"tenant_id": tid, "ckpt_t": ck_t, "file": ck_path.name, "error": err}
                        t_corrupted_ckpts.append(entry)
                        all_corrupted_ckpts.append(entry)
                missing_earlier.append(ck_t)

            # 3. Fallback: if any earlier checkpoint (< c_start) was missing/corrupt on disk,
            #    deterministically rebuild it from the verified WAL sessions!
            if missing_earlier:
                max_need = max(missing_earlier)
                h_tmp: Optional[torch.Tensor] = None
                with torch.no_grad():
                    for t in range(1, max_need + 1):
                        s_u = restored_sessions[t - 1]
                        if s_u is not None:
                            h_tmp = dw.update(h_tmp, s_u)
                        if t in missing_earlier:
                            rebuilt_ckpts[t] = (
                                pack_state(h_tmp, encoder_layers=ENCODER_LAYERS).contiguous()
                                if h_tmp is not None
                                else None
                            )

        tenants_out[tid] = {
            "tenant_id": tid,
            "c_start": c_start,
            "max_T": max_T,
            "next_seq": max_T + 1,
            "logical_version": logical_version,
            "deleted": frozenset(t_deleted),
            "sessions_replayed": sessions_replayed,
            "recovered_packed": recovered_packed,
            "rebuilt_ckpts": rebuilt_ckpts,
            "restored_sessions": restored_sessions,
            "committed_request_ids": dict(req_ids_map.get(str(tid), {})),
            "corrupted_ckpts": t_corrupted_ckpts,
        }

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    return {
        "generation": gen,
        "manifest": manifest,
        "scan": scan,
        "orphan_cleaned": orphan_cleaned,
        "corrupted_ckpts_detected": all_corrupted_ckpts,
        "tenants": tenants_out,
        "disk_read_bytes": disk_read_bytes,
        "timing_ms": {
            "wal_read_and_crc_ms": scan.wal_read_and_crc_ms,
            "zstd_decompress_ms": round(total_decomp_s * 1000.0, 4),
            "text_to_delta_reencode_ms": round(total_reencode_s * 1000.0, 4),
            "delta_writer_replay_ms": round(total_replay_s * 1000.0, 4),
            "total_recovery_ms": round(total_ms, 4),
        },
    }


# ============================================================================
# EBR + Versioned Materialized Cache + Linearizable MVCC Store (B11, C04)
# ============================================================================
class EBRManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.global_epoch: int = 1
        self._active_pins: Dict[Any, int] = {}
        self._retired: List[Tuple[int, Any, int]] = []
        self.total_retired: int = 0
        self.total_reclaimed: int = 0

    def enter_epoch(self, worker_id: Any) -> int:
        with self._lock:
            ep = self.global_epoch
            self._active_pins[worker_id] = ep
            return ep

    def exit_epoch(self, worker_id: Any) -> None:
        with self._lock:
            self._active_pins.pop(worker_id, None)

    @contextmanager
    def pin(self, worker_id: Any) -> Iterator[int]:
        ep = self.enter_epoch(worker_id)
        try:
            yield ep
        finally:
            self.exit_epoch(worker_id)

    def retire(self, obj: Any, est_bytes: int = PACKED_STATE_BYTES) -> None:
        with self._lock:
            ep = self.global_epoch
            self.global_epoch += 1
            self._retired.append((ep, obj, est_bytes))
            self.total_retired += 1
            self._reclaim_locked()

    def try_reclaim(self) -> int:
        with self._lock:
            return self._reclaim_locked()

    def _reclaim_locked(self) -> int:
        if not self._retired:
            return 0
        min_active = min(self._active_pins.values()) if self._active_pins else (self.global_epoch + 1)
        kept: List[Tuple[int, Any, int]] = []
        reclaimed_now = 0
        for retire_ep, obj, est_b in self._retired:
            if retire_ep < min_active:
                if hasattr(obj, "mark_freed"):
                    obj.mark_freed()
                reclaimed_now += 1
            else:
                kept.append((retire_ep, obj, est_b))
        self._retired = kept
        self.total_reclaimed += reclaimed_now
        return reclaimed_now


@dataclass
class MVCCSnapshot:
    version: int
    T: int
    K: int
    state_packed: Optional[torch.Tensor]
    ckpts: Dict[int, Optional[torch.Tensor]]
    sessions: Tuple[Optional[torch.Tensor], ...]
    deleted: FrozenSet[int]
    checksum: int
    freed: bool = False

    def mark_freed(self) -> None:
        self.freed = True
        self.state_packed = None
        self.ckpts = {}
        self.sessions = ()


def materialize_adapter_from_state(state_packed: Optional[torch.Tensor]) -> Tuple[bytes, int]:
    if state_packed is None:
        raw = b"ZERO_ADAPTER"
        return raw, zlib.crc32(raw) & 0xFFFFFFFF
    flat = state_packed.contiguous().view(-1)
    sample = flat[:2048].numpy().tobytes()
    return sample, zlib.crc32(sample) & 0xFFFFFFFF


@dataclass
class MaterializedCacheEntry:
    tenant_id: int
    version_id: int
    state_checksum: int
    adapter_bytes: bytes
    adapter_checksum: int


class VersionedMaterializedCache:
    def __init__(self, max_slots: int = 64) -> None:
        self.max_slots = max_slots
        self._lock = threading.Lock()
        self._entries: Dict[int, MaterializedCacheEntry] = {}
        self._min_valid_version: Dict[int, int] = {}
        self.hits = 0
        self.misses = 0
        self.invalidations = 0

    def lookup(self, tenant_id: int, version_id: int, state_checksum: int) -> Optional[MaterializedCacheEntry]:
        with self._lock:
            entry = self._entries.get(tenant_id)
            if entry is not None and entry.version_id == version_id and entry.state_checksum == state_checksum:
                self.hits += 1
                return entry
            self.misses += 1
            return None

    def put_if_valid(
        self,
        tenant_id: int,
        version_id: int,
        state_checksum: int,
        adapter_bytes: bytes,
        adapter_checksum: int,
    ) -> bool:
        with self._lock:
            if version_id < self._min_valid_version.get(tenant_id, 0):
                return False
            existing = self._entries.get(tenant_id)
            if existing is not None and existing.version_id >= version_id:
                return False
            if len(self._entries) >= self.max_slots and tenant_id not in self._entries:
                del self._entries[next(iter(self._entries))]
            self._entries[tenant_id] = MaterializedCacheEntry(
                tenant_id, version_id, state_checksum, adapter_bytes, adapter_checksum
            )
            return True

    def invalidate_on_publish(self, tenant_id: int, new_version: int) -> bool:
        with self._lock:
            if new_version > self._min_valid_version.get(tenant_id, 0):
                self._min_valid_version[tenant_id] = new_version
            entry = self._entries.get(tenant_id)
            if entry is not None and entry.version_id < new_version:
                del self._entries[tenant_id]
                self.invalidations += 1
                return True
            return False


class FixedCoWMVCCStore:
    """
    Linearizable single-tenant MVCC store under Manifest-as-Commit-Point Protocol A (B11, C04).
    Persists MDC9 checkpoints atomically at every K-multiple (when backed by a store_dir manifest)
    and supports full lifecycle restoration via reopen_tenant_store(...).
    """

    def __init__(
        self,
        dw: DeltaWriter,
        K: int,
        tenant_id: int = 0,
        cache: Optional[VersionedMaterializedCache] = None,
        wal: Optional[WALWriter] = None,
        wal_lock: Optional[threading.Lock] = None,
        initial_committed_requests: Optional[Dict[str, Dict[str, Any]]] = None,
        initial_T: int = 0,
        initial_version: Optional[int] = None,
        initial_state_packed: Optional[torch.Tensor] = None,
        initial_ckpts: Optional[Dict[int, Optional[torch.Tensor]]] = None,
        initial_sessions: Optional[Tuple[Optional[torch.Tensor], ...]] = None,
        initial_deleted: Optional[FrozenSet[int]] = None,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> None:
        self.dw = dw
        self.K = K
        self.tenant_id = tenant_id
        self.cache = cache
        self.wal = wal
        self.wal_lock = wal_lock
        self.model_id = model_id
        self.ebr = EBRManager()
        self._cas_lock = threading.Lock()
        self._committed_requests: Dict[str, Dict[str, Any]] = dict(initial_committed_requests or {})

        init_ver = initial_T if initial_version is None else initial_version
        init_sess = tuple([None] * initial_T) if initial_sessions is None else tuple(initial_sessions)
        init_ck = dict(initial_ckpts) if initial_ckpts is not None else {}
        init_del = frozenset(initial_deleted) if initial_deleted is not None else frozenset()

        self._head: MVCCSnapshot = MVCCSnapshot(
            version=init_ver,
            T=initial_T,
            K=K,
            state_packed=initial_state_packed,
            ckpts=init_ck,
            sessions=init_sess,
            deleted=init_del,
            checksum=fast_tensor_checksum(initial_state_packed) if initial_state_packed is not None else 0,
        )
        self.cas_attempts = 0
        self.cas_commits = 0
        self.cas_conflicts = 0
        self.wal_frames_written = 0
        self.idempotent_hits = 0

    def read_with_materialized_cache(self, reader_id: Any) -> Dict[str, Any]:
        with self.ebr.pin(f"reader-{reader_id}"):
            snap = self._head
            if snap.freed:
                return {"uaf": True, "torn": False, "stale": False, "version": -1, "state_packed": None}
            torn = (
                (fast_tensor_checksum(snap.state_packed) != snap.checksum)
                if snap.state_packed is not None
                else (snap.checksum != 0)
            )
            expected_bytes, expected_adapter_ck = materialize_adapter_from_state(snap.state_packed)
            stale = False
            cache_hit = False
            if self.cache is not None:
                entry = self.cache.lookup(self.tenant_id, snap.version, snap.checksum)
                if entry is not None:
                    cache_hit = True
                    if entry.adapter_checksum != expected_adapter_ck or entry.state_checksum != snap.checksum:
                        stale = True
                else:
                    self.cache.put_if_valid(
                        self.tenant_id, snap.version, snap.checksum, expected_bytes, expected_adapter_ck
                    )
            return {
                "uaf": snap.freed,
                "torn": torn,
                "stale": stale,
                "cache_hit": cache_hit,
                "version": snap.version,
                "T": snap.T,
                "state_packed": snap.state_packed,
            }

    def append_update(
        self,
        session_unpacked: torch.Tensor,
        worker_id: Optional[Any] = None,
        request_id: Optional[str] = None,
        after_head_read_hook: Optional[Callable[[MVCCSnapshot, int], None]] = None,
        crash_point: Optional[str] = None,
    ) -> int:
        """
        Supports all 9 crash injection points:
          1. before_wal_write
          2. half_wal_write
          3. after_wal_write_before_fsync
          4. after_wal_fsync_before_manifest
          5. after_manifest_tmp_write_before_replace
          6. after_manifest_replace
          7. before_memory_root_publish
          8. after_memory_root_publish_before_reply
          9. (None / after_client_reply)
        """
        wid = f"writer-{worker_id if worker_id is not None else threading.get_ident()}"
        retries = 0
        while True:
            if request_id is not None:
                with self._cas_lock:
                    if request_id in self._committed_requests:
                        self.idempotent_hits += 1
                        return int(self._committed_requests[request_id]["seq"])

            with self.ebr.pin(wid):
                base = self._head
                if after_head_read_hook is not None:
                    after_head_read_hook(base, retries)
                if base.freed:
                    raise RuntimeError("Writer UAF detected in append_update!")

                new_T = base.T + 1
                with torch.no_grad():
                    h_prev = (
                        unpack_state(base.state_packed, reader_layers=READER_LAYERS)
                        if base.state_packed is not None
                        else None
                    )
                    h_new = self.dw.update(h_prev, session_unpacked)
                    new_packed = pack_state(h_new, encoder_layers=ENCODER_LAYERS).contiguous()

                new_ckpts = dict(base.ckpts)
                created_ckpt_t: Optional[int] = None
                if new_T % self.K == 0:
                    new_ckpts[new_T] = new_packed
                    created_ckpt_t = new_T

                candidate = MVCCSnapshot(
                    version=base.version + 1,
                    T=new_T,
                    K=self.K,
                    state_packed=new_packed,
                    ckpts=new_ckpts,
                    sessions=base.sessions + (session_unpacked,),
                    deleted=base.deleted,
                    checksum=fast_tensor_checksum(new_packed),
                )

                with self._cas_lock:
                    if request_id is not None and request_id in self._committed_requests:
                        self.idempotent_hits += 1
                        return int(self._committed_requests[request_id]["seq"])

                    self.cas_attempts += 1
                    if self._head is base:
                        if self.wal is not None:
                            q_p = pack_state(session_unpacked, encoder_layers=ENCODER_LAYERS)
                            req_meta = {"seq": new_T, "version": candidate.version}

                            # Write MDC9 checkpoint file BEFORE manifest commit (only registered if manifest commits!)
                            if created_ckpt_t is not None and self.wal.manifest_path is not None:
                                ck_dir = self.wal.manifest_path.parent / "ckpts"
                                ck_dir.mkdir(parents=True, exist_ok=True)
                                write_checkpoint_file(
                                    ck_dir / ckpt_filename(self.wal.generation, self.tenant_id, created_ckpt_t),
                                    ckpt_t=created_ckpt_t,
                                    state_packed=new_packed,
                                    codec=self.wal.codec,
                                    tenant_id=self.tenant_id,
                                    state_version=candidate.version,
                                    generation=self.wal.generation,
                                    max_seq=new_T,
                                    model_id=self.model_id,
                                )

                            wal_ctx = self.wal_lock if self.wal_lock is not None else _null_ctx()
                            with wal_ctx:
                                self.wal.append(
                                    OP_WAL_DELTA,
                                    self.tenant_id,
                                    new_T,
                                    q_p.numpy().tobytes(),
                                    request_id=request_id,
                                    request_result=req_meta,
                                    new_ckpt_t=created_ckpt_t,
                                    crash_point=crash_point,
                                )
                                self.wal.fsync(crash_point=crash_point)
                            self.wal_frames_written += 1

                        if crash_point == "before_memory_root_publish":
                            raise SimulatedCrashError("before_memory_root_publish")

                        self._head = candidate
                        if request_id is not None:
                            self._committed_requests[request_id] = {"seq": new_T, "version": candidate.version}
                        if self.cache is not None:
                            self.cache.invalidate_on_publish(self.tenant_id, candidate.version)
                        self.cas_commits += 1
                        self.ebr.retire(base, est_bytes=PACKED_STATE_BYTES)

                        if crash_point == "after_memory_root_publish_before_reply":
                            raise SimulatedCrashError("after_memory_root_publish_before_reply")
                        return new_T
                    else:
                        self.cas_conflicts += 1
                        retries += 1

    def delete_session(
        self,
        k: int,
        worker_id: Optional[Any] = None,
        purge_physical: bool = True,
        request_id: Optional[str] = None,
        after_head_read_hook: Optional[Callable[[MVCCSnapshot, int], None]] = None,
    ) -> bool:
        wid = f"deleter-{worker_id if worker_id is not None else threading.get_ident()}"
        retries = 0
        while True:
            if request_id is not None:
                with self._cas_lock:
                    if request_id in self._committed_requests:
                        self.idempotent_hits += 1
                        return bool(self._committed_requests[request_id]["deleted"])

            with self.ebr.pin(wid):
                base = self._head
                if after_head_read_hook is not None:
                    after_head_read_hook(base, retries)
                if base.freed:
                    raise RuntimeError("Writer UAF detected in delete_session!")

                if k < 1 or k > base.T or k in base.deleted:
                    return False

                new_deleted = base.deleted | frozenset({k})
                c = ((k - 1) // self.K) * self.K
                new_ckpts: Dict[int, Optional[torch.Tensor]] = {
                    ck_t: ck_val for ck_t, ck_val in base.ckpts.items() if ck_t <= c
                }

                with torch.no_grad():
                    if c == 0:
                        h: Optional[torch.Tensor] = None
                    else:
                        ck_packed = base.ckpts[c]
                        h = unpack_state(ck_packed, reader_layers=READER_LAYERS) if ck_packed is not None else None

                    for t in range(c + 1, base.T + 1):
                        if t not in new_deleted:
                            s_t = base.sessions[t - 1]
                            assert s_t is not None, f"Live session {t} unexpectedly purged!"
                            h = self.dw.update(h, s_t)
                        if t % self.K == 0:
                            new_ckpts[t] = (
                                pack_state(h, encoder_layers=ENCODER_LAYERS).contiguous()
                                if h is not None
                                else None
                            )
                    new_packed = (
                        pack_state(h, encoder_layers=ENCODER_LAYERS).contiguous()
                        if h is not None
                        else None
                    )

                if purge_physical:
                    sess_list = list(base.sessions)
                    sess_list[k - 1] = None
                    new_sessions: Tuple[Optional[torch.Tensor], ...] = tuple(sess_list)
                else:
                    new_sessions = base.sessions

                candidate = MVCCSnapshot(
                    version=base.version + 1,
                    T=base.T,
                    K=self.K,
                    state_packed=new_packed,
                    ckpts=new_ckpts,
                    sessions=new_sessions,
                    deleted=new_deleted,
                    checksum=fast_tensor_checksum(new_packed) if new_packed is not None else 0,
                )

                with self._cas_lock:
                    if request_id is not None and request_id in self._committed_requests:
                        self.idempotent_hits += 1
                        return bool(self._committed_requests[request_id]["deleted"])

                    self.cas_attempts += 1
                    if self._head is base:
                        if self.wal is not None:
                            req_meta = {"deleted": True, "k": k, "version": candidate.version}
                            wal_ctx = self.wal_lock if self.wal_lock is not None else _null_ctx()
                            with wal_ctx:
                                self.wal.append(
                                    OP_DELETE,
                                    self.tenant_id,
                                    k,
                                    struct.pack("<Q", k),
                                    request_id=request_id,
                                    request_result=req_meta,
                                )
                                self.wal.fsync()
                            self.wal_frames_written += 1

                        self._head = candidate
                        if request_id is not None:
                            self._committed_requests[request_id] = {"deleted": True, "k": k, "version": candidate.version}
                        if self.cache is not None:
                            self.cache.invalidate_on_publish(self.tenant_id, candidate.version)
                        self.cas_commits += 1
                        self.ebr.retire(base, est_bytes=PACKED_STATE_BYTES)
                        return True
                    else:
                        self.cas_conflicts += 1
                        retries += 1


# ============================================================================
# C04 FIX: Unified reopen_tenant_store(...) Restoring Full Lifecycle State
# ============================================================================
def reopen_tenant_store(
    tenant_id: int,
    store_dir: Path,
    dw: DeltaWriter,
    enc: LocalTextDeltaEncoder,
    codec: ZstdCodec,
    K: int = 10,
    cache: Optional[VersionedMaterializedCache] = None,
    coordinator: Optional[DirectoryCoordinator] = None,
    wal_lock: Optional[threading.Lock] = None,
) -> Tuple[FixedCoWMVCCStore, WALWriter, Dict[str, Any]]:
    """
    Unified cold-restart helper (C04 fix):
      1. Runs recover_store_dir(..., reconstruct_full_lifecycle=True) under Manifest-as-Commit-Point
         Protocol A (truncating any uncommitted WAL tail strictly beyond manifest commit point).
      2. Restores ALL tenant lifecycle components into FixedCoWMVCCStore:
         - live state_packed & logical_version,
         - high_watermark (max_seq),
         - deleted tombstone set,
         - ALL valid MDC9-verified checkpoints (including checkpoints < c_start),
         - historical live sessions reconstructed from the verified WAL,
         - committed_request_ids dedup map,
         - active WALWriter bound to the current manifest generation.
    """
    rec = recover_store_dir(
        store_dir,
        dw,
        enc,
        codec,
        cleanup_orphans=True,
        reconstruct_full_lifecycle=True,
    )
    manifest = rec["manifest"]
    manifest_path = store_dir / "manifest.json"
    active_wal_path = store_dir / str(manifest["wal_file"])
    manifest_K = int(manifest.get("K", K))
    model_id = str(manifest.get("model_id", DEFAULT_MODEL_ID))

    wal = WALWriter(
        active_wal_path,
        codec,
        append_mode=True,
        manifest_path=manifest_path,
        coordinator=coordinator,
        K=manifest_K,
        model_id=model_id,
    )

    t_info = rec["tenants"].get(tenant_id)
    if t_info is None:
        store = FixedCoWMVCCStore(
            dw=dw,
            K=manifest_K,
            tenant_id=tenant_id,
            cache=cache,
            wal=wal,
            wal_lock=wal_lock,
            initial_committed_requests=dict(manifest.get("committed_request_ids", {}).get(str(tenant_id), {})),
            initial_T=0,
            initial_version=0,
            initial_state_packed=None,
            initial_ckpts={},
            initial_sessions=(),
            initial_deleted=frozenset(),
            model_id=model_id,
        )
    else:
        store = FixedCoWMVCCStore(
            dw=dw,
            K=manifest_K,
            tenant_id=tenant_id,
            cache=cache,
            wal=wal,
            wal_lock=wal_lock,
            initial_committed_requests=t_info["committed_request_ids"],
            initial_T=t_info["max_T"],
            initial_version=t_info["logical_version"],
            initial_state_packed=t_info["recovered_packed"],
            initial_ckpts=t_info["rebuilt_ckpts"],
            initial_sessions=t_info["restored_sessions"],
            initial_deleted=t_info["deleted"],
            model_id=model_id,
        )

    return store, wal, rec


# ============================================================================
# TEST SUITE 1: 9-Point Crash Recovery Fault-Injection Matrix (B11)
# ============================================================================
def run_crash_9point_matrix(
    dw: DeltaWriter,
    enc: LocalTextDeltaEncoder,
    codec: ZstdCodec,
    work_dir: Path,
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("Suite 1 (B11 Fix): 9-Point Crash Recovery Fault-Injection Matrix")
    print("=" * 78)

    q = [make_session_pair(seed=80000 + i)[1] for i in range(15)]
    gt_12 = ground_truth_replay(dw, q[:12], frozenset())
    gt_13 = ground_truth_replay(dw, q[:13], frozenset())

    crash_specs = [
        (1, "before_wal_write", False, 12, 12),
        (2, "half_wal_write", False, 12, 12),
        (3, "after_wal_write_before_fsync", False, 12, 12),
        (4, "after_wal_fsync_before_manifest", False, 12, 12),
        (5, "after_manifest_tmp_write_before_replace", False, 12, 12),
        (6, "after_manifest_replace", True, 13, 13),
        (7, "before_memory_root_publish", True, 13, 13),
        (8, "after_memory_root_publish_before_reply", True, 13, 13),
        (9, "after_client_reply", True, 13, 13),
    ]

    matrix_rows: List[Dict[str, Any]] = []
    for idx, point, expect_committed_before_retry, exp_manifest_lsn, exp_rec_T in crash_specs:
        d = work_dir / f"crash_pt_{idx}_{point}"
        d.mkdir(parents=True, exist_ok=True)
        wp = d / "wal_gen_000001.wal"
        mp = d / "manifest.json"

        w = WALWriter(wp, codec, manifest_path=mp, K=10, wal_mode="delta_wal")
        s = FixedCoWMVCCStore(dw=dw, K=10, tenant_id=1, wal=w)
        for i in range(12):
            seq = s.append_update(q[i], worker_id="a", request_id=str(i))
            assert seq == i + 1
        committed_off_12 = load_manifest(mp)["committed_end_offset"]

        crashed_as_expected = False
        pre_crash_reply_seq: Optional[int] = None
        if point == "after_client_reply":
            pre_crash_reply_seq = s.append_update(q[12], worker_id="a", request_id="12")
            assert pre_crash_reply_seq == 13
            crashed_as_expected = True
        else:
            try:
                s.append_update(q[12], worker_id="a", request_id="12", crash_point=point)
            except SimulatedCrashError as exc:
                crashed_as_expected = (exc.point == point)
        assert crashed_as_expected, f"Crash point {point} failed to trigger!"
        wal_size_before_recovery = wp.stat().st_size
        w.close(flush=False)

        # Cold restart via unified reopen_tenant_store
        s_re, w_re, rec = reopen_tenant_store(1, d, dw, enc, codec, K=10)
        wal_size_after_recovery = (d / rec["manifest"]["wal_file"]).stat().st_size
        rec_manifest_lsn = int(rec["manifest"]["committed_lsn"])
        rec_T = s_re._head.T

        assert rec_manifest_lsn == exp_manifest_lsn, (
            f"{point}: expected manifest_lsn={exp_manifest_lsn}, got {rec_manifest_lsn}"
        )
        assert rec_T == exp_rec_T, f"{point}: expected recovered_T={exp_rec_T}, got {rec_T}"

        if not expect_committed_before_retry:
            assert max_abs_diff_packed(s_re._head.state_packed, gt_12) == 0.0
            assert wal_size_after_recovery == committed_off_12, (
                f"{point}: uncommitted tail not truncated! {wal_size_after_recovery} != {committed_off_12}"
            )
        else:
            assert max_abs_diff_packed(s_re._head.state_packed, gt_13) == 0.0

        # Client retries request_id='12'
        returned_seq = s_re.append_update(q[12], worker_id="b", request_id="12")
        diff_vs_once = max_abs_diff_packed(s_re._head.state_packed, gt_13)
        assert returned_seq == 13, f"{point}: DUPLICATE/WRONG seq={returned_seq} (expected 13)!"
        assert diff_vs_once == 0.0, f"{point}: state diverged! diff={diff_vs_once}"
        if expect_committed_before_retry:
            assert s_re.idempotent_hits == 1 and s_re.wal_frames_written == 0
        else:
            assert s_re.idempotent_hits == 0 and s_re.wal_frames_written == 1
        w_re.close()

        # Verify durability on a second cold restart
        s_final, w_final, rec_final = reopen_tenant_store(1, d, dw, enc, codec, K=10)
        final_diff = max_abs_diff_packed(s_final._head.state_packed, gt_13)
        assert s_final._head.T == 13 and rec_final["manifest"]["committed_lsn"] == 13 and final_diff == 0.0
        w_final.close()

        row = {
            "point_id": idx,
            "crash_point": point,
            "committed_before_crash": expect_committed_before_retry,
            "wal_bytes_before_recovery": wal_size_before_recovery,
            "wal_bytes_after_recovery": wal_size_after_recovery,
            "uncommitted_bytes_truncated": rec["scan"].uncommitted_bytes_discarded,
            "recovered_manifest_lsn": rec_manifest_lsn,
            "recovered_T": rec_T,
            "retry_request_id": "12",
            "retry_deduplicated": expect_committed_before_retry,
            "returned_seq": returned_seq,
            "max_abs_diff_vs_once": diff_vs_once,
            "post_restart_durable_diff": final_diff,
            "passed": True,
        }
        matrix_rows.append(row)
        print(
            f"  [Pt {idx}/9] {point:<41s} | rec_T={rec_T:2d} | trunc={rec['scan'].uncommitted_bytes_discarded:6d}B "
            f"| retry_seq={returned_seq} | dedup={str(expect_committed_before_retry):<5s} | diff={diff_vs_once}"
        )

    return {"passed": True, "total_points": len(matrix_rows), "rows": matrix_rows}


# ============================================================================
# TEST SUITE 2: Exact r5-boundary.py Regressions (C04 + B11)
# ============================================================================
def run_r5_boundary_regressions(
    dw: DeltaWriter,
    enc: LocalTextDeltaEncoder,
    codec: ZstdCodec,
    work_dir: Path,
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("Suite 2 (r5-boundary.py Regressions): delete1, delete11, manifest, control")
    print("=" * 78)

    q = [make_session_pair(seed=80000 + i)[1] for i in range(15)]
    out: Dict[str, Any] = {}

    for test in ("delete1", "delete11", "manifest", "control"):
        d = work_dir / f"r5_boundary_{test}"
        d.mkdir(parents=True, exist_ok=True)
        wp = d / "wal_gen_000001.wal"
        mp = d / "manifest.json"
        w = WALWriter(wp, codec, manifest_path=mp, K=10, wal_mode="delta_wal")
        s = FixedCoWMVCCStore(dw=dw, K=10, tenant_id=1, wal=w)
        for i in range(12):
            s.append_update(q[i], worker_id="a", request_id=str(i))

        if test in ("manifest", "control"):
            global write_manifest
            old_wm = write_manifest

            def _interrupt(*args: Any, **kwargs: Any) -> None:
                raise OSError("injected after WAL sync before manifest publication")

            if test == "manifest":
                write_manifest = _interrupt  # type: ignore[assignment]
            try:
                s.append_update(q[12], worker_id="a", request_id="12")
            except OSError:
                pass
            finally:
                write_manifest = old_wm
        w.close(flush=False)

        # Reopen via unified reopen_tenant_store (C04 fix!)
        s2, w2, rec = reopen_tenant_store(1, d, dw, enc, codec, K=10)
        m_lsn = int(rec["manifest"]["committed_lsn"])
        rec_T = s2._head.T

        if test.startswith("delete"):
            del_k = int(test[6:])
            del_ok = s2.delete_session(del_k, worker_id="b")
            gt = ground_truth_replay(dw, q[:12], frozenset({del_k}))
            diff = max_abs_diff_packed(s2._head.state_packed, gt)
            assert del_ok is True and diff == 0.0, f"r5-boundary {test} failed: del_ok={del_ok}, diff={diff}"
            w2.close()
            # Cold restart again to confirm delete durability
            s3, w3, _ = reopen_tenant_store(1, d, dw, enc, codec, K=10)
            diff_post = max_abs_diff_packed(s3._head.state_packed, gt)
            assert diff_post == 0.0
            w3.close()
            out[test] = {
                "passed": True,
                "manifest_lsn_on_reopen": m_lsn,
                "recovered_T": rec_T,
                "deleted_k": del_k,
                "delete_returned": del_ok,
                "max_abs_diff_vs_gt": diff,
                "post_restart_diff": diff_post,
            }
            print(f"  [r5-boundary:{test:<8s}] PASS | manifest_lsn={m_lsn} rec_T={rec_T} del_ok={del_ok} diff={diff}")
        else:
            gt13 = ground_truth_replay(dw, q[:13], frozenset())
            retry_seq = s2.append_update(q[12], worker_id="b", request_id="12")
            diff = max_abs_diff_packed(s2._head.state_packed, gt13)
            if test == "manifest":
                assert m_lsn == 12 and rec_T == 12, f"manifest case expected T=12, got {rec_T}"
            else:
                assert m_lsn == 13 and rec_T == 13, f"control case expected T=13, got {rec_T}"
            assert retry_seq == 13 and diff == 0.0, f"r5-boundary {test} failed: seq={retry_seq}, diff={diff}"
            w2.close()
            out[test] = {
                "passed": True,
                "manifest_lsn_on_reopen": m_lsn,
                "recovered_T": rec_T,
                "retry_seq": retry_seq,
                "max_abs_diff_vs_once": diff,
            }
            print(f"  [r5-boundary:{test:<8s}] PASS | manifest_lsn={m_lsn} rec_T={rec_T} retry_seq={retry_seq} diff={diff}")

    return {"passed": True, "cases": out}


# ============================================================================
# TEST SUITE 3: Full Multi-Restart Lifecycle Chain (C04)
# ============================================================================
def run_full_lifecycle_chain(
    dw: DeltaWriter,
    enc: LocalTextDeltaEncoder,
    codec: ZstdCodec,
    work_dir: Path,
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("Suite 3 (C04 Full Lifecycle Chain): Write 1..20 -> Del 7 -> Restart #1 ->")
    print("  Del 11 -> Append 21 -> Compact (G1->G2) -> Restart #2 -> Del 1 -> Restart #3")
    print("=" * 78)

    d = work_dir / "full_lifecycle_chain"
    d.mkdir(parents=True, exist_ok=True)
    wp = d / "wal_gen_000001.wal"
    mp = d / "manifest.json"
    coord = DirectoryCoordinator(d)

    q = [make_session_pair(seed=91000 + i)[1] for i in range(21)]
    steps: List[Dict[str, Any]] = []

    # Step 1: Write 1..20 (C10, C20 on disk)
    w1 = WALWriter(wp, codec, manifest_path=mp, coordinator=coord, K=10, wal_mode="delta_wal")
    s1 = FixedCoWMVCCStore(dw=dw, K=10, tenant_id=1, wal=w1)
    for i in range(20):
        seq = s1.append_update(q[i], worker_id="init", request_id=f"req-{i+1}")
        assert seq == i + 1
    m1 = load_manifest(mp)
    assert m1["valid_checkpoints"]["1"] == [10, 20]
    assert (d / "ckpts" / ckpt_filename(1, 1, 10)).exists()
    assert (d / "ckpts" / ckpt_filename(1, 1, 20)).exists()
    steps.append({"step": "write_1_to_20", "generation": 1, "T": s1._head.T, "on_disk_ckpts": m1["valid_checkpoints"]["1"]})

    # Step 2: Delete 7
    assert s1.delete_session(7, worker_id="del7", request_id="del-7") is True
    gt_after_del7 = ground_truth_replay(dw, q[:20], frozenset({7}))
    assert max_abs_diff_packed(s1._head.state_packed, gt_after_del7) == 0.0
    w1.close()
    steps.append({"step": "delete_7", "generation": 1, "deleted": sorted(s1._head.deleted), "diff_vs_gt": 0.0})

    # Step 3: Cold Restart #1
    s2, w2, rec1 = reopen_tenant_store(1, d, dw, enc, codec, K=10, coordinator=coord)
    assert s2._head.T == 20 and s2._head.deleted == frozenset({7})
    assert set(s2._head.ckpts.keys()) == {10, 20}
    assert max_abs_diff_packed(s2._head.state_packed, gt_after_del7) == 0.0
    steps.append({
        "step": "cold_restart_1",
        "generation": rec1["generation"],
        "T": s2._head.T,
        "deleted": sorted(s2._head.deleted),
        "restored_ckpt_keys": sorted(s2._head.ckpts.keys()),
        "diff_vs_gt": 0.0,
    })

    # Step 4: Delete 11 (uses C10!)
    assert s2.delete_session(11, worker_id="del11", request_id="del-11") is True
    gt_after_del7_11 = ground_truth_replay(dw, q[:20], frozenset({7, 11}))
    assert max_abs_diff_packed(s2._head.state_packed, gt_after_del7_11) == 0.0
    steps.append({"step": "delete_11", "generation": 1, "deleted": sorted(s2._head.deleted), "diff_vs_gt": 0.0})

    # Step 5: Append 21
    seq21 = s2.append_update(q[20], worker_id="app21", request_id="req-21")
    assert seq21 == 21
    gt_21_skip_7_11 = ground_truth_replay(dw, q[:21], frozenset({7, 11}))
    assert max_abs_diff_packed(s2._head.state_packed, gt_21_skip_7_11) == 0.0
    steps.append({"step": "append_21", "generation": 1, "T": s2._head.T, "diff_vs_gt": 0.0})

    # Step 6: Compact (Gen 1 -> Gen 2)
    comp = compact_generation(d, codec, deleted_keys=set(), dw=dw, encoder=enc, coordinator=coord, rebuild_checkpoints=True)
    assert comp["old_generation"] == 1 and comp["new_generation"] == 2
    assert comp["valid_checkpoints"]["1"] == [10, 20]
    w2.close(flush=False)
    steps.append({
        "step": "compact_gen1_to_gen2",
        "old_generation": comp["old_generation"],
        "new_generation": comp["new_generation"],
        "kept_records": comp["kept_records"],
        "purged_records": comp["purged_records"],
        "valid_checkpoints": comp["valid_checkpoints"]["1"],
    })

    # Step 7: Cold Restart #2 (Gen 2)
    s3, w3, rec2 = reopen_tenant_store(1, d, dw, enc, codec, K=10, coordinator=coord)
    assert rec2["generation"] == 2 and w3.generation == 2
    assert s3._head.T == 21 and s3._head.deleted == frozenset({7, 11})
    assert set(s3._head.ckpts.keys()) == {10, 20}
    assert max_abs_diff_packed(s3._head.state_packed, gt_21_skip_7_11) == 0.0
    assert max_abs_diff_packed(s3._head.ckpts[10], ground_truth_replay(dw, q[:21], frozenset({7, 11}), up_to_t=10)) == 0.0
    assert max_abs_diff_packed(s3._head.ckpts[20], ground_truth_replay(dw, q[:21], frozenset({7, 11}), up_to_t=20)) == 0.0
    steps.append({
        "step": "cold_restart_2",
        "generation": rec2["generation"],
        "T": s3._head.T,
        "deleted": sorted(s3._head.deleted),
        "restored_ckpt_keys": sorted(s3._head.ckpts.keys()),
        "c_start": rec2["tenants"][1]["c_start"],
        "diff_vs_gt": 0.0,
    })

    # Step 8: Delete 1 (after Gen 2 restart!)
    assert s3.delete_session(1, worker_id="del1", request_id="del-1") is True
    final_deleted = frozenset({1, 7, 11})
    gt_final = ground_truth_replay(dw, q[:21], final_deleted)
    gt_c10 = ground_truth_replay(dw, q[:21], final_deleted, up_to_t=10)
    gt_c20 = ground_truth_replay(dw, q[:21], final_deleted, up_to_t=20)

    diff_final_state = max_abs_diff_packed(s3._head.state_packed, gt_final)
    diff_c10 = max_abs_diff_packed(s3._head.ckpts[10], gt_c10)
    diff_c20 = max_abs_diff_packed(s3._head.ckpts[20], gt_c20)
    assert diff_final_state == 0.0 and diff_c10 == 0.0 and diff_c20 == 0.0
    w3.close()
    steps.append({
        "step": "delete_1_post_compaction_restart",
        "generation": 2,
        "deleted": sorted(s3._head.deleted),
        "state_max_abs_diff": diff_final_state,
        "c10_max_abs_diff": diff_c10,
        "c20_max_abs_diff": diff_c20,
    })

    # Step 9: Cold Restart #3 (confirm final durability after post-compaction delete)
    s4, w4, rec3 = reopen_tenant_store(1, d, dw, enc, codec, K=10, coordinator=coord)
    diff_r3_state = max_abs_diff_packed(s4._head.state_packed, gt_final)
    diff_r3_c10 = max_abs_diff_packed(s4._head.ckpts[10], gt_c10)
    diff_r3_c20 = max_abs_diff_packed(s4._head.ckpts[20], gt_c20)
    assert s4._head.deleted == final_deleted and diff_r3_state == 0.0 and diff_r3_c10 == 0.0 and diff_r3_c20 == 0.0
    w4.close()
    steps.append({
        "step": "cold_restart_3_final_verify",
        "generation": rec3["generation"],
        "T": s4._head.T,
        "deleted": sorted(s4._head.deleted),
        "state_max_abs_diff": diff_r3_state,
        "c10_max_abs_diff": diff_r3_c10,
        "c20_max_abs_diff": diff_r3_c20,
    })

    print(
        f"  [Full Lifecycle Chain] PASS | final T=21, deleted={sorted(final_deleted)}, "
        f"state_diff={diff_final_state}, C10_diff={diff_c10}, C20_diff={diff_c20}, restart3_diff={diff_r3_state}"
    )
    return {
        "passed": True,
        "final_T": 21,
        "final_deleted": sorted(final_deleted),
        "final_state_max_abs_diff": diff_final_state,
        "final_c10_max_abs_diff": diff_c10,
        "final_c20_max_abs_diff": diff_c20,
        "cold_restart_3_max_abs_diff": diff_r3_state,
        "steps": steps,
    }


# ============================================================================
# TEST SUITE 4: Regression Guard for B01–B10 (+ B12, B13)
# ============================================================================
def run_b01_to_b10_regression_guard(
    dw: DeltaWriter,
    encoder: LocalTextDeltaEncoder,
    codec: ZstdCodec,
    work_dir: Path,
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("Suite 4 (Regression Guard): B01–B10 + B12 + B13 Core Invariants")
    print("=" * 78)
    results: Dict[str, Any] = {}

    # B01: Committed whole-frame loss & truncation detection
    b01_dir = work_dir / "b01"
    b01_dir.mkdir(parents=True, exist_ok=True)
    wal_p = b01_dir / "wal_gen_000001.wal"
    man_p = b01_dir / "manifest.json"
    w = WALWriter(wal_p, codec, manifest_path=man_p, wal_mode="text_wal")
    frame_ends: List[int] = []
    for sid in (1, 2, 3):
        w.append(OP_WAL_TEXT, 1, sid, f"committed_session_{sid}_payload_data".encode("utf-8"))
        frame_ends.append(w._current_offset)
    w.fsync()
    c_lsn, c_off = w.committed_lsn, w.committed_offset
    w.close()
    orig_bytes = wal_p.read_bytes()
    assert c_lsn == 3 and c_off == len(orig_bytes)

    for cname, mutated in [
        ("remove_last_1", orig_bytes[: frame_ends[1]]),
        ("remove_last_2", orig_bytes[: frame_ends[0]]),
        ("remove_all_3", b""),
        ("trunc_hdr", orig_bytes[: frame_ends[1] + 10]),
        ("trunc_pay", orig_bytes[: frame_ends[1] + WAL_HEADER_SIZE + 2]),
    ]:
        tp = b01_dir / f"{cname}.wal"
        tp.write_bytes(mutated)
        sha0 = file_sha256(tp)
        raised = False
        try:
            scan_wal(tp, codec, committed_lsn=c_lsn, committed_end_offset=c_off, truncate_uncommitted_tail=True)
        except CommittedWALCorruptionError:
            raised = True
        assert raised and sha0 == file_sha256(tp), f"B01 failed on {cname}"

    # Uncommitted partial tail AND complete uncommitted 4th frame both truncated back to c_off!
    tail_p = b01_dir / "uncommitted_tail.wal"
    tail_p.write_bytes(orig_bytes + b"MDW9" + b"\x01\x00\x03\x00" + b"PARTIAL_TAIL")
    st1 = scan_wal(tail_p, codec, committed_lsn=c_lsn, committed_end_offset=c_off, truncate_uncommitted_tail=True)
    assert len(st1.records) == 3 and st1.truncated_on_disk and tail_p.read_bytes() == orig_bytes

    extra_frame, _, _ = encode_wal_frame(OP_WAL_TEXT, 1, 4, b"uncommitted_complete_frame_4", codec)
    tail_complete = b01_dir / "uncommitted_complete.wal"
    tail_complete.write_bytes(orig_bytes + extra_frame)
    st2 = scan_wal(tail_complete, codec, committed_lsn=c_lsn, committed_end_offset=c_off, truncate_uncommitted_tail=True)
    assert len(st2.records) == 3 and st2.truncated_on_disk and tail_complete.read_bytes() == orig_bytes
    results["B01_committed_whole_frame_loss"] = {"passed": True}
    print("  [B01] PASS: 5 committed loss/truncation cases rejected + partial & complete uncommitted tails truncated")

    # B02: MDW9 full header + payload CRC32
    f2_off = frame_ends[0]
    b02_muts = [
        ("op_type", f2_off + 6, lambda b: b ^ 0x01),
        ("tenant_id", f2_off + 8, lambda b: b ^ 0x02),
        ("seq_or_sid", f2_off + 16, lambda b: b ^ 0x01),
        ("raw_len", f2_off + 24, lambda b: b ^ 0x01),
        ("comp_len", f2_off + 28, lambda b: b ^ 0x01),
        ("payload", f2_off + WAL_HEADER_SIZE + 1, lambda b: b ^ 0xFF),
        ("magic", f2_off + 3, lambda b: ord("8")),
        ("version", f2_off + 4, lambda b: 99),
    ]
    for mname, idx, fn in b02_muts:
        mut = bytearray(orig_bytes)
        mut[idx] = fn(mut[idx])
        tp = b01_dir / f"b02_{mname}.wal"
        tp.write_bytes(bytes(mut))
        raised = False
        try:
            scan_wal(tp, codec, committed_lsn=c_lsn, committed_end_offset=c_off, truncate_uncommitted_tail=True)
        except CommittedWALCorruptionError:
            raised = True
        assert raised, f"B02 failed on {mname}"
    results["B02_mdw9_header_payload_crc32"] = {"passed": True, "mutations_rejected": len(b02_muts)}
    print(f"  [B02] PASS: all {len(b02_muts)} MDW9 header/payload/magic/version mutations rejected")

    # B03: Corrupt compaction abort
    b03_dir = work_dir / "b03"
    b03_dir.mkdir(parents=True, exist_ok=True)
    b03_wal, b03_man = b03_dir / "wal_gen_000001.wal", b03_dir / "manifest.json"
    w3 = WALWriter(b03_wal, codec, manifest_path=b03_man, wal_mode="text_wal")
    f_ends_3 = []
    for sid in (1, 2, 3):
        w3.append(OP_WAL_TEXT, 1, sid, b"abcdef")
        f_ends_3.append(w3._current_offset)
    w3.close()
    raw3 = bytearray(b03_wal.read_bytes())
    raw3[f_ends_3[1] - 1] ^= 0x01
    b03_wal.write_bytes(bytes(raw3))
    w_sha, m_sha = file_sha256(b03_wal), file_sha256(b03_man)
    for fn in (
        lambda: recover_store_dir(b03_dir, dw, encoder, codec),
        lambda: compact_generation(b03_dir, codec, deleted_keys={(1, 3)}, dw=dw, encoder=encoder),
    ):
        raised = False
        try:
            fn()
        except CommittedWALCorruptionError:
            raised = True
        assert raised
    assert file_sha256(b03_wal) == w_sha and file_sha256(b03_man) == m_sha
    results["B03_corrupt_compaction_abort"] = {"passed": True}
    print("  [B03] PASS: recover & compaction aborted on corrupt committed frame; WAL + manifest unchanged")

    # B04/B05: Multi-tenant composite (tid, sid) isolation
    b04_dir = work_dir / "b04_b05"
    b04_dir.mkdir(parents=True, exist_ok=True)
    w4 = WALWriter(b04_dir / "wal_gen_000001.wal", codec, manifest_path=b04_dir / "manifest.json", K=10, wal_mode="text_wal")
    tx1 = [generate_realistic_transcript(101), generate_realistic_transcript(102)]
    tx2 = [generate_realistic_transcript(201), generate_realistic_transcript(202)]
    q1 = [unpack_state(encoder.encode_text_to_packed(t)) for t in tx1]
    q2 = [unpack_state(encoder.encode_text_to_packed(t)) for t in tx2]
    w4.append(OP_WAL_TEXT, 1, 1, tx1[0].encode("utf-8"))
    w4.append(OP_WAL_TEXT, 2, 1, tx2[0].encode("utf-8"))
    w4.append(OP_WAL_TEXT, 1, 2, tx1[1].encode("utf-8"))
    w4.append(OP_WAL_TEXT, 2, 2, tx2[1].encode("utf-8"))
    w4.close()
    compact_generation(b04_dir, codec, deleted_keys={(1, 1)}, dw=dw, encoder=encoder)
    rec4 = recover_store_dir(b04_dir, dw, encoder, codec)
    assert max_abs_diff_packed(rec4["tenants"][1]["recovered_packed"], ground_truth_replay(dw, q1, frozenset({1}))) == 0.0
    assert max_abs_diff_packed(rec4["tenants"][2]["recovered_packed"], ground_truth_replay(dw, q2, frozenset())) == 0.0
    results["B04_B05_multitenant_isolation"] = {"passed": True}
    print("  [B04/B05] PASS: multi-tenant (tid, sid) composite key isolation exact (diff=0.0)")

    # B06: Reopen LSN continuity
    b06_dir = work_dir / "b06"
    b06_dir.mkdir(parents=True, exist_ok=True)
    b06_wal, b06_man = b06_dir / "wal_gen_000001.wal", b06_dir / "manifest.json"
    tx6 = [generate_realistic_transcript(600 + i) for i in range(1, 6)]
    q6 = [unpack_state(encoder.encode_text_to_packed(t)) for t in tx6]
    w6 = WALWriter(b06_wal, codec, manifest_path=b06_man, K=10, wal_mode="text_wal")
    for s in (1, 2, 3):
        w6.append(OP_WAL_TEXT, 1, s, tx6[s - 1].encode("utf-8"))
    w6.close()
    w6b = WALWriter(b06_wal, codec, append_mode=True, manifest_path=b06_man)
    assert w6b.committed_lsn == 3
    w6b.append(OP_WAL_TEXT, 1, 4, tx6[3].encode("utf-8"))
    w6b.close()
    w6c = WALWriter(b06_wal, codec, append_mode=True, manifest_path=b06_man)
    assert w6c.committed_lsn == 4
    w6c.append(OP_WAL_TEXT, 1, 5, tx6[4].encode("utf-8"))
    w6c.close()
    rec6 = recover_store_dir(b06_dir, dw, encoder, codec)
    assert rec6["manifest"]["committed_lsn"] == 5 and len(rec6["scan"].records) == 5
    assert max_abs_diff_packed(rec6["tenants"][1]["recovered_packed"], ground_truth_replay(dw, q6, frozenset())) == 0.0
    results["B06_reopen_lsn_continuity"] = {"passed": True, "committed_lsn": 5}
    print("  [B06] PASS: reopen LSN continuity (3 -> 4 -> 5, diff=0.0)")

    # B07 + B12 + B13: Old C20 non-resurrection, MDC9 identity checks, HWM preservation
    b07_dir = work_dir / "b07"
    b07_dir.mkdir(parents=True, exist_ok=True)
    tx20 = [generate_realistic_transcript(700 + i) for i in range(1, 21)]
    q20 = [unpack_state(encoder.encode_text_to_packed(t)) for t in tx20]
    gt20_pre = ground_truth_replay(dw, q20, frozenset())
    gt20_skip7 = ground_truth_replay(dw, q20, frozenset({7}))

    def _build20(dd: Path) -> None:
        dd.mkdir(parents=True, exist_ok=True)
        (dd / "ckpts").mkdir(parents=True, exist_ok=True)
        ww = WALWriter(dd / "wal_gen_000001.wal", codec, manifest_path=dd / "manifest.json", K=10, wal_mode="text_wal")
        h_loc = None
        with torch.no_grad():
            for s in range(1, 21):
                ww.append(OP_WAL_TEXT, 1, s, tx20[s - 1].encode("utf-8"))
                h_loc = dw.update(h_loc, q20[s - 1])
                if s % 10 == 0:
                    ww.fsync()
                    write_checkpoint_file(
                        dd / "ckpts" / ckpt_filename(1, 1, s),
                        ckpt_t=s, state_packed=pack_state(h_loc), codec=codec,
                        tenant_id=1, state_version=s, generation=1, max_seq=s, model_id=DEFAULT_MODEL_ID,
                    )
                    ww.register_checkpoint_in_manifest(1, s)
        ww.close()

    _build20(b07_dir)
    compact_generation(b07_dir, codec, deleted_keys={(1, 7)}, dw=dw, encoder=encoder)
    rec7 = recover_store_dir(b07_dir, dw, encoder, codec)
    assert max_abs_diff_packed(rec7["tenants"][1]["recovered_packed"], gt20_skip7) == 0.0
    assert max_abs_diff_packed(rec7["tenants"][1]["recovered_packed"], gt20_pre) > 0.0
    results["B07_old_C20_non_resurrection"] = {"passed": True}
    print("  [B07] PASS: old C20 never resurrected after delete(7) + compaction (diff=0.0)")

    # B08: Stale writer fencing across compaction
    b08_dir = work_dir / "b08"
    b08_dir.mkdir(parents=True, exist_ok=True)
    coord = DirectoryCoordinator(b08_dir)
    w8 = WALWriter(b08_dir / "wal_gen_000001.wal", codec, manifest_path=b08_dir / "manifest.json", coordinator=coord, wal_mode="text_wal")
    w8.append(OP_WAL_TEXT, 1, 1, b"s1")
    w8.append(OP_WAL_TEXT, 1, 2, b"s2")
    w8.fsync()
    compact_generation(b08_dir, codec, deleted_keys={(1, 1)}, dw=dw, encoder=encoder, coordinator=coord)
    fenced = False
    try:
        w8.append(OP_WAL_TEXT, 1, 3, b"s3_stale")
    except StaleWALGenerationError:
        fenced = True
    w8.close(flush=False)
    assert fenced
    results["B08_stale_writer_fencing"] = {"passed": True}
    print("  [B08] PASS: stale writer fenced with StaleWALGenerationError after compaction")

    # B09: 5 Compaction crash points
    b09_dir = work_dir / "b09"
    for cp, exp_gen in [
        ("after_new_wal_write", 1),
        ("after_new_wal_fsync", 1),
        ("before_manifest_swap", 1),
        ("after_manifest_swap", 2),
        ("during_old_gen_cleanup", 2),
    ]:
        cpd = b09_dir / cp
        _build20(cpd)
        crashed = False
        try:
            compact_generation(cpd, codec, deleted_keys={(1, 7)}, dw=dw, encoder=encoder, crash_point=cp)
        except SimulatedCrashError:
            crashed = True
        assert crashed
        rcp = recover_store_dir(cpd, dw, encoder, codec)
        exp_gt = gt20_pre if exp_gen == 1 else gt20_skip7
        assert rcp["generation"] == exp_gen and max_abs_diff_packed(rcp["tenants"][1]["recovered_packed"], exp_gt) == 0.0
    results["B09_compaction_crash_points"] = {"passed": True, "points_verified": 5}
    print("  [B09] PASS: all 5 compaction crash points recover complete generation (g or g+1)")

    # B10: Short writes + I/O failures (ENOSPC, fsync EIO)
    b10_dir = work_dir / "b10"
    b10_dir.mkdir(parents=True, exist_ok=True)
    # Short 1-byte write
    d1b = b10_dir / "short1"
    d1b.mkdir()
    w10a = WALWriter(d1b / "wal_gen_000001.wal", codec, manifest_path=d1b / "manifest.json",
                     write_fn=lambda fd, buf: os.write(fd, buf[:1]), wal_mode="text_wal")
    w10a.append(OP_WAL_TEXT, 1, 1, tx20[0].encode("utf-8"))
    w10a.close()
    assert max_abs_diff_packed(recover_store_dir(d1b, dw, encoder, codec)["tenants"][1]["recovered_packed"],
                               ground_truth_replay(dw, [q20[0]], frozenset())) == 0.0
    # fsync EIO
    df = b10_dir / "fsync_eio"
    df.mkdir()
    fail_f = [False]
    w10b = WALWriter(df / "wal_gen_000001.wal", codec, manifest_path=df / "manifest.json",
                     fsync_fn=lambda fd: (_ for _ in ()).throw(OSError(errno.EIO, "EIO")) if fail_f[0] else os.fsync(fd),
                     wal_mode="text_wal")
    w10b.append(OP_WAL_TEXT, 1, 1, tx20[0].encode("utf-8"))
    w10b.fsync()
    fail_f[0] = True
    w10b.append(OP_WAL_TEXT, 1, 2, tx20[1].encode("utf-8"))
    eio_caught = False
    try:
        w10b.fsync()
    except OSError as exc:
        eio_caught = (exc.errno == errno.EIO)
    w10b.close(flush=False)
    assert eio_caught and w10b.committed_lsn == 1 and load_manifest(df / "manifest.json")["committed_lsn"] == 1
    results["B10_short_writes_and_io_failures"] = {"passed": True}
    print("  [B10] PASS: 1-byte short write exact + fsync EIO leaves committed_lsn intact")

    # B12: Swapped C10/C20 identity check
    b12_dir = work_dir / "b12"
    _build20(b12_dir)
    p10, p20 = b12_dir / "ckpts" / ckpt_filename(1, 1, 10), b12_dir / "ckpts" / ckpt_filename(1, 1, 20)
    b10, b20 = p10.read_bytes(), p20.read_bytes()
    p10.write_bytes(b20)
    p20.write_bytes(b10)
    r12 = recover_store_dir(b12_dir, dw, encoder, codec)
    assert len(r12["corrupted_ckpts_detected"]) == 2
    assert max_abs_diff_packed(r12["tenants"][1]["recovered_packed"], gt20_pre) == 0.0
    results["B12_mdc9_identity_checks"] = {"passed": True}
    print("  [B12] PASS: swapped C10/C20 checkpoints rejected by MDC9 identity check; fallback diff=0.0")

    # B13: High-watermark preservation after deleting all 1..20
    b13_dir = work_dir / "b13"
    _build20(b13_dir)
    compact_generation(b13_dir, codec, deleted_keys={(1, k) for k in range(1, 21)}, dw=dw, encoder=encoder)
    r13 = recover_store_dir(b13_dir, dw, encoder, codec)
    assert r13["tenants"][1]["recovered_packed"] is None and r13["tenants"][1]["next_seq"] == 21
    results["B13_high_watermark_no_id_reuse"] = {"passed": True, "next_seq": 21}
    print("  [B13] PASS: high-watermark preserved (next_seq=21) after full delete 1..20")

    return {"passed": True, "invariants": results}


# ============================================================================
# Main Entrypoint
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 8 v5: Zero-Reject Transactional Correctness (B11 + C04)")
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_DEFAULT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    dw = DeltaWriter(seed=42)
    enc = LocalTextDeltaEncoder(seed=1337)
    codec = ZstdCodec(level=3)

    with tempfile.TemporaryDirectory(prefix="exp8_v5_lifecycle_") as tmp:
        work_dir = Path(tmp)
        suite1 = run_crash_9point_matrix(dw, enc, codec, work_dir)
        suite2 = run_r5_boundary_regressions(dw, enc, codec, work_dir)
        suite3 = run_full_lifecycle_chain(dw, enc, codec, work_dir)
        suite4 = run_b01_to_b10_regression_guard(dw, enc, codec, work_dir)

    elapsed_s = round(time.perf_counter() - t0, 3)
    report = {
        "experiment": "exp8_v5_lifecycle",
        "protocol": "Manifest-as-Commit-Point Protocol A + Unified reopen_tenant_store",
        "all_passed": bool(suite1["passed"] and suite2["passed"] and suite3["passed"] and suite4["passed"]),
        "elapsed_seconds": elapsed_s,
        "crash_9point_matrix": suite1,
        "r5_boundary_regressions": suite2,
        "full_lifecycle_chain": suite3,
        "regression_guard_b01_to_b13": suite4,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 78)
    print(f"ALL SUITES PASSED: {report['all_passed']} (elapsed={elapsed_s}s)")
    print(f"Saved JSON report to: {args.out_json}")
    print("=" * 78)


if __name__ == "__main__":
    main()
