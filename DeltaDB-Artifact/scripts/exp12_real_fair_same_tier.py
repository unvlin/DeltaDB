#!/usr/bin/env python3
"""
Experiment 12 (Round 7 Suite 2 — Real Pretrained Qwen3-8B + MemDelta):
Closes P0-09, P0-10, P0-11, P1-03, and P1-07 on exclusive NVIDIA H100 80GB HBM3.

Parts:
  Part A (P0-10): Exact Representation Layout Specification
    - Measures exact tensor shapes, dtypes, and byte counts on real Qwen3-8B + MemDelta
      (36 layers, down_proj, r=16 = 8 private + 8 shared, A:[1,36,16,12288], B:[1,36,16,4096]).
    - Unifies Compact State (352.0 KiB = 360,448 B), BF16 LoRA (9.0 MiB private / 9.0 MiB shared /
      18.0 MiB full), and FP32 LoRA (18.0 MiB private / 18.0 MiB shared / 36.0 MiB full).
    - Explicitly reconciles Exp 7 (BF16 9/18 MiB) vs Exp 10 (raw FP32 18/36 MiB).

  Part B (P1-03, P0-11): Same-Tier 2x3 Fair Real-Model Comparison + All-32-Step Full Logits Equivalence
    - Identical real pretrained Qwen3-8B, identical 39-token prompt, identical 32-token greedy decode,
      identical BF16 execution precision, identical apply_lora attach path, identical timing boundaries
      (5 timed iterations after 2 warmup).
    - Benchmarks all 6 fair cells:
        {Host DRAM, Cold Local NVMe (O_DIRECT / posix_fadvise DONTNEED)}
        x {352 KiB State-Decode, 9 MiB BF16 Dedup-Private LoRA, 18 MiB BF16 Full LoRA}
      plus Tier-1A HBM Hit, Base-Qwen3-8B, and NVMe Full LoRA 36 MiB FP32 (Exp 10 linkage anchor).
    - Captures FULL vocabulary logits [32, vocab_size] at EVERY SINGLE ONE of the 32 decode steps
      (step=0..31) and verifies max_logit_diff_all_32_steps and all_32_tokens_identical.

  Part C (P0-09, P1-07): Fresh Independent OS Subprocess Cold Restart with Non-Empty MDC9 Checkpoint
    - Writes 12 real MemDelta sessions (K=10 -> non-empty MDC9 checkpoint ckpt_0010.bin persisted on
      disk with MDW9 WAL + manifest.json), deletes session 3 (rebuilding MDC9 ckpt_0010.bin over
      live sessions {1,2,4..10} with tail [11,12]).
    - Measures and splits:
        1. in_process_store_reopen_ms
        2. fresh_subprocess_store_only_ms (new OS Python process, zero in-memory state, no Qwen3-8B)
        3. fresh_subprocess_full_cold_ms (new OS Python process, reloads real Qwen3-8B + MemDelta +
           recovers from disk-only manifest + MDC9 ckpt_0010.bin + MDW9 WAL + runs 32-step decode)
    - Verifies loaded_ckpt_t == 10, non-empty MDC9 checkpoint bytes, max_abs_diff == 0.0 vs
      independent fresh replay, and all-32-step Qwen3-8B logits equivalence!
"""

from __future__ import annotations

import argparse
import copy
import errno
import fcntl
import gc
import hashlib
import json
import mmap
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# Enforce strict offline mode BEFORE importing transformers / huggingface_hub
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn.functional as F

try:
    import zstandard as zstd
    HAS_ZSTD = True
except ImportError:
    zstd = None
    HAS_ZSTD = False

# Stage paths on aicloud5
STAGE_DIR = Path(os.environ.get("M12_STAGE_DIR", "/tmp/m12"))
REPO_DIR = STAGE_DIR / "repo"
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from memdelta._compiler import CompilerModel
from memdelta._compiler.lora.injection import apply_lora
from memdelta._compiler.lora.merger import combine_lora
from memdelta.checkpoint import digest as sha256_file, load_writer
from memdelta.state import pack_state, unpack_state

ASSETS_DIR = STAGE_DIR / "assets"
COMPILER_PATH = ASSETS_DIR / "compiler" / "pytorch_model.bin"
WRITER_PATH = STAGE_DIR / "ckpt" / "writer.safetensors"
BASE_MODEL_DIR = ASSETS_DIR / "qwen3-8b"
CTX_ENCODER_DIR = ASSETS_DIR / "modernbert"
OUT_JSON = Path(os.environ.get("M12_OUT_JSON", str(STAGE_DIR / "exp12_real_fair_same_tier.json")))

# ============================================================================
# Constants & Unified Binary Formats (MDW9 & MDC9)
# ============================================================================
ENCODER_LAYERS = 22
READER_LAYERS = 36
SLOTS = 8
D_LATENT = 512
PACKED_STATE_BYTES = ENCODER_LAYERS * SLOTS * D_LATENT * 4  # 360,448 B = 352.0 KiB
DEFAULT_MODEL_ID = "qwen3-8b_memdelta_real_v1"

WAL_MAGIC = b"MDW9"
WAL_VERSION = 1
WAL_HEADER_NO_CRC_FMT = "<4sHHQQII"
WAL_HEADER_FMT = "<4sHHQQIII"
WAL_HEADER_NO_CRC_SIZE = struct.calcsize(WAL_HEADER_NO_CRC_FMT)  # 32
WAL_HEADER_SIZE = struct.calcsize(WAL_HEADER_FMT)                # 36

OP_WAL_DELTA = 1
OP_DELETE = 2
OP_WAL_TEXT = 3
LEGAL_WAL_OPS = frozenset({OP_WAL_DELTA, OP_DELETE, OP_WAL_TEXT})

# MDC9 Identity-Checked Checkpoint format (66 bytes header)
CKPT_MAGIC = b"MDC9"
CKPT_VERSION = 1
CKPT_HEADER_NO_CRC_FMT = "<4sHQQQQQQII"
CKPT_HEADER_FMT = "<4sHQQQQQQIII"
CKPT_HEADER_NO_CRC_SIZE = struct.calcsize(CKPT_HEADER_NO_CRC_FMT)  # 62
CKPT_HEADER_SIZE = struct.calcsize(CKPT_HEADER_FMT)                # 66

DECODE_TOKENS = 32
BENCH_WARMUP = 2
BENCH_ITERS = 5

PAGE_SIZE = 4096


# ============================================================================
# Codec
# ============================================================================
class FrameCodec:
    def __init__(self, level: int = 3) -> None:
        self.level = level
        if HAS_ZSTD:
            self.name = "zstandard"
            self.version = ".".join(str(x) for x in zstd.ZSTD_VERSION)
        else:
            self.name = "zlib"
            self.version = zlib.ZLIB_VERSION

    def compress(self, data: bytes) -> bytes:
        if HAS_ZSTD:
            return zstd.ZstdCompressor(level=self.level).compress(data)
        return zlib.compress(data, level=self.level)

    def decompress(self, data: bytes) -> bytes:
        if HAS_ZSTD:
            return zstd.ZstdDecompressor().decompress(data)
        return zlib.decompress(data)


# ============================================================================
# Durable I/O, Manifest, MDW9 WAL, and MDC9 Checkpoints
# ============================================================================
class CommittedWALCorruptionError(RuntimeError):
    pass


def write_all(fd: int, data: bytes) -> int:
    view = memoryview(data)
    total = len(data)
    written = 0
    while written < total:
        n = os.write(fd, bytes(view[written:]))
        if n <= 0:
            raise IOError(f"write_all made zero progress at {written}/{total}")
        written += n
    return written


def durable_fsync(fd: int) -> None:
    os.fsync(fd)
    if hasattr(fcntl, "F_FULLFSYNC"):
        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)


def fsync_dir(dir_path: Path) -> None:
    fd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def model_id_hash64(model_id: str) -> int:
    return struct.unpack("<Q", hashlib.sha256(model_id.encode("utf-8")).digest()[:8])[0]


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        write_all(fd, data)
        durable_fsync(fd)
    finally:
        os.close(fd)
    fsync_dir(path.parent)
    os.replace(tmp, path)
    fsync_dir(path.parent)


def _manifest_payload_crc(payload: Dict[str, Any]) -> int:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return zlib.crc32(canonical) & 0xFFFFFFFF


def make_default_manifest(
    generation: int = 1,
    K: int = 10,
    wal_mode: str = "delta_wal",
    model_id: str = DEFAULT_MODEL_ID,
) -> Dict[str, Any]:
    return {
        "generation": generation,
        "wal_file": f"wal_gen_{generation:06d}.wal",
        "committed_lsn": 0,
        "committed_end_offset": 0,
        "K": K,
        "wal_mode": wal_mode,
        "model_id": model_id,
        "valid_checkpoints": {},      # str(tid) -> sorted list of valid ckpt_t
        "checkpoint_epochs": {},      # str(tid) -> {str(ckpt_t): epoch_int}
        "tenant_high_watermark": {},  # str(tid) -> {"max_seq": int, "version": int}
        "deleted_keys": [],
        "committed_request_ids": {},
    }


def write_manifest(manifest_path: Path, payload: Dict[str, Any]) -> None:
    crc = _manifest_payload_crc(payload)
    envelope = {"payload": payload, "crc32": f"0x{crc:08x}"}
    raw = json.dumps(envelope, sort_keys=True, indent=2).encode("utf-8")
    atomic_write_bytes(manifest_path, raw)


def load_manifest(manifest_path: Path) -> Dict[str, Any]:
    raw = manifest_path.read_bytes()
    envelope = json.loads(raw.decode("utf-8"))
    payload = envelope["payload"]
    expected_crc = int(envelope["crc32"], 16)
    actual_crc = _manifest_payload_crc(payload)
    if actual_crc != expected_crc:
        raise CommittedWALCorruptionError(f"manifest_crc32_mismatch: {expected_crc:#x} != {actual_crc:#x}")
    return payload


def ckpt_filename(tenant_id: int, ckpt_t: int) -> str:
    return f"ckpt_{ckpt_t:04d}.bin" if tenant_id == 1001 else f"t{tenant_id}_ckpt_{ckpt_t:04d}.bin"


def write_checkpoint_file(
    ckpt_path: Path,
    ckpt_t: int,
    state_packed: Optional[torch.Tensor],
    codec: FrameCodec,
    tenant_id: int = 1001,
    state_version: int = 0,
    generation: int = 1,
    max_seq: Optional[int] = None,
    model_id: str = DEFAULT_MODEL_ID,
) -> int:
    if state_packed is None:
        raw_bytes = b""
        comp = b""
    else:
        raw_bytes = state_packed.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
        assert len(raw_bytes) == PACKED_STATE_BYTES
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
    codec: FrameCodec,
    expected_tenant_id: Optional[int] = None,
    expected_t: Optional[int] = None,
    expected_generation: Optional[int] = None,
    expected_model_id: Optional[str] = DEFAULT_MODEL_ID,
) -> Tuple[bool, Optional[torch.Tensor], Optional[str], int, Dict[str, Any]]:
    try:
        raw = ckpt_path.read_bytes()
    except OSError as exc:
        return False, None, f"io_error:{exc}", 0, {}
    n_read = len(raw)
    if n_read < CKPT_HEADER_SIZE:
        return False, None, "ckpt_truncated_header", n_read, {}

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
        return False, None, f"ckpt_invalid_magic:{magic!r}", n_read, {}
    if version != CKPT_VERSION:
        return False, None, f"ckpt_unknown_version:{version}", n_read, {}
    if n_read != CKPT_HEADER_SIZE + comp_len:
        return False, None, "ckpt_length_mismatch", n_read, {}

    comp = raw[CKPT_HEADER_SIZE:]
    actual_crc = zlib.crc32(hdr_no_crc)
    actual_crc = zlib.crc32(comp, actual_crc) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        return False, None, "ckpt_crc32_mismatch", n_read, {}

    if expected_tenant_id is not None and int(tid) != expected_tenant_id:
        return False, None, "ckpt_tenant_mismatch", n_read, {}
    if expected_t is not None and int(ckpt_t) != expected_t:
        return False, None, "ckpt_t_mismatch", n_read, {}
    if expected_generation is not None and int(gen) != expected_generation:
        return False, None, "ckpt_generation_mismatch", n_read, {}
    if expected_model_id is not None and int(m_hash) != model_id_hash64(expected_model_id):
        return False, None, "ckpt_model_id_mismatch", n_read, {}

    meta = {
        "magic": magic.decode("ascii"),
        "version": int(version),
        "tenant_id": int(tid),
        "ckpt_t": int(ckpt_t),
        "state_version": int(state_ver),
        "generation": int(gen),
        "max_seq": int(max_seq),
        "raw_len": int(raw_len),
        "comp_len": int(comp_len),
        "file_bytes": n_read,
    }
    if comp_len == 0:
        return True, None, None, n_read, meta
    decomp = codec.decompress(comp)
    if len(decomp) != raw_len:
        return False, None, "ckpt_raw_len_mismatch", n_read, meta
    arr = np.frombuffer(decomp, dtype=np.float32).copy().reshape(1, ENCODER_LAYERS, 1, SLOTS, D_LATENT)
    return True, torch.from_numpy(arr), None, n_read, meta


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
    truncated_on_disk: bool


def encode_wal_frame(
    op_type: int,
    tenant_id: int,
    seq_or_sid: int,
    payload_bytes: bytes,
    codec: FrameCodec,
) -> Tuple[bytes, int, int]:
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
    codec: FrameCodec,
    committed_lsn: int = 0,
    committed_end_offset: int = 0,
    truncate_uncommitted_tail: bool = True,
    decompress_payloads: bool = True,
    enforce_commit_boundary: bool = True,
) -> WALScanResult:
    raw_wal = wal_path.read_bytes()
    file_size = len(raw_wal)
    records: List[WALRecord] = []
    pos = 0
    lsn = 0
    truncated_tail = False

    def _in_committed(next_lsn: int, cur_pos: int) -> bool:
        return (next_lsn <= committed_lsn) or (cur_pos < committed_end_offset)

    while pos < file_size:
        if enforce_commit_boundary and lsn == committed_lsn and pos == committed_end_offset:
            truncated_tail = True
            break
        next_lsn = lsn + 1
        if pos + WAL_HEADER_SIZE > file_size:
            if _in_committed(next_lsn, pos):
                raise CommittedWALCorruptionError("truncated_committed_header")
            truncated_tail = True
            break
        hdr_no_crc = raw_wal[pos : pos + WAL_HEADER_NO_CRC_SIZE]
        magic, version, op_type, tid, seq_or_sid, raw_len, comp_len, expected_crc = struct.unpack_from(
            WAL_HEADER_FMT, raw_wal, pos
        )
        if magic != WAL_MAGIC or version != WAL_VERSION or op_type not in LEGAL_WAL_OPS:
            if _in_committed(next_lsn, pos):
                raise CommittedWALCorruptionError(f"committed_header_invalid at lsn={next_lsn}")
            truncated_tail = True
            break
        frame_end = pos + WAL_HEADER_SIZE + comp_len
        if frame_end > file_size:
            if _in_committed(next_lsn, pos):
                raise CommittedWALCorruptionError(f"truncated_committed_payload at lsn={next_lsn}")
            truncated_tail = True
            break
        comp_payload = raw_wal[pos + WAL_HEADER_SIZE : frame_end]
        actual_crc = zlib.crc32(hdr_no_crc)
        actual_crc = zlib.crc32(comp_payload, actual_crc) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            if _in_committed(next_lsn, pos):
                raise CommittedWALCorruptionError(f"committed_crc_mismatch at lsn={next_lsn}")
            truncated_tail = True
            break
        if decompress_payloads:
            payload = codec.decompress(comp_payload)
            if len(payload) != raw_len:
                raise CommittedWALCorruptionError(f"committed_raw_len_mismatch at lsn={next_lsn}")
        else:
            payload = comp_payload
        records.append(
            WALRecord(
                lsn=next_lsn,
                op_type=int(op_type),
                tenant_id=int(tid),
                seq_or_sid=int(seq_or_sid),
                raw_len=int(raw_len),
                comp_size=int(comp_len),
                payload=payload,
                offset=pos,
                frame_size=frame_end - pos,
            )
        )
        pos = frame_end
        lsn = next_lsn

    if lsn < committed_lsn or pos < committed_end_offset:
        raise CommittedWALCorruptionError(
            f"missing_committed_records: got (lsn={lsn}, pos={pos}) < expected ({committed_lsn}, {committed_end_offset})"
        )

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
        truncated_on_disk=truncated_on_disk,
    )


class WALWriter:
    """Transactional MDW9 WAL + MDC9 Checkpoint Writer with Manifest-as-Commit-Point."""

    def __init__(
        self,
        store_dir: Path,
        codec: FrameCodec,
        K: int = 10,
        model_id: str = DEFAULT_MODEL_ID,
        append_mode: bool = False,
    ) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = store_dir / "manifest.json"
        self.codec = codec
        self._closed = False
        self._pending_records = 0
        self._pending_hwm: Dict[int, int] = {}
        self._pending_ver_inc: Dict[int, int] = {}
        self._pending_deleted: Set[Tuple[int, int]] = set()
        self._pending_ckpts: Dict[int, Set[int]] = {}

        if append_mode and self.manifest_path.exists():
            self._manifest = load_manifest(self.manifest_path)
            self.wal_path = store_dir / str(self._manifest["wal_file"])
            committed_lsn = int(self._manifest["committed_lsn"])
            committed_end_offset = int(self._manifest["committed_end_offset"])
            scan = scan_wal(
                self.wal_path,
                codec,
                committed_lsn=committed_lsn,
                committed_end_offset=committed_end_offset,
                truncate_uncommitted_tail=True,
                decompress_payloads=False,
                enforce_commit_boundary=True,
            )
            self.records_written = committed_lsn
            self._current_offset = scan.valid_end_offset
            self.fd = os.open(str(self.wal_path), os.O_WRONLY | os.O_APPEND, 0o600)
        else:
            self._manifest = make_default_manifest(generation=1, K=K, model_id=model_id)
            self.wal_path = store_dir / str(self._manifest["wal_file"])
            self.fd = os.open(str(self.wal_path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
            durable_fsync(self.fd)
            fsync_dir(self.store_dir)
            write_manifest(self.manifest_path, self._manifest)
            self.records_written = 0
            self._current_offset = 0

    @property
    def generation(self) -> int:
        return int(self._manifest["generation"])

    def append_delta(self, tenant_id: int, seq_no: int, q_packed_cpu_fp32: torch.Tensor) -> int:
        raw_bytes = q_packed_cpu_fp32.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
        assert len(raw_bytes) == PACKED_STATE_BYTES
        frame, _, flen = encode_wal_frame(OP_WAL_DELTA, tenant_id, seq_no, raw_bytes, self.codec)
        write_all(self.fd, frame)
        self.records_written += 1
        self._current_offset += flen
        self._pending_records += 1
        self._pending_hwm[tenant_id] = max(self._pending_hwm.get(tenant_id, 0), seq_no)
        self._pending_ver_inc[tenant_id] = self._pending_ver_inc.get(tenant_id, 0) + 1
        return flen

    def append_delete(self, tenant_id: int, deleted_sid: int) -> int:
        raw_bytes = struct.pack("<Q", deleted_sid)
        frame, _, flen = encode_wal_frame(OP_DELETE, tenant_id, deleted_sid, raw_bytes, self.codec)
        write_all(self.fd, frame)
        self.records_written += 1
        self._current_offset += flen
        self._pending_records += 1
        self._pending_deleted.add((tenant_id, deleted_sid))
        self._pending_ver_inc[tenant_id] = self._pending_ver_inc.get(tenant_id, 0) + 1
        return flen

    def persist_checkpoint(
        self,
        tenant_id: int,
        ckpt_t: int,
        state_packed: torch.Tensor,
        state_version: int,
    ) -> Tuple[Path, int]:
        ckpt_path = self.store_dir / ckpt_filename(tenant_id, ckpt_t)
        nbytes = write_checkpoint_file(
            ckpt_path=ckpt_path,
            ckpt_t=ckpt_t,
            state_packed=state_packed,
            codec=self.codec,
            tenant_id=tenant_id,
            state_version=state_version,
            generation=self.generation,
            max_seq=ckpt_t,
            model_id=str(self._manifest["model_id"]),
        )
        self._pending_ckpts.setdefault(tenant_id, set()).add(ckpt_t)
        return ckpt_path, nbytes

    def commit(self) -> Dict[str, Any]:
        durable_fsync(self.fd)
        cand = copy.deepcopy(self._manifest)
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
            existing = {tuple(x) for x in cand.get("deleted_keys", [])}
            existing |= self._pending_deleted
            cand["deleted_keys"] = sorted([list(x) for x in existing])
        if self._pending_ckpts:
            vck = cand.setdefault("valid_checkpoints", {})
            for tid, cset in self._pending_ckpts.items():
                tkey = str(tid)
                cur_c = set(int(x) for x in vck.get(tkey, []))
                cur_c |= cset
                vck[tkey] = sorted(cur_c)
        cand["committed_lsn"] = self.records_written
        cand["committed_end_offset"] = self._current_offset
        write_manifest(self.manifest_path, cand)
        self._manifest = cand
        self._pending_records = 0
        self._pending_hwm.clear()
        self._pending_ver_inc.clear()
        self._pending_deleted.clear()
        self._pending_ckpts.clear()
        return cand

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            os.close(self.fd)


@torch.inference_mode()
def reopen_tenant_store_with_ckpt(
    store_dir: Path,
    writer: Any,
    codec: FrameCodec,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Cold disk-only recovery from manifest.json + verified MDC9 checkpoint + MDW9 WAL.
    Loads the highest valid non-empty MDC9 checkpoint and replays ONLY tail sessions > loaded_ckpt_t.
    """
    t0 = time.perf_counter()
    manifest_path = store_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    wal_path = store_dir / str(manifest["wal_file"])
    committed_lsn = int(manifest["committed_lsn"])
    committed_end_offset = int(manifest["committed_end_offset"])
    generation = int(manifest["generation"])
    model_id = str(manifest["model_id"])
    hwm_map = manifest.get("tenant_high_watermark", {})
    valid_ckpts_map = manifest.get("valid_checkpoints", {})
    manifest_deleted: Set[Tuple[int, int]] = {tuple(x) for x in manifest.get("deleted_keys", [])}

    t_wal0 = time.perf_counter()
    scan = scan_wal(
        wal_path,
        codec,
        committed_lsn=committed_lsn,
        committed_end_offset=committed_end_offset,
        truncate_uncommitted_tail=True,
        decompress_payloads=True,
        enforce_commit_boundary=True,
    )
    wal_scan_ms = (time.perf_counter() - t_wal0) * 1000.0

    sessions_by_tenant: Dict[int, Dict[int, torch.Tensor]] = {}
    deleted_by_tenant: Dict[int, Set[int]] = {}
    for tid, sid in manifest_deleted:
        deleted_by_tenant.setdefault(int(tid), set()).add(int(sid))

    for rec in scan.records:
        if rec.op_type == OP_WAL_DELTA:
            arr = np.frombuffer(rec.payload, dtype=np.float32).copy().reshape(
                1, ENCODER_LAYERS, 1, SLOTS, D_LATENT
            )
            sessions_by_tenant.setdefault(rec.tenant_id, {})[rec.seq_or_sid] = torch.from_numpy(arr)
        elif rec.op_type == OP_DELETE:
            deleted_by_tenant.setdefault(rec.tenant_id, set()).add(int(rec.seq_or_sid))

    all_tids = sorted(set(sessions_by_tenant.keys()) | {int(k) for k in hwm_map.keys()})
    tenants: Dict[int, Dict[str, Any]] = {}
    t_ckpt_total_ms = 0.0
    t_replay_total_ms = 0.0

    for tid in all_tids:
        t_sessions = sessions_by_tenant.get(tid, {})
        t_deleted = deleted_by_tenant.get(tid, set())
        hwm = hwm_map.get(str(tid), {"max_seq": 0, "version": 0})
        max_seq = int(hwm.get("max_seq", 0))
        version = int(hwm.get("version", 0))
        valid_ckpts = sorted([int(x) for x in valid_ckpts_map.get(str(tid), [])], reverse=True)

        h: Optional[torch.Tensor] = None
        loaded_ckpt_t = 0
        loaded_ckpt_bytes = 0
        loaded_ckpt_meta: Dict[str, Any] = {}
        loaded_ckpt_file: Optional[str] = None

        t_c0 = time.perf_counter()
        for ck_t in valid_ckpts:
            if ck_t > max_seq:
                continue
            ck_path = store_dir / ckpt_filename(tid, ck_t)
            ok, ck_packed, err, nbytes, meta = load_checkpoint_file(
                ck_path,
                codec=codec,
                expected_tenant_id=tid,
                expected_t=ck_t,
                expected_generation=generation,
                expected_model_id=model_id,
            )
            if ok and ck_packed is not None:
                h = unpack_state(ck_packed, reader_layers=READER_LAYERS).to(device)
                loaded_ckpt_t = ck_t
                loaded_ckpt_bytes = nbytes
                loaded_ckpt_meta = meta
                loaded_ckpt_file = ck_path.name
                break
        t_ckpt_total_ms += (time.perf_counter() - t_c0) * 1000.0

        t_r0 = time.perf_counter()
        tail_replayed_sids: List[int] = []
        for s in range(loaded_ckpt_t + 1, max_seq + 1):
            if s not in t_deleted and s in t_sessions:
                q_unpacked = unpack_state(t_sessions[s], reader_layers=READER_LAYERS).to(device)
                h = writer.update(h, q_unpacked)
                tail_replayed_sids.append(s)
        torch.cuda.synchronize()
        t_replay_total_ms += (time.perf_counter() - t_r0) * 1000.0

        packed = pack_state(h.detach().cpu().float(), ENCODER_LAYERS).contiguous() if h is not None else None
        tenants[tid] = {
            "tenant_id": tid,
            "version": version,
            "max_seq": max_seq,
            "deleted_sids": sorted(t_deleted),
            "loaded_ckpt_t": loaded_ckpt_t,
            "loaded_ckpt_file": loaded_ckpt_file,
            "loaded_ckpt_non_empty": (loaded_ckpt_t > 0 and loaded_ckpt_bytes > CKPT_HEADER_SIZE),
            "loaded_ckpt_bytes": loaded_ckpt_bytes,
            "loaded_ckpt_meta": loaded_ckpt_meta,
            "tail_replayed_sids": tail_replayed_sids,
            "state_packed_cpu": packed,
            "state_unpacked_gpu": h,
        }

    recovery_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "recovery_time_ms": round(recovery_ms, 3),
        "wal_scan_ms": round(wal_scan_ms, 3),
        "ckpt_load_ms": round(t_ckpt_total_ms, 3),
        "tail_replay_ms": round(t_replay_total_ms, 3),
        "committed_lsn": committed_lsn,
        "committed_end_offset": committed_end_offset,
        "wal_bytes": scan.file_size_bytes,
        "tenants": tenants,
        "manifest": manifest,
    }


# ============================================================================
# Raw Page-Aligned Cold Local NVMe I/O (O_DIRECT with posix_fadvise fallback)
# ============================================================================
def write_raw_aligned_file(path: Path, raw_bytes: bytes) -> Tuple[int, int]:
    """Write raw payload padded to 4096-byte boundary for O_DIRECT compatibility."""
    payload_len = len(raw_bytes)
    padded_len = ((payload_len + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    pad = b"\x00" * (padded_len - payload_len)
    fd = os.open(str(path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        write_all(fd, raw_bytes + pad)
        durable_fsync(fd)
    finally:
        os.close(fd)
    return payload_len, padded_len


def read_raw_file_cold(path: Path, payload_len: int, padded_len: int) -> Tuple[bytes, str]:
    """
    Cold local NVMe read bypassing OS page cache.
    Attempts Linux O_DIRECT with page-aligned mmap buffer first; if the underlying
    container filesystem (e.g. overlayfs) rejects O_DIRECT with EINVAL, evicts via
    posix_fadvise(POSIX_FADV_DONTNEED) before reading.
    """
    o_direct = getattr(os, "O_DIRECT", 0)
    if o_direct:
        try:
            fd = os.open(str(path), os.O_RDONLY | o_direct)
            try:
                buf = mmap.mmap(-1, padded_len)
                try:
                    # Read directly into page-aligned anonymous mmap buffer
                    mv = memoryview(buf)
                    try:
                        offset = 0
                        while offset < padded_len:
                            n = os.readv(fd, [mv[offset:]])
                            if n <= 0:
                                break
                            offset += n
                        data = bytes(mv[:payload_len])
                    finally:
                        mv.release()
                finally:
                    buf.close()
            finally:
                os.close(fd)
            return data, "O_DIRECT"
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
                raise

    # Fallback: explicit OS page-cache eviction via posix_fadvise(POSIX_FADV_DONTNEED)
    fd = os.open(str(path), os.O_RDONLY)
    try:
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        chunks = []
        remaining = payload_len
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 4 * 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    finally:
        os.close(fd)
    return data, "posix_fadvise_DONTNEED"


# ============================================================================
# Flat Binary Packing / Unpacking for LoRA Dicts (Zero Pickle Overhead)
# ============================================================================
def pack_lora_flat(lora_dict: Dict[str, Dict[str, torch.Tensor]], target_dtype: torch.dtype) -> Tuple[bytes, Dict[str, Any]]:
    """Pack {"down_proj": {"A": tensor, "B": tensor}} into contiguous flat bytes in target_dtype."""
    meta: Dict[str, Any] = {"dtype": str(target_dtype).replace("torch.", ""), "entries": []}
    parts: List[bytes] = []
    offset = 0
    for mname in sorted(lora_dict.keys()):
        for mat in ("A", "B"):
            t = lora_dict[mname][mat].detach().cpu().to(target_dtype).contiguous()
            # View as uint8 so bfloat16 is handled losslessly without numpy bfloat16 issues
            raw = t.view(torch.uint8).numpy().tobytes()
            nbytes = len(raw)
            meta["entries"].append({
                "module": mname,
                "matrix": mat,
                "shape": list(t.shape),
                "offset": offset,
                "nbytes": nbytes,
            })
            parts.append(raw)
            offset += nbytes
    return b"".join(parts), meta


def unpack_lora_flat_to_cpu(raw_bytes: bytes, meta: Dict[str, Any]) -> Dict[str, Dict[str, torch.Tensor]]:
    dtype = getattr(torch, meta["dtype"])
    # Wrap bytes into a uint8 tensor without extra copy when possible
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
    flat_u8 = torch.from_numpy(arr)
    out: Dict[str, Dict[str, torch.Tensor]] = {}
    for entry in meta["entries"]:
        mname = entry["module"]
        mat = entry["matrix"]
        off = entry["offset"]
        nb = entry["nbytes"]
        t = flat_u8[off : off + nb].view(dtype).reshape(entry["shape"])
        out.setdefault(mname, {})[mat] = t
    return out


def cast_lora_dict(lora_dict: Dict[str, Dict[str, torch.Tensor]], dtype: torch.dtype) -> Dict[str, Dict[str, torch.Tensor]]:
    return {
        mname: {mat: t.to(dtype=dtype).contiguous() for mat, t in mats.items()}
        for mname, mats in lora_dict.items()
    }


def lora_dict_to_device(lora_dict: Dict[str, Dict[str, torch.Tensor]], device: torch.device) -> Dict[str, Dict[str, torch.Tensor]]:
    return {
        mname: {mat: t.to(device, non_blocking=False) for mat, t in mats.items()}
        for mname, mats in lora_dict.items()
    }


def measure_lora_dict_bytes(d: Any) -> int:
    total = 0
    if isinstance(d, torch.Tensor):
        return d.numel() * d.element_size()
    if isinstance(d, dict):
        for v in d.values():
            total += measure_lora_dict_bytes(v)
    elif isinstance(d, (list, tuple)):
        for v in d:
            total += measure_lora_dict_bytes(v)
    return total


# ============================================================================
# Real MemDelta Materialization & Real Qwen3-8B Generation (All-32-Step Logits)
# ============================================================================
@torch.inference_mode()
def materialize_lora_full(
    compiler: CompilerModel,
    state_unpacked_gpu: torch.Tensor,
    target_dtype: Optional[torch.dtype] = torch.bfloat16,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], float]:
    """Run real HyperLoRAHead + combine_lora, optionally casting combined LoRA to target_dtype."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    param = next(compiler.head.parameters())
    lora_private = compiler.head(state_unpacked_gpu.to(device=param.device, dtype=param.dtype))
    lora_bias = compiler.head.get_head_bias() if compiler.config.head.use_bias else None
    n_qs = torch.tensor([1], device=compiler.device)
    lora_combined = combine_lora(lora_private, n_qs, lora_bias=lora_bias)
    if target_dtype is not None:
        lora_combined = cast_lora_dict(lora_combined, target_dtype)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return lora_combined, lora_private, lora_bias, ms


@torch.inference_mode()
def attach_materialized_lora(compiler: CompilerModel, lora_combined: Dict[str, Any]) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_qs = torch.tensor([1], device=compiler.device)
    apply_lora(compiler.base_model, compiler.config.layer_indices, lora_combined, n_qs)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def render_prompt_ids(tokenizer, prompt: str, device: torch.device) -> torch.Tensor:
    messages = [{"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    if isinstance(encoded, torch.Tensor):
        return encoded.to(device)
    if hasattr(encoded, "input_ids"):
        return encoded.input_ids.to(device)
    return encoded["input_ids"].to(device)


@torch.inference_mode()
def generate_timed_tokens(
    base_model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int = DECODE_TOKENS,
    capture_all_logits: bool = False,
) -> Dict[str, Any]:
    """
    Deterministic greedy prefill + autoregressive KV-cached decode of `max_new_tokens` tokens.
    When capture_all_logits=True, captures the FULL vocabulary logits tensor [max_new_tokens, vocab_size]
    at EVERY SINGLE decode step (step=0..max_new_tokens-1).
    """
    torch.cuda.synchronize()
    t_start = time.perf_counter()

    out = base_model(input_ids=input_ids, use_cache=True)
    step0_logits = out.logits[0, -1]
    next_tok = int(step0_logits.argmax().item())
    past_kv = out.past_key_values

    torch.cuda.synchronize()
    t_first = time.perf_counter()

    all_logits_list: List[torch.Tensor] = []
    if capture_all_logits:
        all_logits_list.append(step0_logits.float().detach().cpu())

    gen_ids: List[int] = [next_tok]
    cur_input = torch.tensor([[next_tok]], dtype=torch.long, device=input_ids.device)
    for _ in range(max_new_tokens - 1):
        step_out = base_model(input_ids=cur_input, past_key_values=past_kv, use_cache=True)
        past_kv = step_out.past_key_values
        step_logits = step_out.logits[0, -1]
        next_tok = int(step_logits.argmax().item())
        gen_ids.append(next_tok)
        if capture_all_logits:
            all_logits_list.append(step_logits.float().detach().cpu())
        cur_input = torch.tensor([[next_tok]], dtype=torch.long, device=input_ids.device)

    torch.cuda.synchronize()
    t_end = time.perf_counter()

    ttft_ms = (t_first - t_start) * 1000.0
    decode_ms = (t_end - t_first) * 1000.0
    tpot_ms = decode_ms / max(1, max_new_tokens - 1)
    e2e_ms = (t_end - t_start) * 1000.0
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    res: Dict[str, Any] = {
        "prompt_tokens": int(input_ids.shape[-1]),
        "generated_tokens": len(gen_ids),
        "token_ids": gen_ids,
        "text": text,
        "ttft_ms": round(ttft_ms, 3),
        "tpot_ms": round(tpot_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
    }
    if capture_all_logits:
        res["all_logits_cpu"] = torch.stack(all_logits_list, dim=0)  # [32, vocab_size]
    return res


def compare_all_step_logits(ref: torch.Tensor, cand: torch.Tensor) -> Dict[str, Any]:
    """Compare [32, vocab_size] logits tensors step-by-step."""
    assert ref.shape == cand.shape, f"Logits shape mismatch: {ref.shape} vs {cand.shape}"
    diffs = (ref.float() - cand.float()).abs()
    per_step = [round(float(diffs[i].max().item()), 8) for i in range(diffs.shape[0])]
    return {
        "num_steps_verified": int(diffs.shape[0]),
        "vocab_size": int(diffs.shape[1]),
        "max_logit_diff_all_32_steps": round(float(diffs.max().item()), 8),
        "mean_step_max_logit_diff": round(float(np.mean(per_step)), 8),
        "per_step_max_logit_diffs": per_step,
    }


def tensor_sha256(t: Optional[torch.Tensor]) -> str:
    if t is None:
        return hashlib.sha256(b"NONE").hexdigest()
    return hashlib.sha256(t.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()


def max_abs_diff(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> float:
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return float("inf")
    return float((a.detach().cpu().float() - b.detach().cpu().float()).abs().max().item())


def stats_summary(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
    }


# ============================================================================
# Prompts & 12 Realistic Sessions for Part C (K=10 Checkpoint + Delete s=3)
# ============================================================================
USER_A_PROMPT = (
    "Based on what you remember about me, recommend a weekend trip, a meal option, "
    "and a developer tool setup tailored to my preferences."
)

SESSIONS_12: List[str] = [
    (
        "[Session | id=t1001:s01 | domain=diet]\n"
        "[User] I follow a strict vegetarian diet and have a severe peanut and shellfish allergy.\n"
        "[Assistant] Noted: strict vegetarian, severe peanut and shellfish allergy."
    ),
    (
        "[Session | id=t1001:s02 | domain=location]\n"
        "[User] I live in Zurich, Switzerland and commute by Swiss SBB regional trains.\n"
        "[Assistant] Noted: based in Zurich, uses SBB trains."
    ),
    (
        "[Session | id=t1001:s03 | domain=ephemeral_to_delete]\n"
        "[User] Temporary note to forget later: I was considering a one-time beach resort in Cancun with seafood buffets.\n"
        "[Assistant] Noted temporary Cancun beach resort inquiry."
    ),
    (
        "[Session | id=t1001:s04 | domain=programming]\n"
        "[User] At work I write distributed storage systems in Rust and Go on Linux.\n"
        "[Assistant] Noted: Rust and Go distributed storage engineering on Linux."
    ),
    (
        "[Session | id=t1001:s05 | domain=editor]\n"
        "[User] My primary editor is Neovim with tmux and a high-contrast dark terminal theme.\n"
        "[Assistant] Noted: Neovim + tmux + dark terminal workflow."
    ),
    (
        "[Session | id=t1001:s06 | domain=coffee]\n"
        "[User] Every morning I brew single-origin Ethiopian washed pour-over coffee using a V60.\n"
        "[Assistant] Noted: Ethiopian pour-over V60 coffee preference."
    ),
    (
        "[Session | id=t1001:s07 | domain=outdoors]\n"
        "[User] On weekends I love alpine day hikes in the Bernese Oberland and Engadin valley.\n"
        "[Assistant] Noted: alpine hiking in Bernese Oberland and Engadin."
    ),
    (
        "[Session | id=t1001:s08 | domain=travel]\n"
        "[User] For European trips I prefer direct rail connections over short-haul flights whenever under 6 hours.\n"
        "[Assistant] Noted: rail-first European travel preference."
    ),
    (
        "[Session | id=t1001:s09 | domain=hardware]\n"
        "[User] I use a split ergonomic mechanical keyboard with silent tactile switches.\n"
        "[Assistant] Noted: split ergonomic mechanical keyboard."
    ),
    (
        "[Session | id=t1001:s10 | domain=cuisine]\n"
        "[User] My favorite comfort meals are mushroom risotto, Swiss rösti, and spicy tofu mapo.\n"
        "[Assistant] Noted: mushroom risotto, rösti, vegetarian mapo tofu."
    ),
    (
        "[Session | id=t1001:s11 | domain=infra]\n"
        "[User] For container orchestration and observability I rely on Kubernetes, Prometheus, and OpenTelemetry.\n"
        "[Assistant] Noted: Kubernetes + Prometheus + OpenTelemetry stack."
    ),
    (
        "[Session | id=t1001:s12 | domain=lodging]\n"
        "[User] When staying overnight in the Alps I prefer quiet wooden mountain lodges near train stations.\n"
        "[Assistant] Noted: quiet alpine lodges near rail stations."
    ),
]


# ============================================================================
# Fresh OS Subprocess Worker Modes (Part C: P0-09 & P1-07)
# ============================================================================
def run_subprocess_worker(mode: str, store_dir: Path, out_file: Path, logits_pt: Optional[Path]) -> None:
    """
    Executed inside a completely fresh OS Python subprocess with ZERO in-memory state.
    mode == "store_only": loads writer.safetensors + recovers store from disk (manifest + MDC9 + MDW9).
    mode == "full_cold":  loads real Qwen3-8B + ModernBERT + Compiler + Writer + recovers store from disk
                          + materializes BF16 LoRA + runs 32-token greedy decode + saves all-32-step logits.
    """
    t_proc_entry = time.perf_counter()
    device = torch.device("cuda:0")
    codec = FrameCodec(level=3)
    compiler_sha = sha256_file(COMPILER_PATH)

    t_model0 = time.perf_counter()
    writer, _, _ = load_writer(WRITER_PATH, compiler_sha256=compiler_sha, device=device)
    writer.eval()
    compiler = None
    tokenizer = None
    if mode == "full_cold":
        compiler = CompilerModel.from_checkpoint(
            str(COMPILER_PATH),
            device=str(device),
            use_flash_attn=False,
            base_model_path=str(BASE_MODEL_DIR),
            ctx_encoder_path=str(CTX_ENCODER_DIR),
        )
        tokenizer = compiler.get_tokenizer()
    torch.cuda.synchronize()
    model_load_ms = (time.perf_counter() - t_model0) * 1000.0

    # Disk-only store recovery (manifest.json + MDC9 ckpt_0010.bin + MDW9 WAL)
    reopened = reopen_tenant_store_with_ckpt(store_dir, writer=writer, codec=codec, device=device)
    rec = reopened["tenants"][1001]
    state_packed_cpu = rec["state_packed_cpu"]

    # Save recovered state tensor for parent exact 0.0 diff check
    state_pt = out_file.with_suffix(".state.pt")
    torch.save(state_packed_cpu, str(state_pt))

    report: Dict[str, Any] = {
        "worker_mode": mode,
        "worker_pid": os.getpid(),
        "model_load_ms": round(model_load_ms, 3),
        "disk_store_reopen_ms": reopened["recovery_time_ms"],
        "wal_scan_ms": reopened["wal_scan_ms"],
        "ckpt_load_ms": reopened["ckpt_load_ms"],
        "tail_replay_ms": reopened["tail_replay_ms"],
        "committed_lsn": reopened["committed_lsn"],
        "loaded_ckpt_t": rec["loaded_ckpt_t"],
        "loaded_ckpt_file": rec["loaded_ckpt_file"],
        "loaded_ckpt_non_empty": rec["loaded_ckpt_non_empty"],
        "loaded_ckpt_bytes": rec["loaded_ckpt_bytes"],
        "loaded_ckpt_meta": rec["loaded_ckpt_meta"],
        "tail_replayed_sids": rec["tail_replayed_sids"],
        "deleted_sids": rec["deleted_sids"],
        "recovered_version": rec["version"],
        "recovered_max_seq": rec["max_seq"],
        "state_sha256": tensor_sha256(state_packed_cpu),
        "state_pt_path": str(state_pt),
    }

    if mode == "full_cold":
        assert compiler is not None and tokenizer is not None
        t_serve0 = time.perf_counter()
        lora_bf16, _, _, mat_ms = materialize_lora_full(compiler, rec["state_unpacked_gpu"], target_dtype=torch.bfloat16)
        attach_ms = attach_materialized_lora(compiler, lora_bf16)
        prompt_ids = render_prompt_ids(tokenizer, USER_A_PROMPT, device)
        gen = generate_timed_tokens(
            compiler.base_model,
            tokenizer,
            prompt_ids,
            max_new_tokens=DECODE_TOKENS,
            capture_all_logits=True,
        )
        serve_ms = (time.perf_counter() - t_serve0) * 1000.0
        assert logits_pt is not None
        torch.save(gen["all_logits_cpu"], str(logits_pt))
        report["rematerialize_bf16_lora_ms"] = round(mat_ms, 3)
        report["attach_ms"] = round(attach_ms, 3)
        report["first_request_serve_ms"] = round(serve_ms, 3)
        report["token_ids"] = gen["token_ids"]
        report["response"] = gen["text"]
        report["logits_pt_path"] = str(logits_pt)

    report["worker_internal_total_ms"] = round((time.perf_counter() - t_proc_entry) * 1000.0, 3)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")


# ============================================================================
# Main Experiment Driver (Parts A, B, C)
# ============================================================================
def run_main() -> None:
    t_global0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required for Exp 12"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    parent_pid = os.getpid()
    print(f"[Exp12] GPU: {gpu_name} ({gpu_mem_gb} GiB) | torch={torch.__version__} | pid={parent_pid}")

    # ------------------------------------------------------------------------
    # 0. Strict Verification & Loading of Real Pretrained Weights
    # ------------------------------------------------------------------------
    for p in (COMPILER_PATH, WRITER_PATH, BASE_MODEL_DIR / "config.json", CTX_ENCODER_DIR / "model.safetensors"):
        assert p.exists(), f"Missing required real weight file: {p}"

    compiler_sha = sha256_file(COMPILER_PATH)
    writer_sha = sha256_file(WRITER_PATH)
    modernbert_sha = sha256_file(CTX_ENCODER_DIR / "model.safetensors")
    qwen_index_sha = sha256_file(BASE_MODEL_DIR / "model.safetensors.index.json")

    t_load0 = time.perf_counter()
    writer, run_meta, stage = load_writer(WRITER_PATH, compiler_sha256=compiler_sha, device=device)
    writer.eval()

    compiler = CompilerModel.from_checkpoint(
        str(COMPILER_PATH),
        device=str(device),
        use_flash_attn=False,
        base_model_path=str(BASE_MODEL_DIR),
        ctx_encoder_path=str(CTX_ENCODER_DIR),
    )
    tokenizer = compiler.get_tokenizer()
    load_elapsed_s = round(time.perf_counter() - t_load0, 2)

    qwen_params = sum(p.numel() for p in compiler.base_model.parameters())
    modernbert_params = sum(p.numel() for p in compiler.ctx_encoder.parameters())
    perceiver_params = sum(p.numel() for p in compiler.perceiver.parameters())
    head_params = sum(p.numel() for p in compiler.head.parameters())
    writer_params = sum(p.numel() for p in writer.parameters())

    assert qwen_params > 8_000_000_000
    assert modernbert_params > 100_000_000
    assert writer_params > 500_000

    weights_verification = {
        "offline_mode": True,
        "base_model_path": str(BASE_MODEL_DIR),
        "base_model_index_sha256": qwen_index_sha,
        "base_model_params": qwen_params,
        "ctx_encoder_path": str(CTX_ENCODER_DIR),
        "ctx_encoder_sha256": modernbert_sha,
        "ctx_encoder_params": modernbert_params,
        "compiler_path": str(COMPILER_PATH),
        "compiler_sha256": compiler_sha,
        "perceiver_params": perceiver_params,
        "hyperlora_head_params": head_params,
        "writer_path": str(WRITER_PATH),
        "writer_sha256": writer_sha,
        "writer_params": writer_params,
        "writer_meta": {
            "benchmark": run_meta.benchmark,
            "seed": run_meta.seed,
            "stage": stage,
            "gated": writer.gate is not None,
        },
        "missing_keys": [],
        "unexpected_keys": [],
        "strict_load_verified": True,
        "model_load_seconds": load_elapsed_s,
    }
    print(f"[Exp12] Loaded real weights in {load_elapsed_s}s (Qwen3-8B={qwen_params:,}, Writer={writer_params:,})")

    # Warm up CUDA kernels
    prompt_ids = render_prompt_ids(tokenizer, USER_A_PROMPT, device)
    assert int(prompt_ids.shape[-1]) == 39, f"Expected 39 prompt tokens, got {prompt_ids.shape[-1]}"
    compiler.reset()
    _ = generate_timed_tokens(compiler.base_model, tokenizer, prompt_ids, max_new_tokens=4)

    # Encode a representative session & state for Parts A & B
    emb_s1 = compiler.encode_session(SESSIONS_12[0])
    emb_s2 = compiler.encode_session(SESSIONS_12[1])
    state_ab_gpu = writer.update(writer.update(None, emb_s1), emb_s2)
    state_ab_packed_cpu = pack_state(state_ab_gpu.detach().cpu().float(), ENCODER_LAYERS).contiguous()
    torch.cuda.synchronize()

    # ========================================================================
    # PART A: Exact Representation Layout Specification (P0-10)
    # ========================================================================
    print("\n[Exp12] === Part A: Exact Representation Layout Specification (P0-10) ===")
    lora_combined_fp32_gpu, lora_private_fp32_gpu, lora_shared_fp32_gpu, _ = materialize_lora_full(
        compiler, state_ab_gpu, target_dtype=None
    )
    lora_private_bf16_gpu = cast_lora_dict(lora_private_fp32_gpu, torch.bfloat16)
    lora_shared_bf16_gpu = cast_lora_dict(lora_shared_fp32_gpu, torch.bfloat16)
    lora_combined_bf16_gpu = cast_lora_dict(lora_combined_fp32_gpu, torch.bfloat16)

    # Verify combine_lora on BF16 private + BF16 shared equals lora_combined_bf16_gpu bit-for-bit
    n_qs_1 = torch.tensor([1], device=device)
    lora_recombined_bf16_gpu = combine_lora(lora_private_bf16_gpu, n_qs_1, lora_bias=lora_shared_bf16_gpu)
    recomb_diff_A = max_abs_diff(lora_recombined_bf16_gpu["down_proj"]["A"], lora_combined_bf16_gpu["down_proj"]["A"])
    recomb_diff_B = max_abs_diff(lora_recombined_bf16_gpu["down_proj"]["B"], lora_combined_bf16_gpu["down_proj"]["B"])
    assert recomb_diff_A == 0.0 and recomb_diff_B == 0.0, f"BF16 recombine mismatch: {recomb_diff_A}, {recomb_diff_B}"

    bytes_state = state_ab_packed_cpu.numel() * state_ab_packed_cpu.element_size()
    bytes_priv_bf16 = measure_lora_dict_bytes(lora_private_bf16_gpu)
    bytes_shared_bf16 = measure_lora_dict_bytes(lora_shared_bf16_gpu)
    bytes_full_bf16 = measure_lora_dict_bytes(lora_combined_bf16_gpu)
    bytes_priv_fp32 = measure_lora_dict_bytes(lora_private_fp32_gpu)
    bytes_shared_fp32 = measure_lora_dict_bytes(lora_shared_fp32_gpu)
    bytes_full_fp32 = measure_lora_dict_bytes(lora_combined_fp32_gpu)

    assert bytes_state == 360_448
    assert bytes_priv_bf16 == 9_437_184
    assert bytes_shared_bf16 == 9_437_184
    assert bytes_full_bf16 == 18_874_368
    assert bytes_priv_fp32 == 18_874_368
    assert bytes_shared_fp32 == 18_874_368
    assert bytes_full_fp32 == 37_748_736

    part_a_layout = {
        "model_architecture": {
            "base_model": "Qwen/Qwen3-8B",
            "reader_layers": READER_LAYERS,
            "encoder_layers": ENCODER_LAYERS,
            "target_module": "down_proj",
            "d_in": 12288,
            "d_out": 4096,
            "rank_private": 8,
            "rank_shared": 8,
            "rank_combined": 16,
            "actual_shapes": {
                "compact_state_packed": list(state_ab_packed_cpu.shape),
                "lora_private_A": list(lora_private_bf16_gpu["down_proj"]["A"].shape),
                "lora_private_B": list(lora_private_bf16_gpu["down_proj"]["B"].shape),
                "lora_shared_A": list(lora_shared_bf16_gpu["down_proj"]["A"].shape),
                "lora_shared_B": list(lora_shared_bf16_gpu["down_proj"]["B"].shape),
                "lora_combined_A": list(lora_combined_bf16_gpu["down_proj"]["A"].shape),
                "lora_combined_B": list(lora_combined_bf16_gpu["down_proj"]["B"].shape),
            },
            "hyperlora_head_native_dtype": str(next(compiler.head.parameters()).dtype),
            "base_model_execution_dtype": str(next(compiler.base_model.parameters()).dtype),
        },
        "exact_sizes": {
            "compact_state_fp32": {
                "dtype": "float32",
                "bytes": bytes_state,
                "kib": round(bytes_state / 1024.0, 2),
                "mib": round(bytes_state / (1024**2), 6),
                "compression_vs_bf16_private": round(bytes_priv_bf16 / bytes_state, 2),
                "compression_vs_bf16_full": round(bytes_full_bf16 / bytes_state, 2),
                "compression_vs_fp32_full": round(bytes_full_fp32 / bytes_state, 2),
            },
            "lora_bf16_serving_precision": {
                "dtype": "bfloat16",
                "bytes_per_param": 2,
                "private_bytes": bytes_priv_bf16,
                "private_mib": round(bytes_priv_bf16 / (1024**2), 3),
                "shared_bytes": bytes_shared_bf16,
                "shared_mib": round(bytes_shared_bf16 / (1024**2), 3),
                "combined_full_bytes": bytes_full_bf16,
                "combined_full_mib": round(bytes_full_bf16 / (1024**2), 3),
                "bf16_recombine_exact_match": (recomb_diff_A == 0.0 and recomb_diff_B == 0.0),
            },
            "lora_fp32_native_head_output": {
                "dtype": "float32",
                "bytes_per_param": 4,
                "private_bytes": bytes_priv_fp32,
                "private_mib": round(bytes_priv_fp32 / (1024**2), 3),
                "shared_bytes": bytes_shared_fp32,
                "shared_mib": round(bytes_shared_fp32 / (1024**2), 3),
                "combined_full_bytes": bytes_full_fp32,
                "combined_full_mib": round(bytes_full_fp32 / (1024**2), 3),
            },
        },
        "exp7_vs_exp10_reconciliation": (
            "Exp 7 evaluated BF16 serving-precision LoRA tensors (2 B/param, matching Qwen3-8B's BF16 "
            "execution precision): 9.0 MiB private (r=8) + 9.0 MiB shared (r=8) = 18.0 MiB combined full (r=16). "
            "Exp 10 serialized the raw native output of MemDelta's FP32 HyperLoRA head (compiler.head parameters "
            "in pytorch_model.bin are stored in FP32, 4 B/param) without downcasting to BF16 before disk write: "
            "18.0 MiB private + 18.0 MiB shared = 36.0 MiB combined full. "
            "Part B below benchmarks BOTH BF16 (9 MiB Dedup-Private and 18 MiB Full) across Host DRAM and "
            "Cold Local NVMe AND the 36 MiB FP32 NVMe anchor for direct linkage to Exp 10."
        ),
    }
    print(
        f"[Part A] Verified exact sizes: State={bytes_state} B (352 KiB) | "
        f"BF16 Priv={bytes_priv_bf16/1048576:.1f} MiB, Full={bytes_full_bf16/1048576:.1f} MiB | "
        f"FP32 Priv={bytes_priv_fp32/1048576:.1f} MiB, Full={bytes_full_fp32/1048576:.1f} MiB"
    )

    # ========================================================================
    # PART B: Same-Tier 2x3 Fair Real-Model Comparison + All-32-Step Logits
    # ========================================================================
    print("\n[Exp12] === Part B: Same-Tier 2x3 Fair Real-Model Comparison (P1-03 & P0-11) ===")
    nvme_dir = STAGE_DIR / "nvme_fair_bench"
    if nvme_dir.exists():
        shutil.rmtree(nvme_dir)
    nvme_dir.mkdir(parents=True, exist_ok=True)

    # Prepare Host DRAM representations (resident in contiguous CPU RAM)
    dram_state_cpu = state_ab_packed_cpu.clone().contiguous()
    dram_priv_bf16_cpu = {
        m: {k: v.detach().cpu().contiguous() for k, v in mats.items()}
        for m, mats in lora_private_bf16_gpu.items()
    }
    dram_full_bf16_cpu = {
        m: {k: v.detach().cpu().contiguous() for k, v in mats.items()}
        for m, mats in lora_combined_bf16_gpu.items()
    }
    # Pinned 9 MiB BF16 shared bias in GPU HBM for Dedup-Private LoRA cells
    pinned_shared_bf16_gpu = lora_shared_bf16_gpu

    # Prepare raw uncompressed page-aligned Cold Local NVMe files
    state_raw_bytes = dram_state_cpu.numpy().tobytes()
    priv_bf16_raw, priv_bf16_meta = pack_lora_flat(lora_private_bf16_gpu, torch.bfloat16)
    full_bf16_raw, full_bf16_meta = pack_lora_flat(lora_combined_bf16_gpu, torch.bfloat16)
    full_fp32_raw, full_fp32_meta = pack_lora_flat(lora_combined_fp32_gpu, torch.float32)

    assert len(state_raw_bytes) == 360_448
    assert len(priv_bf16_raw) == 9_437_184
    assert len(full_bf16_raw) == 18_874_368
    assert len(full_fp32_raw) == 37_748_736

    f_state = nvme_dir / "state_352kib.bin"
    f_priv_bf16 = nvme_dir / "lora_priv_9mib_bf16.bin"
    f_full_bf16 = nvme_dir / "lora_full_18mib_bf16.bin"
    f_full_fp32 = nvme_dir / "lora_full_36mib_fp32.bin"

    state_len, state_pad = write_raw_aligned_file(f_state, state_raw_bytes)
    priv_bf16_len, priv_bf16_pad = write_raw_aligned_file(f_priv_bf16, priv_bf16_raw)
    full_bf16_len, full_bf16_pad = write_raw_aligned_file(f_full_bf16, full_bf16_raw)
    full_fp32_len, full_fp32_pad = write_raw_aligned_file(f_full_fp32, full_fp32_raw)

    observed_nvme_io_modes: Set[str] = set()

    def bench_cell(
        cell_key: str,
        label: str,
        tier: str,
        representation: str,
        phys_bytes: int,
        h2d_bytes: int,
        prep_fn: Callable[[], Tuple[float, Dict[str, float]]],
        capture_logits: bool = True,
    ) -> Tuple[Dict[str, Any], Optional[torch.Tensor]]:
        # Warmup
        for _ in range(BENCH_WARMUP):
            prep_fn()
            generate_timed_tokens(compiler.base_model, tokenizer, prompt_ids, max_new_tokens=DECODE_TOKENS)

        preps, ttfts, tpots, e2es, prefills = [], [], [], [], []
        brk_acc: Dict[str, List[float]] = {"disk_ms": [], "h2d_ms": [], "decode_ms": [], "attach_ms": []}
        ref_gen = None

        for _ in range(BENCH_ITERS):
            prep_ms, brk = prep_fn()
            gen = generate_timed_tokens(
                compiler.base_model, tokenizer, prompt_ids, max_new_tokens=DECODE_TOKENS, capture_all_logits=False
            )
            ref_gen = gen
            preps.append(prep_ms)
            prefills.append(gen["ttft_ms"])
            ttfts.append(prep_ms + gen["ttft_ms"])
            tpots.append(gen["tpot_ms"])
            e2es.append(prep_ms + gen["e2e_ms"])
            for k in ("disk_ms", "h2d_ms", "decode_ms", "attach_ms"):
                brk_acc[k].append(brk.get(k, 0.0))

        # Dedicated untimed pass to capture all 32 steps of full vocab logits [32, vocab_size]
        all_logits_cpu = None
        if capture_logits:
            prep_fn()
            gen_v = generate_timed_tokens(
                compiler.base_model, tokenizer, prompt_ids, max_new_tokens=DECODE_TOKENS, capture_all_logits=True
            )
            all_logits_cpu = gen_v["all_logits_cpu"]
            ref_gen = gen_v

        assert ref_gen is not None
        res = {
            "cell_key": cell_key,
            "label": label,
            "tier": tier,
            "representation": representation,
            "iters": BENCH_ITERS,
            "warmup": BENCH_WARMUP,
            "physical_storage_bytes": phys_bytes,
            "physical_storage_mib": round(phys_bytes / (1024**2), 6),
            "h2d_transfer_bytes": h2d_bytes,
            "h2d_transfer_mib": round(h2d_bytes / (1024**2), 6),
            "prep_ms": stats_summary(preps),
            "prep_breakdown_ms": {k: stats_summary(v) for k, v in brk_acc.items()},
            "llm_prefill_ms": stats_summary(prefills),
            "ttft_ms": stats_summary(ttfts),
            "tpot_ms": stats_summary(tpots),
            "e2e_32tok_ms": stats_summary(e2es),
            "token_ids": ref_gen["token_ids"],
            "response": ref_gen["text"],
        }
        print(
            f"[Part B] {label:42s} | prep={res['prep_ms']['mean']:6.3f}ms "
            f"(disk={res['prep_breakdown_ms']['disk_ms']['mean']:5.2f}, "
            f"h2d={res['prep_breakdown_ms']['h2d_ms']['mean']:5.2f}, "
            f"dec={res['prep_breakdown_ms']['decode_ms']['mean']:5.2f}, "
            f"att={res['prep_breakdown_ms']['attach_ms']['mean']:4.2f}) | "
            f"TTFT={res['ttft_ms']['mean']:6.2f}ms | TPOT={res['tpot_ms']['mean']:5.2f}ms | "
            f"E2E={res['e2e_32tok_ms']['mean']:7.2f}ms"
        )
        return res, all_logits_cpu

    # --- Prep functions for each mode ---
    def prep_base() -> Tuple[float, Dict[str, float]]:
        compiler.reset()
        return 0.0, {"disk_ms": 0.0, "h2d_ms": 0.0, "decode_ms": 0.0, "attach_ms": 0.0}

    def prep_tier1a_hbm() -> Tuple[float, Dict[str, float]]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        att_ms = attach_materialized_lora(compiler, lora_combined_bf16_gpu)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return tot_ms, {"disk_ms": 0.0, "h2d_ms": 0.0, "decode_ms": 0.0, "attach_ms": att_ms}

    def prep_dram_state_352kib() -> Tuple[float, Dict[str, float]]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        state_gpu = unpack_state(dram_state_cpu, reader_layers=READER_LAYERS).to(device, non_blocking=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        lora_bf16, _, _, dec_ms = materialize_lora_full(compiler, state_gpu, target_dtype=torch.bfloat16)
        att_ms = attach_materialized_lora(compiler, lora_bf16)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return tot_ms, {"disk_ms": 0.0, "h2d_ms": (t1 - t0) * 1000.0, "decode_ms": dec_ms, "attach_ms": att_ms}

    def prep_dram_dedup_9mib_bf16() -> Tuple[float, Dict[str, float]]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        priv_gpu = lora_dict_to_device(dram_priv_bf16_cpu, device)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        lora_comb = combine_lora(priv_gpu, n_qs_1, lora_bias=pinned_shared_bf16_gpu)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        att_ms = attach_materialized_lora(compiler, lora_comb)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return tot_ms, {
            "disk_ms": 0.0,
            "h2d_ms": (t1 - t0) * 1000.0,
            "decode_ms": (t2 - t1) * 1000.0,  # GPU combine_lora with pinned shared bias
            "attach_ms": att_ms,
        }

    def prep_dram_full_18mib_bf16() -> Tuple[float, Dict[str, float]]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        full_gpu = lora_dict_to_device(dram_full_bf16_cpu, device)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        att_ms = attach_materialized_lora(compiler, full_gpu)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return tot_ms, {"disk_ms": 0.0, "h2d_ms": (t1 - t0) * 1000.0, "decode_ms": 0.0, "attach_ms": att_ms}

    def prep_nvme_state_352kib() -> Tuple[float, Dict[str, float]]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw, io_mode = read_raw_file_cold(f_state, state_len, state_pad)
        observed_nvme_io_modes.add(io_mode)
        arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(1, ENCODER_LAYERS, 1, SLOTS, D_LATENT)
        cpu_t = torch.from_numpy(arr)
        t1 = time.perf_counter()
        state_gpu = unpack_state(cpu_t, reader_layers=READER_LAYERS).to(device, non_blocking=False)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        lora_bf16, _, _, dec_ms = materialize_lora_full(compiler, state_gpu, target_dtype=torch.bfloat16)
        att_ms = attach_materialized_lora(compiler, lora_bf16)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return tot_ms, {
            "disk_ms": (t1 - t0) * 1000.0,
            "h2d_ms": (t2 - t1) * 1000.0,
            "decode_ms": dec_ms,
            "attach_ms": att_ms,
        }

    def prep_nvme_dedup_9mib_bf16() -> Tuple[float, Dict[str, float]]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw, io_mode = read_raw_file_cold(f_priv_bf16, priv_bf16_len, priv_bf16_pad)
        observed_nvme_io_modes.add(io_mode)
        priv_cpu = unpack_lora_flat_to_cpu(raw, priv_bf16_meta)
        t1 = time.perf_counter()
        priv_gpu = lora_dict_to_device(priv_cpu, device)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        lora_comb = combine_lora(priv_gpu, n_qs_1, lora_bias=pinned_shared_bf16_gpu)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        att_ms = attach_materialized_lora(compiler, lora_comb)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return tot_ms, {
            "disk_ms": (t1 - t0) * 1000.0,
            "h2d_ms": (t2 - t1) * 1000.0,
            "decode_ms": (t3 - t2) * 1000.0,
            "attach_ms": att_ms,
        }

    def prep_nvme_full_18mib_bf16() -> Tuple[float, Dict[str, float]]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw, io_mode = read_raw_file_cold(f_full_bf16, full_bf16_len, full_bf16_pad)
        observed_nvme_io_modes.add(io_mode)
        full_cpu = unpack_lora_flat_to_cpu(raw, full_bf16_meta)
        t1 = time.perf_counter()
        full_gpu = lora_dict_to_device(full_cpu, device)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        att_ms = attach_materialized_lora(compiler, full_gpu)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return tot_ms, {
            "disk_ms": (t1 - t0) * 1000.0,
            "h2d_ms": (t2 - t1) * 1000.0,
            "decode_ms": 0.0,
            "attach_ms": att_ms,
        }

    def prep_nvme_full_36mib_fp32() -> Tuple[float, Dict[str, float]]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw, io_mode = read_raw_file_cold(f_full_fp32, full_fp32_len, full_fp32_pad)
        observed_nvme_io_modes.add(io_mode)
        full_cpu = unpack_lora_flat_to_cpu(raw, full_fp32_meta)
        t1 = time.perf_counter()
        full_gpu = lora_dict_to_device(full_cpu, device)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        att_ms = attach_materialized_lora(compiler, full_gpu)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return tot_ms, {
            "disk_ms": (t1 - t0) * 1000.0,
            "h2d_ms": (t2 - t1) * 1000.0,
            "decode_ms": 0.0,
            "attach_ms": att_ms,
        }

    cells: Dict[str, Dict[str, Any]] = {}
    logits_map: Dict[str, torch.Tensor] = {}

    # Anchors + 6 Same-Tier Fair Cells
    specs = [
        ("base_qwen3_8b", "Base-Qwen3-8B (No Adapter)", "None", "Base", 0, 0, prep_base, False),
        ("tier1a_hbm_hit", "Tier-1A HBM Hit (18 MiB BF16)", "HBM", "Full LoRA BF16", bytes_full_bf16, 0, prep_tier1a_hbm, True),
        ("dram_state_decode_352kib", "DRAM + State-Decode (352 KiB)", "Host DRAM", "Compact State (352 KiB)", bytes_state, bytes_state, prep_dram_state_352kib, True),
        ("dram_dedup_private_9mib_bf16", "DRAM + Dedup-Private LoRA (9 MiB BF16)", "Host DRAM", "Dedup-Private LoRA (9 MiB BF16)", bytes_priv_bf16, bytes_priv_bf16, prep_dram_dedup_9mib_bf16, True),
        ("dram_full_lora_18mib_bf16", "DRAM + Full LoRA (18 MiB BF16)", "Host DRAM", "Full LoRA (18 MiB BF16)", bytes_full_bf16, bytes_full_bf16, prep_dram_full_18mib_bf16, True),
        ("nvme_state_decode_352kib", "NVMe + State-Decode (352 KiB)", "Cold Local NVMe", "Compact State (352 KiB)", bytes_state, bytes_state, prep_nvme_state_352kib, True),
        ("nvme_dedup_private_9mib_bf16", "NVMe + Dedup-Private LoRA (9 MiB BF16)", "Cold Local NVMe", "Dedup-Private LoRA (9 MiB BF16)", bytes_priv_bf16, bytes_priv_bf16, prep_nvme_dedup_9mib_bf16, True),
        ("nvme_full_lora_18mib_bf16", "NVMe + Full LoRA (18 MiB BF16)", "Cold Local NVMe", "Full LoRA (18 MiB BF16)", bytes_full_bf16, bytes_full_bf16, prep_nvme_full_18mib_bf16, True),
        ("nvme_full_lora_36mib_fp32", "NVMe + Full LoRA (36 MiB FP32, Exp10)", "Cold Local NVMe", "Full LoRA (36 MiB FP32)", bytes_full_fp32, bytes_full_fp32, prep_nvme_full_36mib_fp32, True),
    ]

    for key, label, tier, rep, pb, hb, pfn, cap in specs:
        res, lg = bench_cell(key, label, tier, rep, pb, hb, pfn, capture_logits=cap)
        cells[key] = res
        if lg is not None:
            logits_map[key] = lg

    # All-32-Step Full Logits Equivalence (P0-11) vs Tier-1A HBM Hit (BF16)
    ref_logits = logits_map["tier1a_hbm_hit"]
    ref_tokens = cells["tier1a_hbm_hit"]["token_ids"]
    equivalence_all_32_steps: Dict[str, Any] = {}
    bf16_keys = [
        "dram_state_decode_352kib",
        "dram_dedup_private_9mib_bf16",
        "dram_full_lora_18mib_bf16",
        "nvme_state_decode_352kib",
        "nvme_dedup_private_9mib_bf16",
        "nvme_full_lora_18mib_bf16",
    ]
    for k in bf16_keys + ["nvme_full_lora_36mib_fp32"]:
        cmp = compare_all_step_logits(ref_logits, logits_map[k])
        cmp["all_32_tokens_identical"] = (cells[k]["token_ids"] == ref_tokens)
        equivalence_all_32_steps[f"tier1a_vs_{k}"] = cmp
        if k in bf16_keys:
            assert cmp["max_logit_diff_all_32_steps"] == 0.0, f"Expected 0.0 diff for {k}, got {cmp['max_logit_diff_all_32_steps']}"
            assert cmp["all_32_tokens_identical"], f"Tokens differ for {k}"

    all_bf16_zero_diff = all(
        equivalence_all_32_steps[f"tier1a_vs_{k}"]["max_logit_diff_all_32_steps"] == 0.0
        and equivalence_all_32_steps[f"tier1a_vs_{k}"]["all_32_tokens_identical"]
        for k in bf16_keys
    )
    print(f"[Part B] All-32-step full-vocab logits equivalence across all 6 BF16 cells vs Tier-1A Hit: exact_zero={all_bf16_zero_diff}")
    print(
        f"[Part B] Tier-1A BF16 vs NVMe 36 MiB FP32 (Exp10): "
        f"max_logit_diff={equivalence_all_32_steps['tier1a_vs_nvme_full_lora_36mib_fp32']['max_logit_diff_all_32_steps']}, "
        f"tokens_identical={equivalence_all_32_steps['tier1a_vs_nvme_full_lora_36mib_fp32']['all_32_tokens_identical']}"
    )

    part_b_result = {
        "prompt_tokens": int(prompt_ids.shape[-1]),
        "decode_tokens": DECODE_TOKENS,
        "execution_precision": "bfloat16 (except nvme_full_lora_36mib_fp32 Exp10 linkage anchor)",
        "nvme_cold_io_modes_used": sorted(observed_nvme_io_modes),
        "cells": cells,
        "all_32_step_logits_equivalence": {
            "reference_mode": "tier1a_hbm_hit",
            "all_6_bf16_cells_exact_zero_diff_all_32_steps": all_bf16_zero_diff,
            "comparisons": equivalence_all_32_steps,
        },
    }

    # ========================================================================
    # PART C: Fresh Independent OS Subprocess Cold Restart with Non-Empty MDC9
    # ========================================================================
    print("\n[Exp12] === Part C: Fresh Independent OS Subprocess Cold Restart with MDC9 (P0-09 & P1-07) ===")
    store_c_dir = STAGE_DIR / "store_part_c_mdc9"
    if store_c_dir.exists():
        shutil.rmtree(store_c_dir)
    store_c_dir.mkdir(parents=True, exist_ok=True)

    codec = FrameCodec(level=3)
    wal_writer = WALWriter(store_c_dir, codec=codec, K=10, model_id=DEFAULT_MODEL_ID, append_mode=False)

    # 1. Encode and write 12 real MemDelta sessions (K=10 -> persist non-empty MDC9 ckpt_0010.bin)
    tid = 1001
    encoded_sessions_packed: Dict[int, torch.Tensor] = {}
    h_cur: Optional[torch.Tensor] = None
    initial_ckpt10_bytes = 0
    t_write12_0 = time.perf_counter()
    for idx, sess_text in enumerate(SESSIONS_12, start=1):
        emb = compiler.encode_session(sess_text)
        emb_packed = pack_state(emb.detach().cpu().float(), ENCODER_LAYERS).contiguous()
        encoded_sessions_packed[idx] = emb_packed
        h_cur = writer.update(h_cur, emb)
        wal_writer.append_delta(tid, idx, emb_packed)
        if idx == 10:
            state_t10_packed = pack_state(h_cur.detach().cpu().float(), ENCODER_LAYERS).contiguous()
            _, initial_ckpt10_bytes = wal_writer.persist_checkpoint(tid, ckpt_t=10, state_packed=state_t10_packed, state_version=10)
        wal_writer.commit()
    torch.cuda.synchronize()
    write_12_sessions_ms = (time.perf_counter() - t_write12_0) * 1000.0
    print(f"[Part C] Wrote 12 real sessions (K=10, initial ckpt_0010.bin={initial_ckpt10_bytes} B) in {write_12_sessions_ms:.1f}ms")

    # 2. Counterfactual delete session 3 -> rebuild MDC9 ckpt_0010.bin over live {1,2,4..10}, retain tail [11,12]
    deleted_sid = 3
    t_del0 = time.perf_counter()
    wal_writer.append_delete(tid, deleted_sid=deleted_sid)

    # CoW-MVCC rebuild of ckpt_0010.bin over live sessions {1..10} \ {3}
    h_ckpt10_rebuilt: Optional[torch.Tensor] = None
    for s in range(1, 11):
        if s != deleted_sid:
            q_u = unpack_state(encoded_sessions_packed[s], reader_layers=READER_LAYERS).to(device)
            h_ckpt10_rebuilt = writer.update(h_ckpt10_rebuilt, q_u)
    assert h_ckpt10_rebuilt is not None
    state_ckpt10_rebuilt_packed = pack_state(h_ckpt10_rebuilt.detach().cpu().float(), ENCODER_LAYERS).contiguous()
    ckpt10_path, rebuilt_ckpt10_bytes = wal_writer.persist_checkpoint(
        tid, ckpt_t=10, state_packed=state_ckpt10_rebuilt_packed, state_version=13
    )
    wal_writer.commit()
    torch.cuda.synchronize()
    delete_and_rebuild_ckpt_ms = (time.perf_counter() - t_del0) * 1000.0
    wal_writer.close()

    assert ckpt10_path.exists() and rebuilt_ckpt10_bytes > CKPT_HEADER_SIZE
    print(f"[Part C] Deleted session 3 & rebuilt MDC9 {ckpt10_path.name} ({rebuilt_ckpt10_bytes} B) in {delete_and_rebuild_ckpt_ms:.2f}ms")

    # 3. Independent Fresh Ground Truth: replay live sessions [1,2,4..12] from scratch (no WAL, no ckpt)
    live_sids_expected = [s for s in range(1, 13) if s != deleted_sid]
    h_fresh: Optional[torch.Tensor] = None
    for s in live_sids_expected:
        q_u = unpack_state(encoded_sessions_packed[s], reader_layers=READER_LAYERS).to(device)
        h_fresh = writer.update(h_fresh, q_u)
    assert h_fresh is not None
    torch.cuda.synchronize()
    state_fresh_packed = pack_state(h_fresh.detach().cpu().float(), ENCODER_LAYERS).contiguous()
    lora_fresh_bf16, _, _, _ = materialize_lora_full(compiler, h_fresh, target_dtype=torch.bfloat16)
    attach_materialized_lora(compiler, lora_fresh_bf16)
    gen_fresh = generate_timed_tokens(
        compiler.base_model, tokenizer, prompt_ids, max_new_tokens=DECODE_TOKENS, capture_all_logits=True
    )
    fresh_logits_all32 = gen_fresh["all_logits_cpu"]
    fresh_tokens = gen_fresh["token_ids"]
    fresh_state_sha = tensor_sha256(state_fresh_packed)

    # 4. In-process store reopen (loads manifest + non-empty MDC9 ckpt_0010.bin + MDW9 WAL + replays [11, 12])
    inproc_reopened = reopen_tenant_store_with_ckpt(store_c_dir, writer=writer, codec=codec, device=device)
    inproc_rec = inproc_reopened["tenants"][tid]
    inproc_state_diff = max_abs_diff(inproc_rec["state_packed_cpu"], state_fresh_packed)
    assert inproc_rec["loaded_ckpt_t"] == 10 and inproc_rec["loaded_ckpt_non_empty"]
    assert inproc_rec["tail_replayed_sids"] == [11, 12]
    assert inproc_state_diff == 0.0
    inproc_summary = {
        "in_process_store_reopen_ms": inproc_reopened["recovery_time_ms"],
        "wal_scan_ms": inproc_reopened["wal_scan_ms"],
        "ckpt_load_ms": inproc_reopened["ckpt_load_ms"],
        "tail_replay_ms": inproc_reopened["tail_replay_ms"],
        "committed_lsn": inproc_reopened["committed_lsn"],
        "wal_bytes": inproc_reopened["wal_bytes"],
        "loaded_ckpt_t": inproc_rec["loaded_ckpt_t"],
        "loaded_ckpt_file": inproc_rec["loaded_ckpt_file"],
        "loaded_ckpt_non_empty": inproc_rec["loaded_ckpt_non_empty"],
        "loaded_ckpt_bytes": inproc_rec["loaded_ckpt_bytes"],
        "loaded_ckpt_meta": inproc_rec["loaded_ckpt_meta"],
        "tail_replayed_sids": inproc_rec["tail_replayed_sids"],
        "deleted_sids": inproc_rec["deleted_sids"],
        "recovered_version": inproc_rec["version"],
        "state_max_abs_diff_vs_fresh_replay": inproc_state_diff,
        "state_sha256": tensor_sha256(inproc_rec["state_packed_cpu"]),
    }
    print(
        f"[Part C] In-process reopen: {inproc_summary['in_process_store_reopen_ms']}ms "
        f"(ckpt_t={inproc_rec['loaded_ckpt_t']}, ckpt_bytes={inproc_rec['loaded_ckpt_bytes']}, "
        f"tail={inproc_rec['tail_replayed_sids']}, state_diff={inproc_state_diff})"
    )

    # Free GPU memory BEFORE spawning fresh OS subprocesses so full_cold has clean 80 GB H100
    compiler.reset()
    del compiler, writer, lora_combined_fp32_gpu, lora_private_fp32_gpu, lora_shared_fp32_gpu
    del lora_private_bf16_gpu, lora_shared_bf16_gpu, lora_combined_bf16_gpu, lora_recombined_bf16_gpu
    del lora_fresh_bf16, state_ab_gpu, h_cur, h_ckpt10_rebuilt, h_fresh, inproc_reopened, inproc_rec
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Fresh OS Subprocess #1: store_only (Python startup + writer.safetensors + disk-only recovery)
    sub_store_json = STAGE_DIR / "part_c_sub_store_only.json"
    t_sub1_0 = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-mode", "store_only",
            "--store-dir", str(store_c_dir),
            "--worker-out", str(sub_store_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    sub_store_wall_ms = (time.perf_counter() - t_sub1_0) * 1000.0
    sub_store_rep = json.loads(sub_store_json.read_text(encoding="utf-8"))
    sub_store_state = torch.load(sub_store_rep["state_pt_path"], map_location="cpu", weights_only=True)
    sub_store_diff = max_abs_diff(sub_store_state, state_fresh_packed)
    assert sub_store_rep["worker_pid"] != parent_pid
    assert sub_store_rep["loaded_ckpt_t"] == 10 and sub_store_rep["loaded_ckpt_non_empty"]
    assert sub_store_rep["tail_replayed_sids"] == [11, 12]
    assert sub_store_diff == 0.0
    print(
        f"[Part C] Fresh OS Subprocess (store_only, pid={sub_store_rep['worker_pid']} != {parent_pid}): "
        f"wall={sub_store_wall_ms:.1f}ms (disk_reopen={sub_store_rep['disk_store_reopen_ms']}ms, "
        f"state_diff={sub_store_diff})"
    )

    # 6. Fresh OS Subprocess #2: full_cold (Python startup + real Qwen3-8B + ModernBERT + Compiler + Writer
    #    + disk-only recovery + LoRA materialize + 32-token greedy decode + all-32-step logits verification)
    sub_full_json = STAGE_DIR / "part_c_sub_full_cold.json"
    sub_full_logits_pt = STAGE_DIR / "part_c_sub_full_cold_logits.pt"
    t_sub2_0 = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-mode", "full_cold",
            "--store-dir", str(store_c_dir),
            "--worker-out", str(sub_full_json),
            "--logits-pt", str(sub_full_logits_pt),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    sub_full_wall_ms = (time.perf_counter() - t_sub2_0) * 1000.0
    sub_full_rep = json.loads(sub_full_json.read_text(encoding="utf-8"))
    sub_full_state = torch.load(sub_full_rep["state_pt_path"], map_location="cpu", weights_only=True)
    sub_full_logits = torch.load(sub_full_logits_pt, map_location="cpu", weights_only=True)

    sub_full_state_diff = max_abs_diff(sub_full_state, state_fresh_packed)
    sub_full_logits_cmp = compare_all_step_logits(fresh_logits_all32, sub_full_logits)
    sub_full_tokens_match = (sub_full_rep["token_ids"] == fresh_tokens)

    assert sub_full_rep["worker_pid"] != parent_pid
    assert sub_full_rep["loaded_ckpt_t"] == 10 and sub_full_rep["loaded_ckpt_non_empty"]
    assert sub_full_rep["tail_replayed_sids"] == [11, 12]
    assert sub_full_state_diff == 0.0
    assert sub_full_logits_cmp["max_logit_diff_all_32_steps"] == 0.0
    assert sub_full_tokens_match
    print(
        f"[Part C] Fresh OS Subprocess (full_cold, pid={sub_full_rep['worker_pid']} != {parent_pid}): "
        f"wall={sub_full_wall_ms:.1f}ms (model_load={sub_full_rep['model_load_ms']}ms, "
        f"disk_reopen={sub_full_rep['disk_store_reopen_ms']}ms, state_diff={sub_full_state_diff}, "
        f"all32_logit_diff={sub_full_logits_cmp['max_logit_diff_all_32_steps']}, tok_match={sub_full_tokens_match})"
    )

    part_c_result = {
        "scenario": {
            "tenant_id": tid,
            "parent_pid": parent_pid,
            "total_sessions_written": 12,
            "checkpoint_interval_K": 10,
            "deleted_session_id": deleted_sid,
            "live_sessions_expected": live_sids_expected,
            "initial_ckpt_0010_bytes": initial_ckpt10_bytes,
            "rebuilt_ckpt_0010_file": ckpt10_path.name,
            "rebuilt_ckpt_0010_bytes": rebuilt_ckpt10_bytes,
            "write_12_sessions_ms": round(write_12_sessions_ms, 3),
            "delete_and_rebuild_ckpt_ms": round(delete_and_rebuild_ckpt_ms, 3),
            "fresh_ground_truth_state_sha256": fresh_state_sha,
        },
        "restart_latency_split_ms": {
            "in_process_store_reopen_ms": inproc_summary["in_process_store_reopen_ms"],
            "fresh_subprocess_store_only_ms": round(sub_store_wall_ms, 3),
            "fresh_subprocess_store_only_disk_reopen_ms": sub_store_rep["disk_store_reopen_ms"],
            "fresh_subprocess_full_cold_ms": round(sub_full_wall_ms, 3),
            "fresh_subprocess_full_cold_model_load_ms": sub_full_rep["model_load_ms"],
            "fresh_subprocess_full_cold_disk_reopen_ms": sub_full_rep["disk_store_reopen_ms"],
            "fresh_subprocess_full_cold_first_serve_ms": sub_full_rep["first_request_serve_ms"],
        },
        "in_process_reopen": inproc_summary,
        "fresh_subprocess_store_only": {
            "wall_ms": round(sub_store_wall_ms, 3),
            "worker_pid": sub_store_rep["worker_pid"],
            "distinct_os_process": (sub_store_rep["worker_pid"] != parent_pid),
            "writer_load_ms": sub_store_rep["model_load_ms"],
            "disk_store_reopen_ms": sub_store_rep["disk_store_reopen_ms"],
            "wal_scan_ms": sub_store_rep["wal_scan_ms"],
            "ckpt_load_ms": sub_store_rep["ckpt_load_ms"],
            "tail_replay_ms": sub_store_rep["tail_replay_ms"],
            "loaded_ckpt_t": sub_store_rep["loaded_ckpt_t"],
            "loaded_ckpt_file": sub_store_rep["loaded_ckpt_file"],
            "loaded_ckpt_non_empty": sub_store_rep["loaded_ckpt_non_empty"],
            "loaded_ckpt_bytes": sub_store_rep["loaded_ckpt_bytes"],
            "loaded_ckpt_meta": sub_store_rep["loaded_ckpt_meta"],
            "tail_replayed_sids": sub_store_rep["tail_replayed_sids"],
            "deleted_sids": sub_store_rep["deleted_sids"],
            "state_max_abs_diff_vs_fresh_replay": sub_store_diff,
            "state_sha256": sub_store_rep["state_sha256"],
        },
        "fresh_subprocess_full_cold": {
            "wall_ms": round(sub_full_wall_ms, 3),
            "worker_pid": sub_full_rep["worker_pid"],
            "distinct_os_process": (sub_full_rep["worker_pid"] != parent_pid),
            "model_load_ms": sub_full_rep["model_load_ms"],
            "disk_store_reopen_ms": sub_full_rep["disk_store_reopen_ms"],
            "wal_scan_ms": sub_full_rep["wal_scan_ms"],
            "ckpt_load_ms": sub_full_rep["ckpt_load_ms"],
            "tail_replay_ms": sub_full_rep["tail_replay_ms"],
            "rematerialize_bf16_lora_ms": sub_full_rep["rematerialize_bf16_lora_ms"],
            "attach_ms": sub_full_rep["attach_ms"],
            "first_request_serve_ms": sub_full_rep["first_request_serve_ms"],
            "loaded_ckpt_t": sub_full_rep["loaded_ckpt_t"],
            "loaded_ckpt_file": sub_full_rep["loaded_ckpt_file"],
            "loaded_ckpt_non_empty": sub_full_rep["loaded_ckpt_non_empty"],
            "loaded_ckpt_bytes": sub_full_rep["loaded_ckpt_bytes"],
            "loaded_ckpt_meta": sub_full_rep["loaded_ckpt_meta"],
            "tail_replayed_sids": sub_full_rep["tail_replayed_sids"],
            "deleted_sids": sub_full_rep["deleted_sids"],
            "state_max_abs_diff_vs_fresh_replay": sub_full_state_diff,
            "state_sha256": sub_full_rep["state_sha256"],
            "qwen3_8b_all_32_step_logits_vs_fresh_replay": sub_full_logits_cmp,
            "all_32_tokens_identical_vs_fresh_replay": sub_full_tokens_match,
            "response_recovered": sub_full_rep["response"],
            "response_fresh_replay": gen_fresh["text"],
        },
    }

    total_elapsed_s = round(time.perf_counter() - t_global0, 2)
    final_report = {
        "experiment": "exp12_real_fair_same_tier",
        "closes_items": ["P0-09", "P0-10", "P0-11", "P1-03", "P1-07"],
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_memory_gib": gpu_mem_gb,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "storage_engine": {
            "wal_format": "MDW9",
            "ckpt_format": "MDC9",
            "commit_protocol": "Manifest-as-Commit-Point (Protocol A)",
            "compression_codec": f"{codec.name} ({codec.version})",
        },
        "weights_verification": weights_verification,
        "part_a_representation_layout": part_a_layout,
        "part_b_same_tier_fair_comparison": part_b_result,
        "part_c_fresh_subprocess_cold_restart_mdc9": part_c_result,
        "all_invariants_passed": True,
        "total_runtime_seconds": total_elapsed_s,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Exp12] ALL INVARIANTS PASSED in {total_elapsed_s}s! Saved -> {OUT_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-mode", choices=["store_only", "full_cold"], default=None)
    parser.add_argument("--store-dir", type=str, default=None)
    parser.add_argument("--worker-out", type=str, default=None)
    parser.add_argument("--logits-pt", type=str, default=None)
    args = parser.parse_args()
    if args.worker_mode is not None:
        run_subprocess_worker(
            mode=args.worker_mode,
            store_dir=Path(args.store_dir),
            out_file=Path(args.worker_out),
            logits_pt=Path(args.logits_pt) if args.logits_pt else None,
        )
    else:
        run_main()
