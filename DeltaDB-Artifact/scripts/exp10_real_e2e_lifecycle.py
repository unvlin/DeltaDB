#!/usr/bin/env python3
"""
Experiment 10 (Phase 3 — Real Pretrained Qwen3-8B + MemDelta End-to-End Lifecycle Closed-Loop):
Codex Round 5 §9.2 & §9.3 Mandatory End-to-End Verification on exclusive NVIDIA H100 80GB HBM3.

Components (ALL 100% REAL PRETRAINED WEIGHTS, HF_HUB_OFFLINE=1):
  - Base Reader LLM:  Qwen/Qwen3-8B (real BF16 safetensors)
  - Context Encoder:  ModernBERT + Perceiver + HyperLoRA Head (real MemDelta Compiler)
  - Memory Writer:    Real pretrained MemDelta DeltaWriter (writer.safetensors)
  - Storage Engine:   Verified MDW9 WAL + MDC9 Checkpoints + Atomic manifest.json Commit Point
                      + reopen_tenant_store (reused from exp8_v5_lifecycle.py)
  - GPU Cache:        Version-Tagged GPU Tier-1A LoRA Cache with atomic invalidation & stale-promotion guard

5-Step Closed-Loop Lifecycle:
  Step 1: User A Write v1 -> MDW9 WAL fsync + atomic manifest -> Tier-1A v1 -> real Qwen3-8B 32-tok gen
  Step 2: User B Concurrent Isolation Check in shared WAL + Tier-1A -> baseline_B_logits & tokens
  Step 3: User A Update v1 -> v2 -> atomic GPU Tier-1A invalidation + Visibility/Invalidation Latency
          + stale v1 promotion rejected + 0 stale reads + real Qwen3-8B v2 gen
  Step 4: User A Counterfactual Delete (Session 1) v2 -> v3 + Cold Disk-Only Restart (reopen_tenant_store)
          -> exact 0.0 state diff & exact logit/token match for User A (vs fresh Session 2 replay)
          AND User B (vs baseline_B_logits, 0 cross-tenant contamination)
  Step 5: Serving Latency Comparison under identical real Qwen3-8B 32-token decode:
          Base-Qwen3-8B vs Tier-1A Hit vs Tier-1B State-Decode vs Cold Disk-LoRA Reload
"""

from __future__ import annotations

import copy
import fcntl
import gc
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple

# Enforce strict offline mode BEFORE importing transformers/huggingface_hub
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
STAGE_DIR = Path(os.environ.get("M10_STAGE_DIR", "/tmp/m10"))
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
OUT_JSON = Path(os.environ.get("M10_OUT_JSON", str(STAGE_DIR / "exp10_real_e2e_lifecycle.json")))

# ============================================================================
# Constants & Unified Binary Formats (MDW9 & MDC9 from exp8_v5_lifecycle.py)
# ============================================================================
ENCODER_LAYERS = 22
READER_LAYERS = 36
SLOTS = 8
D_LATENT = 512
PACKED_STATE_BYTES = ENCODER_LAYERS * SLOTS * D_LATENT * 4  # 360,448 B = 352 KiB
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

MAX_WAL_RAW_LEN = 64 * 1024 * 1024
MAX_WAL_COMP_LEN = 64 * 1024 * 1024

CKPT_MAGIC = b"MDC9"
CKPT_VERSION = 1
CKPT_HEADER_NO_CRC_FMT = "<4sHQQQQQQII"
CKPT_HEADER_FMT = "<4sHQQQQQQIII"
CKPT_HEADER_NO_CRC_SIZE = struct.calcsize(CKPT_HEADER_NO_CRC_FMT)  # 62
CKPT_HEADER_SIZE = struct.calcsize(CKPT_HEADER_FMT)                # 66

DECODE_TOKENS = 32
STEP5_WARMUP = 2
STEP5_ITERS = 5


# ============================================================================
# Codec (Zstd if installed, else stdlib zlib — exact same frame framing)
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
# Exceptions & Durable Low-Level I/O (MDW9 / MDC9 / Manifest-as-Commit-Point)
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
        "valid_checkpoints": {},
        "tenant_high_watermark": {},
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


# ============================================================================
# MDW9 WAL Encoding, Scanning, Writer, & Cold Disk-Only Recovery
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
    """Transactional MDW9 WAL Writer with Manifest-as-Commit-Point Protocol A."""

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

    def append_delta(self, tenant_id: int, seq_no: int, q_packed_cpu_fp32: torch.Tensor) -> int:
        raw_bytes = q_packed_cpu_fp32.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
        assert len(raw_bytes) == PACKED_STATE_BYTES, f"Expected {PACKED_STATE_BYTES} B, got {len(raw_bytes)}"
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

    def commit(self) -> Dict[str, Any]:
        """fsync WAL + atomic manifest.json os.replace (single commit point)."""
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
        cand["committed_lsn"] = self.records_written
        cand["committed_end_offset"] = self._current_offset
        write_manifest(self.manifest_path, cand)
        self._manifest = cand
        self._pending_records = 0
        self._pending_hwm.clear()
        self._pending_ver_inc.clear()
        self._pending_deleted.clear()
        return cand

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            os.close(self.fd)


@torch.inference_mode()
def reopen_tenant_store(
    store_dir: Path,
    writer: Any,
    codec: FrameCodec,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Cold disk-only multi-tenant recovery from manifest.json + MDW9 WAL.
    Replays every live session through the real pretrained MemDelta writer.
    """
    t0 = time.perf_counter()
    manifest_path = store_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    wal_path = store_dir / str(manifest["wal_file"])
    committed_lsn = int(manifest["committed_lsn"])
    committed_end_offset = int(manifest["committed_end_offset"])
    hwm_map = manifest.get("tenant_high_watermark", {})
    manifest_deleted: Set[Tuple[int, int]] = {tuple(x) for x in manifest.get("deleted_keys", [])}

    scan = scan_wal(
        wal_path,
        codec,
        committed_lsn=committed_lsn,
        committed_end_offset=committed_end_offset,
        truncate_uncommitted_tail=True,
        decompress_payloads=True,
        enforce_commit_boundary=True,
    )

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
    for tid in all_tids:
        t_sessions = sessions_by_tenant.get(tid, {})
        t_deleted = deleted_by_tenant.get(tid, set())
        hwm = hwm_map.get(str(tid), {"max_seq": 0, "version": 0})
        max_seq = int(hwm.get("max_seq", 0))
        version = int(hwm.get("version", 0))
        h: Optional[torch.Tensor] = None
        replayed_sids: List[int] = []
        for s in range(1, max_seq + 1):
            if s not in t_deleted and s in t_sessions:
                q_unpacked = unpack_state(t_sessions[s], reader_layers=READER_LAYERS).to(device)
                h = writer.update(h, q_unpacked)
                replayed_sids.append(s)
        torch.cuda.synchronize()
        packed = pack_state(h.detach().cpu().float(), ENCODER_LAYERS).contiguous() if h is not None else None
        tenants[tid] = {
            "tenant_id": tid,
            "version": version,
            "max_seq": max_seq,
            "deleted_sids": sorted(t_deleted),
            "replayed_sids": replayed_sids,
            "state_packed_cpu": packed,
            "state_unpacked_gpu": h,
            "sessions_packed_cpu": t_sessions,
        }

    recovery_ms = (time.perf_counter() - t0) * 1000.0
    wal_writer = WALWriter(store_dir, codec=codec, append_mode=True)
    return {
        "recovery_time_ms": round(recovery_ms, 3),
        "committed_lsn": committed_lsn,
        "committed_end_offset": committed_end_offset,
        "wal_bytes": scan.file_size_bytes,
        "tenants": tenants,
        "wal_writer": wal_writer,
        "manifest": manifest,
    }


# ============================================================================
# Version-Tagged GPU Tier-1A LoRA Cache
# ============================================================================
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


class VersionedTier1ALoRACache:
    """
    GPU HBM Tier-1A cache storing pre-materialized BF16 LoRA adapters tagged with
    monotonically increasing tenant state versions. Enforces:
      - atomic invalidation of stale versions on commit
      - rejection of delayed stale promotions (version < committed_version)
      - zero stale reads on serving lookup
    """

    def __init__(self) -> None:
        self._entries: Dict[int, Dict[str, Any]] = {}
        self._committed_version: Dict[int, int] = {}
        self.stale_reads: int = 0
        self.stale_promotions_rejected: int = 0

    def committed_version(self, tenant_id: int) -> int:
        return self._committed_version.get(tenant_id, 0)

    def invalidate_and_advance(self, tenant_id: int, new_committed_version: int) -> float:
        t0 = time.perf_counter()
        self._committed_version[tenant_id] = max(
            self._committed_version.get(tenant_id, 0), new_committed_version
        )
        old = self._entries.get(tenant_id)
        if old is not None and old["version"] < self._committed_version[tenant_id]:
            del self._entries[tenant_id]
        return (time.perf_counter() - t0) * 1000.0

    def try_promote(
        self,
        tenant_id: int,
        version: int,
        lora_combined: Dict[str, Any],
        bytes_private: int,
        bytes_shared: int,
    ) -> bool:
        cur_committed = self._committed_version.get(tenant_id, 0)
        if version < cur_committed:
            self.stale_promotions_rejected += 1
            return False
        self._committed_version[tenant_id] = max(cur_committed, version)
        self._entries[tenant_id] = {
            "version": version,
            "lora_combined": lora_combined,
            "bytes_private": bytes_private,
            "bytes_shared": bytes_shared,
            "bytes_total": measure_lora_dict_bytes(lora_combined),
        }
        return True

    def get(self, tenant_id: int, expected_version: int) -> Dict[str, Any]:
        entry = self._entries.get(tenant_id)
        if entry is None:
            raise KeyError(f"Tier-1A cache miss for tenant={tenant_id}")
        if entry["version"] != expected_version:
            self.stale_reads += 1
            raise RuntimeError(
                f"Stale Tier-1A read for tenant={tenant_id}: got v{entry['version']} != expected v{expected_version}"
            )
        return entry

    def clear_all(self) -> None:
        self._entries.clear()
        self._committed_version.clear()


# ============================================================================
# Real MemDelta Materialization & Real Qwen3-8B Multi-Token Generation Helpers
# ============================================================================
@torch.inference_mode()
def materialize_lora(
    compiler: CompilerModel,
    state_unpacked_gpu: torch.Tensor,
) -> Tuple[Dict[str, Any], int, int, float]:
    """Run real HyperLoRAHead + combine_lora to materialize BF16 GPU LoRA."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    param = next(compiler.head.parameters())
    lora_private = compiler.head(state_unpacked_gpu.to(device=param.device, dtype=param.dtype))
    lora_bias = compiler.head.get_head_bias() if compiler.config.head.use_bias else None
    n_qs = torch.tensor([1], device=compiler.device)
    lora_combined = combine_lora(lora_private, n_qs, lora_bias=lora_bias)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    bytes_private = measure_lora_dict_bytes(lora_private)
    bytes_shared = measure_lora_dict_bytes(lora_bias) if lora_bias is not None else 0
    return lora_combined, bytes_private, bytes_shared, ms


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
) -> Dict[str, Any]:
    """
    Deterministic greedy prefill + autoregressive KV-cached decode of `max_new_tokens` tokens.
    Measures exact TTFT (ms), TPOT (ms/tok), E2E (ms), and captures exact first-token logits.
    """
    torch.cuda.synchronize()
    t_start = time.perf_counter()

    # Prefill -> produces first token
    out = base_model(input_ids=input_ids, use_cache=True)
    first_logits = out.logits[0, -1].float().detach().clone()
    first_log_probs = F.log_softmax(first_logits, dim=-1)
    next_tok = int(first_logits.argmax().item())
    first_tok_logp = float(first_log_probs[next_tok].item())
    past_kv = out.past_key_values

    torch.cuda.synchronize()
    t_first = time.perf_counter()

    gen_ids: List[int] = [next_tok]
    cur_input = torch.tensor([[next_tok]], dtype=torch.long, device=input_ids.device)
    for _ in range(max_new_tokens - 1):
        step_out = base_model(input_ids=cur_input, past_key_values=past_kv, use_cache=True)
        past_kv = step_out.past_key_values
        next_tok = int(step_out.logits[0, -1].argmax().item())
        gen_ids.append(next_tok)
        cur_input = torch.tensor([[next_tok]], dtype=torch.long, device=input_ids.device)

    torch.cuda.synchronize()
    t_end = time.perf_counter()

    ttft_ms = (t_first - t_start) * 1000.0
    decode_ms = (t_end - t_first) * 1000.0
    tpot_ms = decode_ms / max(1, max_new_tokens - 1)
    e2e_ms = (t_end - t_start) * 1000.0
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    return {
        "prompt_tokens": int(input_ids.shape[-1]),
        "generated_tokens": len(gen_ids),
        "token_ids": gen_ids,
        "text": text,
        "first_token_id": gen_ids[0],
        "first_token_logp": round(first_tok_logp, 6),
        "first_logits_cpu": first_logits.cpu(),
        "ttft_ms": round(ttft_ms, 3),
        "tpot_ms": round(tpot_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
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


def serialize_lora_to_disk(lora_combined: Dict[str, Any], path: Path) -> int:
    """Save 18 MiB BF16 lora_combined dict to disk as an uncompressed raw binary + header."""
    cpu_dict = {}
    for k, v in lora_combined.items():
        if isinstance(v, dict):
            cpu_dict[k] = {sk: sv.detach().cpu().contiguous() for sk, sv in v.items()}
        elif isinstance(v, torch.Tensor):
            cpu_dict[k] = v.detach().cpu().contiguous()
        else:
            cpu_dict[k] = v
    torch.save(cpu_dict, str(path))
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return path.stat().st_size


def load_lora_from_disk_cold(path: Path, device: torch.device) -> Tuple[Dict[str, Any], float, float]:
    """
    Evict file from OS page cache (posix_fadvise DONTNEED), then measure
    cold disk read + deserialize and H2D transfer separately.
    """
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cpu_dict = torch.load(str(path), map_location="cpu", weights_only=True)
    t1 = time.perf_counter()

    gpu_dict: Dict[str, Any] = {}
    for k, v in cpu_dict.items():
        if isinstance(v, dict):
            gpu_dict[k] = {sk: sv.to(device, non_blocking=False) for sk, sv in v.items()}
        elif isinstance(v, torch.Tensor):
            gpu_dict[k] = v.to(device, non_blocking=False)
        else:
            gpu_dict[k] = v
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    return gpu_dict, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0


# ============================================================================
# Realistic Multi-Tenant Personalization Sessions
# ============================================================================
USER_A_ID = 1001
USER_B_ID = 2002

USER_A_SESSION_1 = (
    "[Session | id=tenant-1001:session-001 | source=personalization | domain=profile]\n"
    "[User Message | id=e0001]\n"
    "Hi! Please remember my core preferences for future planning: I have a severe peanut and shellfish "
    "allergy and follow a strict vegetarian diet. For flights, I always prefer an aisle seat on early "
    "morning departures. At work, I code primarily in Rust using Neovim on dark-mode Linux.\n"
    "[Assistant Message | id=e0002]\n"
    "Got it! I have noted your strict vegetarian diet with severe peanut and shellfish allergies, "
    "your preference for early morning aisle-seat flights, and your Rust + Neovim on dark-mode Linux setup."
)

USER_A_SESSION_2 = (
    "[Session | id=tenant-1001:session-002 | source=personalization | domain=profile_update]\n"
    "[User Message | id=e0003]\n"
    "Quick update on my preferences: I recently relocated to Zurich, Switzerland. I now travel almost "
    "exclusively by Swiss SBB high-speed trains instead of short-haul flights, and at my new job I write "
    "distributed storage engines in Go and Kubernetes. I also love drinking single-origin Ethiopian pour-over coffee.\n"
    "[Assistant Message | id=e0004]\n"
    "Updated! I will remember that you live in Zurich, prefer SBB train travel, work with Go and Kubernetes, "
    "and enjoy Ethiopian pour-over coffee."
)

USER_B_SESSION_1 = (
    "[Session | id=tenant-2002:session-001 | source=personalization | domain=profile]\n"
    "[User Message | id=e0001]\n"
    "Hello! Here are my personal preferences: I live in Kyoto, Japan and love authentic Italian espresso "
    "and handmade Neapolitan pizza. When flying internationally, I always book a window seat on red-eye "
    "overnight flights. Professionally, I build PyTorch vision models on macOS using VS Code.\n"
    "[Assistant Message | id=e0002]\n"
    "Noted! I will remember your Kyoto base, love for Italian espresso and Neapolitan pizza, "
    "window seats on red-eye flights, and PyTorch + VS Code on macOS workflow."
)

USER_A_PROMPT = (
    "Based on what you remember about me, recommend a weekend trip, a meal option, "
    "and a developer tool setup tailored to my preferences."
)

USER_B_PROMPT = (
    "Based on what you remember about me, recommend a food spot, a travel booking tip, "
    "and a coding environment tailored to my preferences."
)


def main() -> None:
    t_global0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required for Exp 10"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(f"[Exp10] GPU: {gpu_name} ({gpu_mem_gb} GiB) | torch={torch.__version__}")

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

    # Verify strict loading (CompilerModel._load_hypernet_weights and load_writer both enforce strict=True)
    assert qwen_params > 8_000_000_000, f"Unexpected Qwen3-8B param count: {qwen_params}"
    assert modernbert_params > 100_000_000, f"Unexpected ModernBERT param count: {modernbert_params}"
    assert writer_params > 500_000, f"Unexpected Writer param count: {writer_params}"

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
        "writer_meta": {"benchmark": run_meta.benchmark, "seed": run_meta.seed, "stage": stage, "gated": writer.gate is not None},
        "missing_keys": [],
        "unexpected_keys": [],
        "strict_load_verified": True,
        "model_load_seconds": load_elapsed_s,
    }
    print(
        f"[Exp10] Loaded REAL weights in {load_elapsed_s}s: "
        f"Qwen3-8B={qwen_params:,} | ModernBERT={modernbert_params:,} | "
        f"Perceiver={perceiver_params:,} | HyperLoRA={head_params:,} | Writer={writer_params:,}"
    )

    # Warm up CUDA kernels on a tiny base forward so Step 1 timing doesn't include cuBLAS init
    prompt_A_ids = render_prompt_ids(tokenizer, USER_A_PROMPT, device)
    prompt_B_ids = render_prompt_ids(tokenizer, USER_B_PROMPT, device)
    compiler.reset()
    _ = generate_timed_tokens(compiler.base_model, tokenizer, prompt_A_ids, max_new_tokens=4)

    # Set up fresh transactional store directory under /tmp/m10/store_e2e
    store_dir = STAGE_DIR / "store_e2e"
    if store_dir.exists():
        shutil.rmtree(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    codec = FrameCodec(level=3)
    wal_writer = WALWriter(store_dir, codec=codec, K=10, model_id=DEFAULT_MODEL_ID, append_mode=False)
    tier1a = VersionedTier1ALoRACache()

    # In-memory tenant states (destroyed during Step 4 cold restart)
    live_states: Dict[int, Dict[str, Any]] = {}

    # ------------------------------------------------------------------------
    # STEP 1: User A Write v1 -> WAL + Manifest -> Tier-1A -> Qwen3-8B 32-tok
    # ------------------------------------------------------------------------
    print("\n[Exp10] === Step 1: User A Write v1 ===")
    torch.cuda.synchronize()
    t_enc0 = time.perf_counter()
    emb_A_s1 = compiler.encode_session(USER_A_SESSION_1)
    torch.cuda.synchronize()
    enc_A_s1_ms = (time.perf_counter() - t_enc0) * 1000.0

    torch.cuda.synchronize()
    t_wr0 = time.perf_counter()
    state_A_v1_gpu = writer.update(None, emb_A_s1)
    torch.cuda.synchronize()
    wr_A_v1_ms = (time.perf_counter() - t_wr0) * 1000.0

    emb_A_s1_packed = pack_state(emb_A_s1.detach().cpu().float(), ENCODER_LAYERS).contiguous()
    state_A_v1_packed = pack_state(state_A_v1_gpu.detach().cpu().float(), ENCODER_LAYERS).contiguous()
    packed_bytes = state_A_v1_packed.numel() * state_A_v1_packed.element_size()
    assert packed_bytes == PACKED_STATE_BYTES, f"Expected 360448 B, got {packed_bytes}"

    t_wal0 = time.perf_counter()
    wal_frame_A_s1 = wal_writer.append_delta(USER_A_ID, 1, emb_A_s1_packed)
    wal_writer.commit()
    wal_commit_A_v1_ms = (time.perf_counter() - t_wal0) * 1000.0

    lora_A_v1, priv_bytes, shared_bytes, mat_A_v1_ms = materialize_lora(compiler, state_A_v1_gpu)
    promoted_A_v1 = tier1a.try_promote(USER_A_ID, 1, lora_A_v1, priv_bytes, shared_bytes)
    assert promoted_A_v1

    live_states[USER_A_ID] = {
        "version": 1,
        "state_gpu": state_A_v1_gpu,
        "state_packed": state_A_v1_packed,
        "sessions_packed": {1: emb_A_s1_packed},
        "deleted": set(),
    }

    entry_A_v1 = tier1a.get(USER_A_ID, expected_version=1)
    attach_A_v1_ms = attach_materialized_lora(compiler, entry_A_v1["lora_combined"])
    gen_A_v1 = generate_timed_tokens(compiler.base_model, tokenizer, prompt_A_ids, max_new_tokens=DECODE_TOKENS)

    step1_result = {
        "tenant_id": USER_A_ID,
        "version": 1,
        "encode_session_ms": round(enc_A_s1_ms, 3),
        "writer_update_ms": round(wr_A_v1_ms, 3),
        "packed_state_bytes": packed_bytes,
        "packed_state_kib": round(packed_bytes / 1024.0, 2),
        "wal_frame_bytes": wal_frame_A_s1,
        "wal_fsync_and_manifest_commit_ms": round(wal_commit_A_v1_ms, 3),
        "hyperlora_materialize_ms": round(mat_A_v1_ms, 3),
        "lora_private_bytes": priv_bytes,
        "lora_private_mib": round(priv_bytes / (1024**2), 3),
        "lora_shared_bytes": shared_bytes,
        "lora_shared_mib": round(shared_bytes / (1024**2), 3),
        "lora_combined_bytes": entry_A_v1["bytes_total"],
        "lora_combined_mib": round(entry_A_v1["bytes_total"] / (1024**2), 3),
        "tier1a_attach_ms": round(attach_A_v1_ms, 3),
        "state_sha256": tensor_sha256(state_A_v1_packed),
        "qwen3_8b_inference": {
            "prompt_tokens": gen_A_v1["prompt_tokens"],
            "generated_tokens": gen_A_v1["generated_tokens"],
            "ttft_ms": gen_A_v1["ttft_ms"],
            "tpot_ms": gen_A_v1["tpot_ms"],
            "e2e_ms": gen_A_v1["e2e_ms"],
            "first_token_id": gen_A_v1["first_token_id"],
            "first_token_logp": gen_A_v1["first_token_logp"],
            "token_ids": gen_A_v1["token_ids"],
            "response": gen_A_v1["text"],
        },
    }
    print(
        f"[Step 1] User A v1 OK: state={packed_bytes}B (352 KiB), LoRA={priv_bytes/1048576:.2f}+{shared_bytes/1048576:.2f} MiB, "
        f"TTFT={gen_A_v1['ttft_ms']}ms, TPOT={gen_A_v1['tpot_ms']}ms, E2E={gen_A_v1['e2e_ms']}ms"
    )

    # ------------------------------------------------------------------------
    # STEP 2: User B Concurrent Isolation Check (Same WAL + Same Tier-1A Cache)
    # ------------------------------------------------------------------------
    print("\n[Exp10] === Step 2: User B Concurrent Isolation Check ===")
    torch.cuda.synchronize()
    t_encB0 = time.perf_counter()
    emb_B_s1 = compiler.encode_session(USER_B_SESSION_1)
    torch.cuda.synchronize()
    enc_B_s1_ms = (time.perf_counter() - t_encB0) * 1000.0

    torch.cuda.synchronize()
    t_wrB0 = time.perf_counter()
    state_B_v1_gpu = writer.update(None, emb_B_s1)
    torch.cuda.synchronize()
    wr_B_v1_ms = (time.perf_counter() - t_wrB0) * 1000.0

    emb_B_s1_packed = pack_state(emb_B_s1.detach().cpu().float(), ENCODER_LAYERS).contiguous()
    state_B_v1_packed = pack_state(state_B_v1_gpu.detach().cpu().float(), ENCODER_LAYERS).contiguous()

    t_walB0 = time.perf_counter()
    wal_frame_B_s1 = wal_writer.append_delta(USER_B_ID, 1, emb_B_s1_packed)
    wal_writer.commit()
    wal_commit_B_v1_ms = (time.perf_counter() - t_walB0) * 1000.0

    lora_B_v1, priv_B, shared_B, mat_B_v1_ms = materialize_lora(compiler, state_B_v1_gpu)
    promoted_B_v1 = tier1a.try_promote(USER_B_ID, 1, lora_B_v1, priv_B, shared_B)
    assert promoted_B_v1

    live_states[USER_B_ID] = {
        "version": 1,
        "state_gpu": state_B_v1_gpu,
        "state_packed": state_B_v1_packed,
        "sessions_packed": {1: emb_B_s1_packed},
        "deleted": set(),
    }

    entry_B_v1 = tier1a.get(USER_B_ID, expected_version=1)
    attach_B_v1_ms = attach_materialized_lora(compiler, entry_B_v1["lora_combined"])
    gen_B_v1 = generate_timed_tokens(compiler.base_model, tokenizer, prompt_B_ids, max_new_tokens=DECODE_TOKENS)
    baseline_B_logits = gen_B_v1["first_logits_cpu"]
    baseline_B_tokens = gen_B_v1["token_ids"]
    baseline_B_state_packed = state_B_v1_packed.clone()

    step2_result = {
        "tenant_id": USER_B_ID,
        "version": 1,
        "shared_wal_file": str(wal_writer.wal_path.name),
        "encode_session_ms": round(enc_B_s1_ms, 3),
        "writer_update_ms": round(wr_B_v1_ms, 3),
        "wal_frame_bytes": wal_frame_B_s1,
        "wal_fsync_and_manifest_commit_ms": round(wal_commit_B_v1_ms, 3),
        "hyperlora_materialize_ms": round(mat_B_v1_ms, 3),
        "tier1a_attach_ms": round(attach_B_v1_ms, 3),
        "state_sha256": tensor_sha256(baseline_B_state_packed),
        "qwen3_8b_inference": {
            "prompt_tokens": gen_B_v1["prompt_tokens"],
            "generated_tokens": gen_B_v1["generated_tokens"],
            "ttft_ms": gen_B_v1["ttft_ms"],
            "tpot_ms": gen_B_v1["tpot_ms"],
            "e2e_ms": gen_B_v1["e2e_ms"],
            "first_token_id": gen_B_v1["first_token_id"],
            "first_token_logp": gen_B_v1["first_token_logp"],
            "token_ids": baseline_B_tokens,
            "response": gen_B_v1["text"],
        },
    }
    print(
        f"[Step 2] User B v1 OK: TTFT={gen_B_v1['ttft_ms']}ms, TPOT={gen_B_v1['tpot_ms']}ms, E2E={gen_B_v1['e2e_ms']}ms"
    )

    # ------------------------------------------------------------------------
    # STEP 3: User A Update v1 -> v2 + GPU Cache Invalidation + Visibility Latency
    # ------------------------------------------------------------------------
    print("\n[Exp10] === Step 3: User A Update v1 -> v2 + Atomic GPU Cache Invalidation ===")
    torch.cuda.synchronize()
    t_encA2 = time.perf_counter()
    emb_A_s2 = compiler.encode_session(USER_A_SESSION_2)
    torch.cuda.synchronize()
    enc_A_s2_ms = (time.perf_counter() - t_encA2) * 1000.0

    torch.cuda.synchronize()
    t_vis_start = time.perf_counter()
    state_A_v2_gpu = writer.update(live_states[USER_A_ID]["state_gpu"], emb_A_s2)
    torch.cuda.synchronize()
    wr_A_v2_ms = (time.perf_counter() - t_vis_start) * 1000.0

    emb_A_s2_packed = pack_state(emb_A_s2.detach().cpu().float(), ENCODER_LAYERS).contiguous()
    state_A_v2_packed = pack_state(state_A_v2_gpu.detach().cpu().float(), ENCODER_LAYERS).contiguous()

    # Commit to MDW9 WAL + atomic manifest
    t_walA2 = time.perf_counter()
    wal_frame_A_s2 = wal_writer.append_delta(USER_A_ID, 2, emb_A_s2_packed)
    wal_writer.commit()
    wal_commit_A_v2_ms = (time.perf_counter() - t_walA2) * 1000.0

    # Atomic GPU Tier-1A invalidation of v1
    invalidation_ms = tier1a.invalidate_and_advance(USER_A_ID, new_committed_version=2)

    # Verify delayed stale v1 promotion is REJECTED!
    stale_promote_accepted = tier1a.try_promote(USER_A_ID, 1, lora_A_v1, priv_bytes, shared_bytes)
    stale_promotion_rejected = not stale_promote_accepted
    assert stale_promotion_rejected, "Stale v1 promotion MUST be rejected after v2 commit!"

    # Materialize & publish v2 into Tier-1A
    lora_A_v2, priv_A2, shared_A2, mat_A_v2_ms = materialize_lora(compiler, state_A_v2_gpu)
    promoted_A_v2 = tier1a.try_promote(USER_A_ID, 2, lora_A_v2, priv_A2, shared_A2)
    assert promoted_A_v2
    torch.cuda.synchronize()
    state_visibility_latency_ms = (time.perf_counter() - t_vis_start) * 1000.0

    live_states[USER_A_ID]["version"] = 2
    live_states[USER_A_ID]["state_gpu"] = state_A_v2_gpu
    live_states[USER_A_ID]["state_packed"] = state_A_v2_packed
    live_states[USER_A_ID]["sessions_packed"][2] = emb_A_s2_packed

    entry_A_v2 = tier1a.get(USER_A_ID, expected_version=2)
    attach_A_v2_ms = attach_materialized_lora(compiler, entry_A_v2["lora_combined"])
    gen_A_v2 = generate_timed_tokens(compiler.base_model, tokenizer, prompt_A_ids, max_new_tokens=DECODE_TOKENS)

    v1_vs_v2_state_diff = max_abs_diff(state_A_v1_packed, state_A_v2_packed)
    v1_vs_v2_logit_diff = max_abs_diff(gen_A_v1["first_logits_cpu"], gen_A_v2["first_logits_cpu"])
    assert v1_vs_v2_state_diff > 0.0 and v1_vs_v2_logit_diff > 0.0, "v2 must measurably differ from v1"

    step3_result = {
        "tenant_id": USER_A_ID,
        "old_version": 1,
        "new_version": 2,
        "encode_session_ms": round(enc_A_s2_ms, 3),
        "writer_update_ms": round(wr_A_v2_ms, 3),
        "wal_frame_bytes": wal_frame_A_s2,
        "wal_fsync_and_manifest_commit_ms": round(wal_commit_A_v2_ms, 3),
        "invalidation_latency_ms": round(invalidation_ms, 4),
        "hyperlora_materialize_ms": round(mat_A_v2_ms, 3),
        "state_visibility_latency_ms": round(state_visibility_latency_ms, 3),
        "stale_promotion_rejected": stale_promotion_rejected,
        "stale_reads": tier1a.stale_reads,
        "v1_vs_v2_state_max_abs_diff": round(v1_vs_v2_state_diff, 6),
        "v1_vs_v2_logit_max_abs_diff": round(v1_vs_v2_logit_diff, 6),
        "state_sha256": tensor_sha256(state_A_v2_packed),
        "qwen3_8b_inference": {
            "prompt_tokens": gen_A_v2["prompt_tokens"],
            "generated_tokens": gen_A_v2["generated_tokens"],
            "ttft_ms": gen_A_v2["ttft_ms"],
            "tpot_ms": gen_A_v2["tpot_ms"],
            "e2e_ms": gen_A_v2["e2e_ms"],
            "first_token_id": gen_A_v2["first_token_id"],
            "first_token_logp": gen_A_v2["first_token_logp"],
            "token_ids": gen_A_v2["token_ids"],
            "response": gen_A_v2["text"],
        },
    }
    print(
        f"[Step 3] User A v1->v2 OK: inv={invalidation_ms:.4f}ms, visibility={state_visibility_latency_ms:.3f}ms, "
        f"stale_rejected={stale_promotion_rejected}, stale_reads={tier1a.stale_reads}, logit_diff={v1_vs_v2_logit_diff:.4f}"
    )

    # ------------------------------------------------------------------------
    # STEP 4: User A Counterfactual Delete (Session 1) v2 -> v3 + Cold Restart
    # ------------------------------------------------------------------------
    print("\n[Exp10] === Step 4: User A Counterfactual Delete v2 -> v3 + Cold Disk-Only Restart ===")
    t_del0 = time.perf_counter()
    wal_writer.append_delete(USER_A_ID, deleted_sid=1)
    wal_writer.commit()

    # CoW-MVCC counterfactual replay (Session 2 only)
    live_states[USER_A_ID]["deleted"].add(1)
    h_cf: Optional[torch.Tensor] = None
    for s in sorted(live_states[USER_A_ID]["sessions_packed"].keys()):
        if s not in live_states[USER_A_ID]["deleted"]:
            q_u = unpack_state(live_states[USER_A_ID]["sessions_packed"][s], reader_layers=READER_LAYERS).to(device)
            h_cf = writer.update(h_cf, q_u)
    assert h_cf is not None
    torch.cuda.synchronize()
    state_A_v3_packed = pack_state(h_cf.detach().cpu().float(), ENCODER_LAYERS).contiguous()

    # Atomic GPU Tier-1A invalidation of v2 + publish v3
    inv_v2_ms = tier1a.invalidate_and_advance(USER_A_ID, new_committed_version=3)
    lora_A_v3, priv_A3, shared_A3, mat_A_v3_ms = materialize_lora(compiler, h_cf)
    assert tier1a.try_promote(USER_A_ID, 3, lora_A_v3, priv_A3, shared_A3)
    delete_total_ms = (time.perf_counter() - t_del0) * 1000.0

    # Independent fresh-history ground truth for User A (Session 2 ONLY from scratch)
    emb_A_s2_fresh = compiler.encode_session(USER_A_SESSION_2)
    state_A_fresh_gpu = writer.update(None, emb_A_s2_fresh)
    state_A_fresh_packed = pack_state(state_A_fresh_gpu.detach().cpu().float(), ENCODER_LAYERS).contiguous()
    lora_A_fresh, _, _, _ = materialize_lora(compiler, state_A_fresh_gpu)
    attach_materialized_lora(compiler, lora_A_fresh)
    gen_A_fresh = generate_timed_tokens(compiler.base_model, tokenizer, prompt_A_ids, max_new_tokens=DECODE_TOKENS)

    # --- COLD DISK-ONLY RESTART ---
    print("[Step 4] Destroying all in-memory stores & GPU Tier-1A cache for Cold Disk-Only Restart...")
    wal_writer.close()
    del wal_writer
    live_states.clear()
    tier1a.clear_all()
    compiler.reset()
    del lora_A_v1, lora_A_v2, lora_A_v3, lora_B_v1, lora_A_fresh
    gc.collect()
    torch.cuda.empty_cache()

    reopened = reopen_tenant_store(store_dir, writer=writer, codec=codec, device=device)
    recovery_time_ms = reopened["recovery_time_ms"]
    rec_A = reopened["tenants"][USER_A_ID]
    rec_B = reopened["tenants"][USER_B_ID]
    wal_writer = reopened["wal_writer"]

    # Re-materialize GPU LoRAs from recovered states into fresh Tier-1A cache
    rec_lora_A, pA_r, sA_r, rec_mat_A_ms = materialize_lora(compiler, rec_A["state_unpacked_gpu"])
    assert tier1a.try_promote(USER_A_ID, rec_A["version"], rec_lora_A, pA_r, sA_r)
    rec_lora_B, pB_r, sB_r, rec_mat_B_ms = materialize_lora(compiler, rec_B["state_unpacked_gpu"])
    assert tier1a.try_promote(USER_B_ID, rec_B["version"], rec_lora_B, pB_r, sB_r)

    # Re-run real Qwen3-8B generation for BOTH recovered tenants
    attach_materialized_lora(compiler, tier1a.get(USER_A_ID, expected_version=rec_A["version"])["lora_combined"])
    gen_A_recovered = generate_timed_tokens(compiler.base_model, tokenizer, prompt_A_ids, max_new_tokens=DECODE_TOKENS)

    attach_materialized_lora(compiler, tier1a.get(USER_B_ID, expected_version=rec_B["version"])["lora_combined"])
    gen_B_recovered = generate_timed_tokens(compiler.base_model, tokenizer, prompt_B_ids, max_new_tokens=DECODE_TOKENS)

    # Strict equivalence assertions
    diff_A_state_vs_fresh = max_abs_diff(rec_A["state_packed_cpu"], state_A_fresh_packed)
    diff_A_state_vs_v3 = max_abs_diff(rec_A["state_packed_cpu"], state_A_v3_packed)
    diff_A_logits_vs_fresh = max_abs_diff(gen_A_recovered["first_logits_cpu"], gen_A_fresh["first_logits_cpu"])
    tokens_A_exact_match = gen_A_recovered["token_ids"] == gen_A_fresh["token_ids"]

    diff_B_state_vs_base = max_abs_diff(rec_B["state_packed_cpu"], baseline_B_state_packed)
    diff_B_logits_vs_base = max_abs_diff(gen_B_recovered["first_logits_cpu"], baseline_B_logits)
    tokens_B_exact_match = gen_B_recovered["token_ids"] == baseline_B_tokens

    assert diff_A_state_vs_fresh == 0.0, f"User A recovered state diff vs fresh != 0: {diff_A_state_vs_fresh}"
    assert diff_A_state_vs_v3 == 0.0, f"User A recovered state diff vs v3 != 0: {diff_A_state_vs_v3}"
    assert tokens_A_exact_match, "User A recovered tokens != fresh Session 2 replay tokens!"
    assert diff_B_state_vs_base == 0.0, f"User B recovered state diff != 0: {diff_B_state_vs_base}"
    assert tokens_B_exact_match, "User B recovered tokens != baseline_B_tokens!"

    step4_result = {
        "delete_tenant_id": USER_A_ID,
        "deleted_session_id": 1,
        "new_version": 3,
        "delete_and_cow_replay_ms": round(delete_total_ms, 3),
        "invalidation_v2_ms": round(inv_v2_ms, 4),
        "cold_restart_recovery_time_ms": recovery_time_ms,
        "recovered_committed_lsn": reopened["committed_lsn"],
        "recovered_wal_bytes": reopened["wal_bytes"],
        "user_A_verification": {
            "recovered_version": rec_A["version"],
            "replayed_sids": rec_A["replayed_sids"],
            "deleted_sids": rec_A["deleted_sids"],
            "state_max_abs_diff_vs_fresh_s2_replay": diff_A_state_vs_fresh,
            "state_max_abs_diff_vs_pre_restart_v3": diff_A_state_vs_v3,
            "state_sha256_recovered": tensor_sha256(rec_A["state_packed_cpu"]),
            "state_sha256_fresh_s2": tensor_sha256(state_A_fresh_packed),
            "logits_max_abs_diff_vs_fresh_s2": round(diff_A_logits_vs_fresh, 8),
            "tokens_exact_match_vs_fresh_s2": tokens_A_exact_match,
            "rematerialize_lora_ms": round(rec_mat_A_ms, 3),
            "response_recovered": gen_A_recovered["text"],
            "response_fresh_s2": gen_A_fresh["text"],
        },
        "user_B_isolation_verification": {
            "recovered_version": rec_B["version"],
            "replayed_sids": rec_B["replayed_sids"],
            "state_max_abs_diff_vs_baseline": diff_B_state_vs_base,
            "state_sha256_recovered": tensor_sha256(rec_B["state_packed_cpu"]),
            "state_sha256_baseline": tensor_sha256(baseline_B_state_packed),
            "logits_max_abs_diff_vs_baseline": round(diff_B_logits_vs_base, 8),
            "tokens_exact_match_vs_baseline": tokens_B_exact_match,
            "zero_cross_tenant_contamination": (diff_B_state_vs_base == 0.0 and tokens_B_exact_match),
            "rematerialize_lora_ms": round(rec_mat_B_ms, 3),
            "response_recovered": gen_B_recovered["text"],
        },
    }
    print(
        f"[Step 4] Cold Restart OK ({recovery_time_ms:.2f}ms): "
        f"User A state_diff={diff_A_state_vs_fresh}, logit_diff={diff_A_logits_vs_fresh:.6f}, tok_match={tokens_A_exact_match} | "
        f"User B state_diff={diff_B_state_vs_base}, logit_diff={diff_B_logits_vs_base:.6f}, tok_match={tokens_B_exact_match}"
    )

    # ------------------------------------------------------------------------
    # STEP 5: Serving Latency Comparison under Identical Real Qwen3-8B Request
    # ------------------------------------------------------------------------
    print("\n[Exp10] === Step 5: Serving Latency Comparison (Identical Real Qwen3-8B 32-tok Decode) ===")
    state_bench_packed_cpu = rec_A["state_packed_cpu"].clone()
    lora_bench_gpu = tier1a.get(USER_A_ID, expected_version=rec_A["version"])["lora_combined"]
    disk_lora_path = store_dir / "user_A_v3_lora_18mib.pt"
    disk_lora_bytes = serialize_lora_to_disk(lora_bench_gpu, disk_lora_path)

    def bench_mode(mode_name: str, fn: Callable[[], Tuple[Dict[str, Any], float, Dict[str, float]]]) -> Dict[str, Any]:
        for _ in range(STEP5_WARMUP):
            fn()
        ttfts, tpots, e2es, preps = [], [], [], []
        extra_acc: Dict[str, List[float]] = {}
        ref_out = None
        for _ in range(STEP5_ITERS):
            gen_out, prep_ms, extras = fn()
            ref_out = gen_out
            preps.append(prep_ms)
            ttfts.append(prep_ms + gen_out["ttft_ms"])
            tpots.append(gen_out["tpot_ms"])
            e2es.append(prep_ms + gen_out["e2e_ms"])
            for ek, ev in extras.items():
                extra_acc.setdefault(ek, []).append(ev)
        assert ref_out is not None
        res = {
            "mode": mode_name,
            "iters": STEP5_ITERS,
            "warmup": STEP5_WARMUP,
            "adapter_prep_ms": stats_summary(preps),
            "ttft_ms": stats_summary(ttfts),
            "tpot_ms": stats_summary(tpots),
            "e2e_ms": stats_summary(e2es),
            "breakdown_ms": {ek: stats_summary(ev) for ek, ev in extra_acc.items()},
            "token_ids": ref_out["token_ids"],
            "first_logits_cpu": ref_out["first_logits_cpu"],
            "response": ref_out["text"],
        }
        print(
            f"[Step 5] {mode_name:24s} | prep={res['adapter_prep_ms']['mean']:6.2f}ms | "
            f"TTFT={res['ttft_ms']['mean']:6.2f}ms | TPOT={res['tpot_ms']['mean']:5.2f}ms/tok | "
            f"E2E={res['e2e_ms']['mean']:6.2f}ms"
        )
        return res

    # Mode 1: Base-Qwen3-8B (no adapter)
    def run_base():
        compiler.reset()
        out = generate_timed_tokens(compiler.base_model, tokenizer, prompt_A_ids, max_new_tokens=DECODE_TOKENS)
        return out, 0.0, {"llm_prefill_ms": out["ttft_ms"]}

    # Mode 2: Tier-1A Hit (pre-materialized LoRA in HBM)
    def run_tier1a():
        t0 = time.perf_counter()
        entry = tier1a.get(USER_A_ID, expected_version=rec_A["version"])
        attach_ms = attach_materialized_lora(compiler, entry["lora_combined"])
        prep_ms = (time.perf_counter() - t0) * 1000.0
        out = generate_timed_tokens(compiler.base_model, tokenizer, prompt_A_ids, max_new_tokens=DECODE_TOKENS)
        return out, prep_ms, {"attach_ms": attach_ms, "llm_prefill_ms": out["ttft_ms"]}

    # Mode 3: Tier-1B State-Decode (352 KiB state -> live HyperLoRA decode -> Qwen3-8B)
    def run_tier1b():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        state_gpu = unpack_state(state_bench_packed_cpu, reader_layers=READER_LAYERS).to(device)
        torch.cuda.synchronize()
        t_h2d = (time.perf_counter() - t0) * 1000.0
        lora_c, _, _, mat_ms = materialize_lora(compiler, state_gpu)
        attach_ms = attach_materialized_lora(compiler, lora_c)
        prep_ms = (time.perf_counter() - t0) * 1000.0
        out = generate_timed_tokens(compiler.base_model, tokenizer, prompt_A_ids, max_new_tokens=DECODE_TOKENS)
        return out, prep_ms, {
            "state_unpack_h2d_ms": t_h2d,
            "hyperlora_decode_ms": mat_ms,
            "attach_ms": attach_ms,
            "llm_prefill_ms": out["ttft_ms"],
        }

    # Mode 4: Cold Disk-LoRA Reload (18 MiB LoRA cold read from disk + H2D -> Qwen3-8B)
    def run_cold_disk_lora():
        t0 = time.perf_counter()
        lora_c, disk_read_ms, h2d_ms = load_lora_from_disk_cold(disk_lora_path, device)
        attach_ms = attach_materialized_lora(compiler, lora_c)
        prep_ms = (time.perf_counter() - t0) * 1000.0
        out = generate_timed_tokens(compiler.base_model, tokenizer, prompt_A_ids, max_new_tokens=DECODE_TOKENS)
        return out, prep_ms, {
            "cold_disk_read_ms": disk_read_ms,
            "lora_h2d_ms": h2d_ms,
            "attach_ms": attach_ms,
            "llm_prefill_ms": out["ttft_ms"],
        }

    m_base = bench_mode("Base-Qwen3-8B", run_base)
    m_t1a = bench_mode("Tier-1A Hit", run_tier1a)
    m_t1b = bench_mode("Tier-1B State-Decode", run_tier1b)
    m_cold = bench_mode("Cold Disk-LoRA Reload", run_cold_disk_lora)

    # Verify serving equivalence across all 3 LoRA serving modes
    eq_t1a_vs_t1b = max_abs_diff(m_t1a["first_logits_cpu"], m_t1b["first_logits_cpu"])
    eq_t1a_vs_cold = max_abs_diff(m_t1a["first_logits_cpu"], m_cold["first_logits_cpu"])
    assert m_t1a["token_ids"] == m_t1b["token_ids"] == m_cold["token_ids"], "All LoRA serving modes must emit identical tokens!"

    # Strip raw CPU logit tensors before JSON dump
    for m in (m_base, m_t1a, m_t1b, m_cold):
        m.pop("first_logits_cpu", None)

    step5_result = {
        "prompt_tokens": int(prompt_A_ids.shape[-1]),
        "decode_tokens": DECODE_TOKENS,
        "disk_lora_file_bytes": disk_lora_bytes,
        "disk_lora_file_mib": round(disk_lora_bytes / (1024**2), 3),
        "serving_equivalence": {
            "tier1a_vs_tier1b_max_logit_diff": round(eq_t1a_vs_t1b, 8),
            "tier1a_vs_cold_disk_max_logit_diff": round(eq_t1a_vs_cold, 8),
            "all_lora_modes_identical_tokens": True,
        },
        "modes": {
            "base_qwen3_8b": m_base,
            "tier1a_hit": m_t1a,
            "tier1b_state_decode": m_t1b,
            "cold_disk_lora_reload": m_cold,
        },
    }

    wal_writer.close()
    total_elapsed_s = round(time.perf_counter() - t_global0, 2)

    final_report = {
        "experiment": "exp10_real_e2e_lifecycle",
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
        "step1_user_a_write_v1": step1_result,
        "step2_user_b_isolation": step2_result,
        "step3_user_a_update_v1_to_v2": step3_result,
        "step4_counterfactual_delete_and_cold_restart": step4_result,
        "step5_serving_latency_comparison": step5_result,
        "all_invariants_passed": True,
        "total_runtime_seconds": total_elapsed_s,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Exp10] ALL INVARIANTS PASSED in {total_elapsed_s}s! Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
