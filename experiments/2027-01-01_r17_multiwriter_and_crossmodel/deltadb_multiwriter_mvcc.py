#!/usr/bin/env python3
"""DeltaDB R17: Real Multi-Writer CoW-MVCC Store with Per-Tenant OCC/CAS,
Fail-Closed Poisoned-Store Fencing, Globally Unique Scoped op_id Deduplication,
Disjoint-Tenant Lock-Free Parallel Compute, CRC32-WAL, Atomic Manifest,
Reader Snapshot Pinning (EBR), Crash Injection, and Independent Serial Replay Verifier.

Concurrency, Linearizability & Failure-Fencing Contract (Explicit Thread/Worker Scope):
  - Scope: Single-node multi-threaded engine (`threading` workers sharing one
    process-local `DeltaDBMultiWriterMVCCStore` backed by durable disk WAL,
    immutable CoW page-aligned state files, and atomic `manifest.json`).
    Multi-process / distributed multi-node coordination is outside scope.
  - Disjoint-Tenant Parallelism: Heavy state computation (e.g., ModernBERT
    session encoding + MemDelta writer `update()` or counterfactual replay)
    executes strictly OUTSIDE `_commit_lock`, enabling lock-free parallel
    compute across disjoint tenants.
  - Same-Tenant Serializability (Per-Tenant OCC + CAS): Each writer snapshots
    `(expected_version, expected_commit_seq, base_h, base_sessions)` before
    compute. At commit time, under `_commit_lock`:
      1. Fail-closed fence check: if the store entered a poisoned state due to
         any prior durable-commit I/O error, immediately reject with
         `StorePoisonedError` (including any writer that was queued on
         `_commit_lock` and any reader calling `pin_snapshot`/`get_root`) until
         explicit `close()` + `reopen()` recovery.
      2. Globally unique `op_id` + fingerprint check: every committed `op_id`
         stores `op_fingerprint = sha256(op, uid, payload_or_del_idx)`.
         * Exact `(op_id, op_fingerprint)` match -> genuine idempotent retry
           (`idempotent_hit=True`), returns original committed receipt.
         * Same `op_id` with different tenant, op type, or payload -> REJECTS
           with `OpIdConflictError` (never silently deduplicates conflicting ops).
      3. CAS check: if `roots[uid].version != expected_version` or
         `roots[uid].commit_seq != expected_commit_seq`, abort the attempt,
         increment `conflict_retries`, reload the latest committed root for
         `uid`, recompute on top of it, and retry.
      4. Linearization Point & Fail-Closed Durability: once durable commit
         begins (WAL append/flush/fsync -> CoW state write -> atomic manifest),
         ANY exception poisons the store fail-closed so no subsequent caller can
         reuse `commit_seq` or `version`. Post-publication commit-log failures
         also poison the store while explicitly marking `committed_before_poison=True`.
  - Reader Snapshot Isolation (EBR `ref_count`): Readers pin `SnapshotHandle`
    via `pin_snapshot(uid)` and release via `unpin_snapshot(snap)`. Garbage
    collection (`gc_unpinned()`) never reclaims a state file with `ref_count > 0`
    or currently referenced as a tenant's live root.
  - Crash Recovery (`reopen()`): Scans `wal_delta.bin` with CRC32 validation
    (explicitly reporting and truncating any torn/corrupt tail), loads
    `manifest.json`, and deterministically rolls forward any durable WAL record
    with `commit_seq > manifest.commit_seq` so that every fsynced WAL commit is
    recovered idempotently with zero lost updates and preserved `op_id`
    fingerprints.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

PAGE_SIZE = 4096


class InjectedCrashError(RuntimeError):
    """Raised intentionally by crash-injection hooks to test durable recovery."""

    def __init__(self, point: str) -> None:
        super().__init__(f"Injected crash at {point}")
        self.point = point


class StorePoisonedError(RuntimeError):
    """Raised fail-closed when the store is poisoned after a durable-commit error."""

    def __init__(self, reason: str, stage: str, committed_before_poison: bool = False) -> None:
        super().__init__(
            f"Store is poisoned (stage={stage}, committed_before_poison={committed_before_poison}): "
            f"{reason}. Call close() and reopen() to recover."
        )
        self.reason = reason
        self.stage = stage
        self.committed_before_poison = committed_before_poison


class OpIdConflictError(ValueError):
    """Raised when an already-committed op_id is reused for a different tenant, op, or payload."""


def sha256_bytes16(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def compute_op_fingerprint(op: str, uid: int, payload_bytes: bytes = b"", delete_sess_idx: int = -1) -> str:
    h = hashlib.sha256()
    h.update(f"{op}:{uid}:{delete_sess_idx}:".encode("utf-8"))
    h.update(payload_bytes)
    return h.hexdigest()[:16]


def write_page_aligned(path: Path, raw_bytes: bytes) -> int:
    orig_len = len(raw_bytes)
    pad = (PAGE_SIZE - (orig_len % PAGE_SIZE)) % PAGE_SIZE
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(raw_bytes)
        if pad:
            f.write(b"\x00" * pad)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return orig_len


@dataclass(frozen=True)
class SnapshotHandle:
    uid: int
    version: int
    commit_seq: int
    state_path: str
    state_sha256: str
    adapter_int_id: int
    commit_timestamp_s: float


@dataclass
class StateBackend:
    """Pluggable compute backend (CPU deterministic or live GPU ModernBERT+MemDelta)."""

    encode_fn: Callable[[str], np.ndarray]
    init_state_fn: Callable[[], Any]
    update_fn: Callable[[Any, np.ndarray], Any]
    pack_bytes_fn: Callable[[Any], bytes]


def make_deterministic_cpu_backend(state_dim: int = 1024, delay_sec: float = 0.0) -> StateBackend:
    """Pure, bit-deterministic, non-commutative CPU backend for concurrency & crash tests."""

    def encode_fn(text: str) -> np.ndarray:
        if delay_sec > 0:
            time.sleep(delay_sec)
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        return rng.standard_normal(state_dim).astype(np.float32)

    def init_state_fn() -> np.ndarray:
        return np.zeros(state_dim, dtype=np.float32)

    def update_fn(h_prev: np.ndarray, q: np.ndarray) -> np.ndarray:
        if delay_sec > 0:
            time.sleep(delay_sec)
        rolled = np.roll(h_prev, 1)
        out = (0.75 * rolled + 0.25 * q + 0.10 * np.tanh(h_prev * q)).astype(np.float32)
        return out

    def pack_bytes_fn(h: np.ndarray) -> bytes:
        return np.ascontiguousarray(h, dtype=np.float32).tobytes()

    return StateBackend(
        encode_fn=encode_fn,
        init_state_fn=init_state_fn,
        update_fn=update_fn,
        pack_bytes_fn=pack_bytes_fn,
    )


def _read_valid_wal_records(wal_path: Path, truncate_torn: bool = False) -> Tuple[List[Dict[str, Any]], int]:
    """Read CRC32-framed WAL records; optionally truncate torn/corrupt tail frame."""
    if not wal_path.exists():
        return [], 0
    raw = wal_path.read_bytes()
    pos = 0
    n = len(raw)
    records: List[Dict[str, Any]] = []
    torn_bytes = 0
    while pos < n:
        if pos + 12 > n:
            torn_bytes = n - pos
            break
        crc_stored, hlen, plen = struct.unpack_from("<III", raw, pos)
        end = pos + 12 + hlen + plen
        if end > n:
            torn_bytes = n - pos
            break
        frame = raw[pos + 4 : end]
        crc_calc = zlib.crc32(frame) & 0xFFFFFFFF
        if crc_calc != crc_stored:
            torn_bytes = n - pos
            break
        hdr = json.loads(raw[pos + 12 : pos + 12 + hlen].decode("utf-8"))
        payload = raw[pos + 12 + hlen : end]
        hdr["_payload"] = payload
        records.append(hdr)
        pos = end
    if truncate_torn and torn_bytes > 0:
        with open(wal_path, "r+b") as f:
            f.truncate(pos)
            f.flush()
            os.fsync(f.fileno())
    return records, torn_bytes


class DeltaDBMultiWriterMVCCStore:
    """Thread-safe Multi-Writer CoW-MVCC Store with per-tenant OCC/CAS,
    fail-closed poisoned-store fencing, scoped op_id deduplication,
    lock-free disjoint compute, EBR pinning, and deterministic crash recovery."""

    def __init__(
        self,
        store_dir: Path,
        backend: StateBackend,
        t0_mono: Optional[float] = None,
        base_adapter_id: int = 800000,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.wal_path = self.store_dir / "wal_delta.bin"
        self.manifest_path = self.store_dir / "manifest.json"
        self.commits_jsonl = self.store_dir / "live_commits.jsonl"
        self.backend = backend
        self.t0_mono = t0_mono if t0_mono is not None else time.perf_counter()

        self._commit_lock = threading.Lock()
        self._commit_seq = 0
        self._next_adapter_id = base_adapter_id
        self._roots: Dict[int, SnapshotHandle] = {}
        self._refcounts: Dict[str, int] = {}
        self._sessions: Dict[int, List[Tuple[int, np.ndarray, bool]]] = {}
        self._states_h: Dict[int, Any] = {}
        self._committed_op_ids: Dict[str, Dict[str, Any]] = {}
        self._committed_history: List[Dict[str, Any]] = []
        self._all_state_files: Dict[str, int] = {}

        # Fail-closed poisoned-store fence state
        self._poisoned: bool = False
        self._poison_reason: str = ""
        self._poison_stage: str = ""
        self._committed_before_poison: bool = False

        # Metrics & instrumentation
        self._lock_hold_ms_samples: List[float] = []
        self._lock_wait_ms_samples: List[float] = []
        self._total_conflict_retries = 0
        self._total_idempotent_hits = 0
        self._reclaimed_files = 0
        self._deferred_gc_checks = 0

        self._crash_hooks: Dict[str, int] = {}
        self._wal_f = open(self.wal_path, "ab")

    @property
    def is_poisoned(self) -> bool:
        with self._commit_lock:
            return self._poisoned

    def _check_poisoned_locked(self) -> None:
        if self._poisoned:
            raise StorePoisonedError(
                self._poison_reason,
                self._poison_stage,
                self._committed_before_poison,
            )

    def _poison_locked(self, stage: str, exc: BaseException, committed_before_poison: bool = False) -> None:
        self._poisoned = True
        self._poison_stage = stage
        self._poison_reason = f"{type(exc).__name__}: {exc}"
        self._committed_before_poison = committed_before_poison

    def _check_idempotent_or_conflict_locked(self, op_id: str, op_fp: str) -> Optional[Dict[str, Any]]:
        """Check committed op_id: return idempotent receipt if fingerprint matches,
        or raise OpIdConflictError if reused for a different tenant/op/payload."""
        existing = self._committed_op_ids.get(op_id)
        if existing is None:
            return None
        existing_fp = existing.get("op_fingerprint")
        if existing_fp is not None and existing_fp != op_fp:
            raise OpIdConflictError(
                f"Conflicting reuse of op_id={op_id!r}: committed fingerprint={existing_fp} "
                f"(op={existing.get('op')}, uid={existing.get('uid')}) != requested fingerprint={op_fp}"
            )
        self._total_idempotent_hits += 1
        rec = dict(existing)
        rec["idempotent_hit"] = True
        return rec

    def close(self) -> None:
        with self._commit_lock:
            if not self._wal_f.closed:
                try:
                    self._wal_f.flush()
                    os.fsync(self._wal_f.fileno())
                except OSError:
                    pass
                self._wal_f.close()

    def set_crash_hook(self, point: str, count: int = 1) -> None:
        with self._commit_lock:
            self._crash_hooks[point] = count

    def _maybe_crash(self, point: str) -> None:
        rem = self._crash_hooks.get(point, 0)
        if rem > 0:
            self._crash_hooks[point] = rem - 1
            raise InjectedCrashError(point)

    def _append_wal(
        self,
        op: str,
        op_id: str,
        op_fingerprint: str,
        uid: int,
        version: int,
        commit_seq: int,
        adapter_int_id: int,
        sess_idx: int,
        state_sha256: str,
        state_filename: str,
        payload: bytes,
    ) -> None:
        header = json.dumps(
            {
                "op": op,
                "op_id": op_id,
                "op_fingerprint": op_fingerprint,
                "uid": uid,
                "version": version,
                "commit_seq": commit_seq,
                "adapter_int_id": adapter_int_id,
                "sess_idx": sess_idx,
                "state_sha256": state_sha256,
                "state_filename": state_filename,
                "nbytes": len(payload),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        frame = struct.pack("<II", len(header), len(payload)) + header + payload
        crc = zlib.crc32(frame) & 0xFFFFFFFF
        self._wal_f.write(struct.pack("<I", crc) + frame)
        self._wal_f.flush()
        os.fsync(self._wal_f.fileno())

    def _write_manifest(self) -> None:
        doc = {
            "commit_seq": self._commit_seq,
            "next_adapter_id": self._next_adapter_id,
            "roots": {str(u): asdict(h) for u, h in self._roots.items()},
            "committed_op_ids": self._committed_op_ids,
        }
        tmp = self.manifest_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(doc))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.manifest_path)

    def seed_initial_tenant(
        self,
        uid: int,
        q_init_np: np.ndarray,
        h_init: Any,
        state_path: Optional[str] = None,
        op_id: Optional[str] = None,
    ) -> SnapshotHandle:
        oid = op_id or f"init_u{uid}"
        q_bytes = np.ascontiguousarray(q_init_np, dtype=np.float32).tobytes()
        op_fp = compute_op_fingerprint("INIT", uid, payload_bytes=q_bytes)
        raw_bytes = self.backend.pack_bytes_fn(h_init)
        sha = sha256_bytes16(raw_bytes)
        with self._commit_lock:
            self._check_poisoned_locked()
            dup = self._check_idempotent_or_conflict_locked(oid, op_fp)
            if dup is not None:
                return self._roots[uid]
            next_cseq = self._commit_seq + 1
            next_aid = self._next_adapter_id + 1
            if state_path is None:
                p = self.store_dir / f"state_u{uid:03d}_v1_seq{next_cseq}.bin"
                state_path_str = str(p)
            else:
                p = Path(state_path)
                state_path_str = state_path
            try:
                self._append_wal(
                    op="INIT",
                    op_id=oid,
                    op_fingerprint=op_fp,
                    uid=uid,
                    version=1,
                    commit_seq=next_cseq,
                    adapter_int_id=next_aid,
                    sess_idx=0,
                    state_sha256=sha,
                    state_filename=p.name,
                    payload=q_bytes,
                )
                if state_path is None:
                    write_page_aligned(p, raw_bytes)
                self._commit_seq = next_cseq
                self._next_adapter_id = next_aid
                snap = SnapshotHandle(
                    uid=uid,
                    version=1,
                    commit_seq=next_cseq,
                    state_path=state_path_str,
                    state_sha256=sha,
                    adapter_int_id=next_aid,
                    commit_timestamp_s=0.0,
                )
                rec = {
                    "op": "INIT",
                    "op_id": oid,
                    "op_fingerprint": op_fp,
                    "uid": uid,
                    "version": 1,
                    "commit_seq": next_cseq,
                    "state_path": state_path_str,
                    "state_sha256": sha,
                    "adapter_int_id": next_aid,
                    "commit_timestamp_s": 0.0,
                    "conflict_retries": 0,
                    "idempotent_hit": False,
                    "inflight_pins_on_prev_version": 0,
                }
                self._roots[uid] = snap
                self._committed_op_ids[oid] = rec
                self._write_manifest()
                self._sessions[uid] = [(0, np.ascontiguousarray(q_init_np, dtype=np.float32).copy(), True)]
                self._states_h[uid] = h_init
                self._all_state_files[state_path_str] = uid
                self._committed_history.append(rec)
            except BaseException as exc:
                self._poison_locked("seed_durable_commit", exc, committed_before_poison=False)
                raise
            try:
                with open(self.commits_jsonl, "a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec) + "\n")
            except BaseException as exc:
                self._poison_locked("seed_post_publish_log", exc, committed_before_poison=True)
                raise
            return snap

    def pin_snapshot(self, uid: int) -> Tuple[SnapshotHandle, float]:
        with self._commit_lock:
            self._check_poisoned_locked()
            snap = self._roots[uid]
            self._refcounts[snap.state_path] = self._refcounts.get(snap.state_path, 0) + 1
            admit_s = round(time.perf_counter() - self.t0_mono, 5)
            return snap, admit_s

    def unpin_snapshot(self, snap: SnapshotHandle) -> None:
        with self._commit_lock:
            cur = self._refcounts.get(snap.state_path, 0)
            self._refcounts[snap.state_path] = max(0, cur - 1)

    def get_refcount(self, state_path: str) -> int:
        with self._commit_lock:
            return self._refcounts.get(state_path, 0)

    def get_root(self, uid: int) -> SnapshotHandle:
        with self._commit_lock:
            self._check_poisoned_locked()
            return self._roots[uid]

    def gc_unpinned(self) -> Dict[str, int]:
        """Reclaim superseded state files with ref_count == 0."""
        reclaimed = 0
        pinned_skipped = 0
        with self._commit_lock:
            self._check_poisoned_locked()
            live_paths = {h.state_path for h in self._roots.values()}
            for path_str in list(self._all_state_files.keys()):
                if path_str in live_paths:
                    continue
                if self._refcounts.get(path_str, 0) > 0:
                    pinned_skipped += 1
                    self._deferred_gc_checks += 1
                    continue
                p = Path(path_str)
                if p.exists() and p.parent == self.store_dir:
                    p.unlink()
                    reclaimed += 1
                    self._reclaimed_files += 1
                self._all_state_files.pop(path_str, None)
        return {"reclaimed": reclaimed, "pinned_skipped": pinned_skipped}

    def commit_append(
        self,
        uid: int,
        session_text: str,
        op_id: str,
        writer_id: str = "w0",
        tag: str = "multiwriter",
        pre_compute_barrier: Optional[threading.Barrier] = None,
        post_compute_sleep_sec: float = 0.0,
        pre_commit_barrier: Optional[threading.Barrier] = None,
        max_retries: int = 64,
    ) -> Dict[str, Any]:
        """Multi-writer OCC+CAS APPEND with fail-closed fencing, scoped op_id, and lock-free compute."""
        t_start = time.perf_counter()

        # Encode session OUTSIDE commit lock (parallel across writers!)
        t_enc0 = time.perf_counter()
        q_np = np.ascontiguousarray(self.backend.encode_fn(session_text), dtype=np.float32)
        q_bytes = q_np.tobytes()
        op_fp = compute_op_fingerprint("APPEND", uid, payload_bytes=q_bytes)
        encode_ms = (time.perf_counter() - t_enc0) * 1000.0

        retries = 0
        barrier_used_pre = False
        barrier_used_post = False
        while retries <= max_retries:
            # 1. Capture tenant root snapshot (brief lock)
            tw0 = time.perf_counter()
            with self._commit_lock:
                self._lock_wait_ms_samples.append((time.perf_counter() - tw0) * 1000.0)
                th0 = time.perf_counter()
                self._check_poisoned_locked()
                dup = self._check_idempotent_or_conflict_locked(op_id, op_fp)
                if dup is not None:
                    self._lock_hold_ms_samples.append((time.perf_counter() - th0) * 1000.0)
                    return dup
                expected_snap = self._roots[uid]
                base_h = self._states_h[uid]
                next_sess_idx = len(self._sessions[uid])
                self._lock_hold_ms_samples.append((time.perf_counter() - th0) * 1000.0)

            if pre_compute_barrier is not None and not barrier_used_pre:
                barrier_used_pre = True
                pre_compute_barrier.wait()

            # 2. Heavy state update strictly OUTSIDE commit lock!
            h_new = self.backend.update_fn(base_h, q_np)
            raw_bytes = self.backend.pack_bytes_fn(h_new)
            sha = sha256_bytes16(raw_bytes)

            if post_compute_sleep_sec > 0 and retries == 0:
                time.sleep(post_compute_sleep_sec)
            if pre_commit_barrier is not None and not barrier_used_post:
                barrier_used_post = True
                pre_commit_barrier.wait()

            # 3. OCC CAS commit under brief lock (with fail-closed poison fence!)
            tw1 = time.perf_counter()
            with self._commit_lock:
                self._lock_wait_ms_samples.append((time.perf_counter() - tw1) * 1000.0)
                th1 = time.perf_counter()
                self._check_poisoned_locked()
                dup = self._check_idempotent_or_conflict_locked(op_id, op_fp)
                if dup is not None:
                    self._lock_hold_ms_samples.append((time.perf_counter() - th1) * 1000.0)
                    return dup

                cur_snap = self._roots[uid]
                if (
                    cur_snap.version != expected_snap.version
                    or cur_snap.commit_seq != expected_snap.commit_seq
                ):
                    retries += 1
                    self._total_conflict_retries += 1
                    self._lock_hold_ms_samples.append((time.perf_counter() - th1) * 1000.0)
                    continue

                # CAS succeeded -> Durable commit attempt begins (fail-closed on ANY error!)
                next_ver = cur_snap.version + 1
                next_cseq = self._commit_seq + 1
                next_aid = self._next_adapter_id + 1
                new_path = self.store_dir / f"state_u{uid:03d}_v{next_ver}_seq{next_cseq}.bin"
                prev_root_saved = self._roots[uid]
                prev_cseq_saved = self._commit_seq
                prev_aid_saved = self._next_adapter_id

                stage = "before_wal"
                try:
                    self._maybe_crash("before_wal")
                    stage = "wal_append"
                    self._append_wal(
                        op="APPEND",
                        op_id=op_id,
                        op_fingerprint=op_fp,
                        uid=uid,
                        version=next_ver,
                        commit_seq=next_cseq,
                        adapter_int_id=next_aid,
                        sess_idx=next_sess_idx,
                        state_sha256=sha,
                        state_filename=new_path.name,
                        payload=q_bytes,
                    )
                    stage = "after_wal_before_state"
                    self._maybe_crash("after_wal_before_state")
                    stage = "state_write"
                    write_page_aligned(new_path, raw_bytes)
                    stage = "after_state_before_manifest"
                    self._maybe_crash("after_state_before_manifest")

                    self._commit_seq = next_cseq
                    self._next_adapter_id = next_aid
                    inflight_pins = self._refcounts.get(cur_snap.state_path, 0)
                    commit_ts = round(time.perf_counter() - self.t0_mono, 5)
                    new_snap = SnapshotHandle(
                        uid=uid,
                        version=next_ver,
                        commit_seq=next_cseq,
                        state_path=str(new_path),
                        state_sha256=sha,
                        adapter_int_id=next_aid,
                        commit_timestamp_s=commit_ts,
                    )
                    rec = {
                        "op": "APPEND",
                        "op_id": op_id,
                        "op_fingerprint": op_fp,
                        "writer_id": writer_id,
                        "tag": tag,
                        "uid": uid,
                        "version": next_ver,
                        "commit_seq": next_cseq,
                        "sess_idx": next_sess_idx,
                        "state_path": str(new_path),
                        "state_sha256": sha,
                        "adapter_int_id": next_aid,
                        "commit_timestamp_s": commit_ts,
                        "encode_ms": round(encode_ms, 2),
                        "commit_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                        "conflict_retries": retries,
                        "idempotent_hit": False,
                        "inflight_pins_on_prev_version": inflight_pins,
                        "prev_version": cur_snap.version,
                        "expected_version": expected_snap.version,
                    }
                    stage = "manifest_write"
                    self._roots[uid] = new_snap
                    self._committed_op_ids[op_id] = rec
                    self._write_manifest()

                    stage = "after_manifest_before_publish"
                    if self._crash_hooks.get("after_manifest_before_publish", 0) > 0:
                        self._roots[uid] = prev_root_saved
                        self._committed_op_ids.pop(op_id, None)
                        self._commit_seq = prev_cseq_saved
                        self._next_adapter_id = prev_aid_saved
                        self._maybe_crash("after_manifest_before_publish")

                    # In-memory root & state published
                    self._sessions[uid].append((next_sess_idx, q_np.copy(), True))
                    self._states_h[uid] = h_new
                    self._all_state_files[str(new_path)] = uid
                    self._committed_history.append(rec)
                except BaseException as exc:
                    self._roots[uid] = prev_root_saved
                    self._committed_op_ids.pop(op_id, None)
                    self._commit_seq = prev_cseq_saved
                    self._next_adapter_id = prev_aid_saved
                    self._poison_locked(stage, exc, committed_before_poison=False)
                    self._lock_hold_ms_samples.append((time.perf_counter() - th1) * 1000.0)
                    raise

                # Post-publication commit log & hook (commit IS already durable & published!)
                try:
                    with open(self.commits_jsonl, "a", encoding="utf-8") as cf:
                        cf.write(json.dumps(rec) + "\n")
                    self._lock_hold_ms_samples.append((time.perf_counter() - th1) * 1000.0)
                    self._maybe_crash("after_publish")
                except BaseException as exc:
                    self._poison_locked("after_publish", exc, committed_before_poison=True)
                    raise
                return rec

        raise RuntimeError(f"OCC max_retries={max_retries} exceeded for APPEND uid={uid} op_id={op_id}")

    def commit_purge(
        self,
        uid: int,
        delete_sess_idx: int,
        op_id: str,
        writer_id: str = "w0",
        tag: str = "multiwriter_purge",
        pre_compute_barrier: Optional[threading.Barrier] = None,
        post_compute_sleep_sec: float = 0.0,
        pre_commit_barrier: Optional[threading.Barrier] = None,
        max_retries: int = 64,
    ) -> Dict[str, Any]:
        """Multi-writer OCC+CAS PURGE via Counterfactual MVCC Replay with fail-closed fencing."""
        t_start = time.perf_counter()
        op_fp = compute_op_fingerprint("PURGE", uid, delete_sess_idx=delete_sess_idx)
        retries = 0
        barrier_used_pre = False
        barrier_used_post = False

        while retries <= max_retries:
            tw0 = time.perf_counter()
            with self._commit_lock:
                self._lock_wait_ms_samples.append((time.perf_counter() - tw0) * 1000.0)
                th0 = time.perf_counter()
                self._check_poisoned_locked()
                dup = self._check_idempotent_or_conflict_locked(op_id, op_fp)
                if dup is not None:
                    self._lock_hold_ms_samples.append((time.perf_counter() - th0) * 1000.0)
                    return dup
                expected_snap = self._roots[uid]
                sess_copy = [(si, q.copy(), alive) for (si, q, alive) in self._sessions[uid]]
                self._lock_hold_ms_samples.append((time.perf_counter() - th0) * 1000.0)

            if pre_compute_barrier is not None and not barrier_used_pre:
                barrier_used_pre = True
                pre_compute_barrier.wait()

            # Counterfactual replay OUTSIDE commit lock!
            retained = [(si, q) for (si, q, alive) in sess_copy if alive and si != delete_sess_idx]
            h_rep = self.backend.init_state_fn()
            for _, q_item in retained:
                h_rep = self.backend.update_fn(h_rep, q_item)
            raw_bytes = self.backend.pack_bytes_fn(h_rep)
            sha = sha256_bytes16(raw_bytes)

            if post_compute_sleep_sec > 0 and retries == 0:
                time.sleep(post_compute_sleep_sec)
            if pre_commit_barrier is not None and not barrier_used_post:
                barrier_used_post = True
                pre_commit_barrier.wait()

            tw1 = time.perf_counter()
            with self._commit_lock:
                self._lock_wait_ms_samples.append((time.perf_counter() - tw1) * 1000.0)
                th1 = time.perf_counter()
                self._check_poisoned_locked()
                dup = self._check_idempotent_or_conflict_locked(op_id, op_fp)
                if dup is not None:
                    self._lock_hold_ms_samples.append((time.perf_counter() - th1) * 1000.0)
                    return dup

                cur_snap = self._roots[uid]
                if (
                    cur_snap.version != expected_snap.version
                    or cur_snap.commit_seq != expected_snap.commit_seq
                ):
                    retries += 1
                    self._total_conflict_retries += 1
                    self._lock_hold_ms_samples.append((time.perf_counter() - th1) * 1000.0)
                    continue

                next_ver = cur_snap.version + 1
                next_cseq = self._commit_seq + 1
                next_aid = self._next_adapter_id + 1
                new_path = self.store_dir / f"state_u{uid:03d}_v{next_ver}_seq{next_cseq}.bin"
                prev_root_saved = self._roots[uid]
                prev_cseq_saved = self._commit_seq
                prev_aid_saved = self._next_adapter_id

                stage = "before_wal"
                try:
                    self._maybe_crash("before_wal")
                    stage = "wal_append"
                    self._append_wal(
                        op="PURGE",
                        op_id=op_id,
                        op_fingerprint=op_fp,
                        uid=uid,
                        version=next_ver,
                        commit_seq=next_cseq,
                        adapter_int_id=next_aid,
                        sess_idx=delete_sess_idx,
                        state_sha256=sha,
                        state_filename=new_path.name,
                        payload=b"",
                    )
                    stage = "after_wal_before_state"
                    self._maybe_crash("after_wal_before_state")
                    stage = "state_write"
                    write_page_aligned(new_path, raw_bytes)
                    stage = "after_state_before_manifest"
                    self._maybe_crash("after_state_before_manifest")

                    self._commit_seq = next_cseq
                    self._next_adapter_id = next_aid
                    inflight_pins = self._refcounts.get(cur_snap.state_path, 0)
                    commit_ts = round(time.perf_counter() - self.t0_mono, 5)
                    new_snap = SnapshotHandle(
                        uid=uid,
                        version=next_ver,
                        commit_seq=next_cseq,
                        state_path=str(new_path),
                        state_sha256=sha,
                        adapter_int_id=next_aid,
                        commit_timestamp_s=commit_ts,
                    )
                    rec = {
                        "op": "PURGE",
                        "op_id": op_id,
                        "op_fingerprint": op_fp,
                        "writer_id": writer_id,
                        "tag": tag,
                        "uid": uid,
                        "deleted_sess_idx": delete_sess_idx,
                        "retained_sessions": [si for (si, _) in retained],
                        "version": next_ver,
                        "commit_seq": next_cseq,
                        "state_path": str(new_path),
                        "state_sha256": sha,
                        "adapter_int_id": next_aid,
                        "commit_timestamp_s": commit_ts,
                        "commit_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                        "conflict_retries": retries,
                        "idempotent_hit": False,
                        "inflight_pins_on_prev_version": inflight_pins,
                        "prev_version": cur_snap.version,
                        "expected_version": expected_snap.version,
                    }
                    stage = "manifest_write"
                    self._roots[uid] = new_snap
                    self._committed_op_ids[op_id] = rec
                    self._write_manifest()

                    stage = "after_manifest_before_publish"
                    if self._crash_hooks.get("after_manifest_before_publish", 0) > 0:
                        self._roots[uid] = prev_root_saved
                        self._committed_op_ids.pop(op_id, None)
                        self._commit_seq = prev_cseq_saved
                        self._next_adapter_id = prev_aid_saved
                        self._maybe_crash("after_manifest_before_publish")

                    self._sessions[uid] = [
                        (si, q, (alive and si != delete_sess_idx))
                        for (si, q, alive) in self._sessions[uid]
                    ]
                    self._states_h[uid] = h_rep
                    self._all_state_files[str(new_path)] = uid
                    self._committed_history.append(rec)
                except BaseException as exc:
                    self._roots[uid] = prev_root_saved
                    self._committed_op_ids.pop(op_id, None)
                    self._commit_seq = prev_cseq_saved
                    self._next_adapter_id = prev_aid_saved
                    self._poison_locked(stage, exc, committed_before_poison=False)
                    self._lock_hold_ms_samples.append((time.perf_counter() - th1) * 1000.0)
                    raise

                try:
                    with open(self.commits_jsonl, "a", encoding="utf-8") as cf:
                        cf.write(json.dumps(rec) + "\n")
                    self._lock_hold_ms_samples.append((time.perf_counter() - th1) * 1000.0)
                    self._maybe_crash("after_publish")
                except BaseException as exc:
                    self._poison_locked("after_publish", exc, committed_before_poison=True)
                    raise
                return rec

        raise RuntimeError(f"OCC max_retries={max_retries} exceeded for PURGE uid={uid} op_id={op_id}")

    @classmethod
    def reopen(cls, store_dir: Path, backend: StateBackend) -> Tuple["DeltaDBMultiWriterMVCCStore", Dict[str, Any]]:
        """Durable crash-recovery reopen: validates CRC32 WAL, explicitly reports &
        truncates torn/corrupt tail, and deterministically rolls forward any fsynced
        WAL commit ahead of manifest while restoring scoped op_id fingerprints."""
        store_dir = Path(store_dir)
        wal_path = store_dir / "wal_delta.bin"
        manifest_path = store_dir / "manifest.json"
        records, torn_bytes = _read_valid_wal_records(wal_path, truncate_torn=True)

        manifest_cseq = 0
        if manifest_path.exists():
            mdoc = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_cseq = int(mdoc.get("commit_seq", 0))

        store = cls(store_dir=store_dir, backend=backend)
        rolled_forward = 0
        rebuilt_state_files = 0
        for rec in records:
            op = rec["op"]
            oid = rec["op_id"]
            uid = int(rec["uid"])
            ver = int(rec["version"])
            cseq = int(rec["commit_seq"])
            aid = int(rec["adapter_int_id"])
            sidx = int(rec["sess_idx"])
            expected_sha = rec["state_sha256"]
            sfname = rec["state_filename"]
            payload = rec["_payload"]
            op_fp = rec.get("op_fingerprint") or compute_op_fingerprint(
                op, uid, payload_bytes=payload if op in ("INIT", "APPEND") else b"",
                delete_sess_idx=sidx if op == "PURGE" else -1,
            )

            if op == "INIT":
                q_np = np.frombuffer(payload, dtype=np.float32).copy()
                h_cur = backend.update_fn(backend.init_state_fn(), q_np)
                store._sessions[uid] = [(0, q_np, True)]
                store._states_h[uid] = h_cur
            elif op == "APPEND":
                q_np = np.frombuffer(payload, dtype=np.float32).copy()
                h_cur = backend.update_fn(store._states_h[uid], q_np)
                store._sessions[uid].append((sidx, q_np, True))
                store._states_h[uid] = h_cur
            elif op == "PURGE":
                store._sessions[uid] = [
                    (si, q, (alive and si != sidx))
                    for (si, q, alive) in store._sessions[uid]
                ]
                h_cur = backend.init_state_fn()
                for _, q_item, alive in store._sessions[uid]:
                    if alive:
                        h_cur = backend.update_fn(h_cur, q_item)
                store._states_h[uid] = h_cur
            else:
                raise ValueError(f"Unknown WAL op: {op}")

            raw_bytes = backend.pack_bytes_fn(h_cur)
            calc_sha = sha256_bytes16(raw_bytes)
            if calc_sha != expected_sha:
                raise RuntimeError(
                    f"WAL replay SHA mismatch at commit_seq={cseq} uid={uid} v{ver}: "
                    f"calc={calc_sha} != wal={expected_sha}"
                )

            spath = store_dir / sfname
            if not spath.exists():
                write_page_aligned(spath, raw_bytes)
                rebuilt_state_files += 1
            else:
                disk_sha = sha256_bytes16(spath.read_bytes()[: len(raw_bytes)])
                if disk_sha != expected_sha:
                    write_page_aligned(spath, raw_bytes)
                    rebuilt_state_files += 1

            snap = SnapshotHandle(
                uid=uid,
                version=ver,
                commit_seq=cseq,
                state_path=str(spath),
                state_sha256=expected_sha,
                adapter_int_id=aid,
                commit_timestamp_s=0.0,
            )
            store._roots[uid] = snap
            store._all_state_files[str(spath)] = uid
            store._commit_seq = max(store._commit_seq, cseq)
            store._next_adapter_id = max(store._next_adapter_id, aid)
            receipt = {
                "op": op,
                "op_id": oid,
                "op_fingerprint": op_fp,
                "uid": uid,
                "version": ver,
                "commit_seq": cseq,
                "state_path": str(spath),
                "state_sha256": expected_sha,
                "adapter_int_id": aid,
                "commit_timestamp_s": 0.0,
                "conflict_retries": 0,
                "idempotent_hit": False,
            }
            store._committed_op_ids[oid] = receipt
            store._committed_history.append(receipt)
            if cseq > manifest_cseq:
                rolled_forward += 1

        store._write_manifest()
        info = {
            "wal_records_recovered": len(records),
            "uncertain_tail_detected": torn_bytes > 0,
            "torn_tail_bytes_truncated": torn_bytes,
            "manifest_cseq_before": manifest_cseq,
            "recovered_cseq": store._commit_seq,
            "rolled_forward_commits": rolled_forward,
            "rebuilt_state_files": rebuilt_state_files,
        }
        return store, info

    def lock_stats(self) -> Dict[str, Any]:
        with self._commit_lock:
            def _s(vals: List[float]) -> Dict[str, float]:
                if not vals:
                    return {"n": 0, "mean": 0.0, "p99": 0.0, "max": 0.0}
                sv = sorted(vals)
                idx99 = min(len(sv) - 1, int(0.99 * (len(sv) - 1)))
                return {
                    "n": len(sv),
                    "mean": round(sum(sv) / len(sv), 4),
                    "p99": round(sv[idx99], 4),
                    "max": round(sv[-1], 4),
                }

            return {
                "total_conflict_retries": self._total_conflict_retries,
                "total_idempotent_hits": self._total_idempotent_hits,
                "reclaimed_files": self._reclaimed_files,
                "deferred_gc_checks": self._deferred_gc_checks,
                "poisoned": self._poisoned,
                "lock_wait_ms": _s(self._lock_wait_ms_samples),
                "lock_hold_ms": _s(self._lock_hold_ms_samples),
            }


def verify_independent_serial_replay(
    store_dir: Path,
    backend: StateBackend,
    expected_op_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Independent serial replay checker: re-reads durable WAL from disk,
    checks strict commit_seq & per-tenant version monotonicity, zero duplicate
    op_ids, zero lost updates, and bit-exact SHA-256 equivalence for EVERY
    committed version of EVERY tenant."""
    wal_path = Path(store_dir) / "wal_delta.bin"
    records, torn_bytes = _read_valid_wal_records(wal_path, truncate_torn=False)

    seen_op_ids: set[str] = set()
    duplicate_op_ids: List[str] = []
    prev_cseq = 0
    cseq_violations = 0
    tenant_versions: Dict[int, int] = {}
    version_violations = 0
    sessions: Dict[int, List[Tuple[int, np.ndarray, bool]]] = {}
    states: Dict[int, Any] = {}
    sha_mismatches: List[Dict[str, Any]] = []
    disk_file_mismatches: List[Dict[str, Any]] = []
    final_roots: Dict[int, Dict[str, Any]] = {}

    for rec in records:
        cseq = int(rec["commit_seq"])
        uid = int(rec["uid"])
        ver = int(rec["version"])
        oid = rec["op_id"]
        op = rec["op"]
        sidx = int(rec["sess_idx"])
        wal_sha = rec["state_sha256"]
        payload = rec["_payload"]

        if cseq <= prev_cseq:
            cseq_violations += 1
        prev_cseq = cseq

        expected_ver = tenant_versions.get(uid, 0) + 1
        if ver != expected_ver:
            version_violations += 1
        tenant_versions[uid] = ver

        if oid in seen_op_ids:
            duplicate_op_ids.append(oid)
        seen_op_ids.add(oid)

        if op == "INIT":
            q_np = np.frombuffer(payload, dtype=np.float32).copy()
            h_cur = backend.update_fn(backend.init_state_fn(), q_np)
            sessions[uid] = [(0, q_np, True)]
            states[uid] = h_cur
        elif op == "APPEND":
            q_np = np.frombuffer(payload, dtype=np.float32).copy()
            h_cur = backend.update_fn(states[uid], q_np)
            sessions[uid].append((sidx, q_np, True))
            states[uid] = h_cur
        elif op == "PURGE":
            sessions[uid] = [
                (si, q, (alive and si != sidx))
                for (si, q, alive) in sessions[uid]
            ]
            h_cur = backend.init_state_fn()
            for _, q_item, alive in sessions[uid]:
                if alive:
                    h_cur = backend.update_fn(h_cur, q_item)
            states[uid] = h_cur
        else:
            raise ValueError(f"Unknown WAL op {op}")

        raw_bytes = backend.pack_bytes_fn(h_cur)
        calc_sha = sha256_bytes16(raw_bytes)
        if calc_sha != wal_sha:
            sha_mismatches.append({"commit_seq": cseq, "uid": uid, "version": ver, "calc": calc_sha, "wal": wal_sha})

        spath = Path(store_dir) / rec["state_filename"]
        if spath.exists():
            dsha = sha256_bytes16(spath.read_bytes()[: len(raw_bytes)])
            if dsha != wal_sha:
                disk_file_mismatches.append({"commit_seq": cseq, "path": str(spath), "disk": dsha, "wal": wal_sha})

        final_roots[uid] = {"version": ver, "commit_seq": cseq, "state_sha256": wal_sha}

    missing_op_ids = []
    if expected_op_ids is not None:
        missing_op_ids = [o for o in expected_op_ids if o not in seen_op_ids]

    passed = (
        torn_bytes == 0
        and cseq_violations == 0
        and version_violations == 0
        and len(duplicate_op_ids) == 0
        and len(sha_mismatches) == 0
        and len(disk_file_mismatches) == 0
        and len(missing_op_ids) == 0
    )
    return {
        "passed": passed,
        "total_wal_records": len(records),
        "torn_bytes": torn_bytes,
        "cseq_violations": cseq_violations,
        "version_violations": version_violations,
        "duplicate_op_ids": duplicate_op_ids,
        "missing_op_ids": missing_op_ids,
        "sha_mismatches": sha_mismatches,
        "disk_file_mismatches": disk_file_mismatches,
        "final_roots": final_roots,
    }
