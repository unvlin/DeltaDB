#!/usr/bin/env python3
"""R25 Targeted Real Pretrained Qwen3-8B + ModernBERT + MemDelta Tier-1B Durable Replay Benchmark.

Targeted H100 follow-up to R24 closing all Tier-1B provenance and protocol audit items:
  1. Full 64-hex SHA-256 digests everywhere (zero 16-hex truncation) for states, deltas, WAL,
     and per-request JSONL.
  2. Persistent durable archive under OUT_DIR/tier1b_stores/{part_a,seed_101,seed_202,seed_303}/:
     - Full CRC32 WAL (`wal_gen1.jsonl`) recording full 64-hex `delta_sha256` and `state_sha256`.
     - Full checksummed delta sidecar `.npy` files (`delta_cseq*.npy`) retained on disk (never
       deleted in a TemporaryDirectory).
     - `version_replay_map.json` mapping every `(uid, version)` to its independently replayed
       full 64-hex SHA-256 from disk WAL + delta `.npy` files.
     - `part_a_trace.jsonl` recording every Part A barrier event, pin transition, and logit diff.
  3. Strict lock hierarchy `store.commit_lock -> tier1b.lock` for atomic version-validated
     publication and invalidation.
  4. A1 dual-barrier with finite timeouts (30s) and worker-thread exception propagation:
     - Barrier 1 after reader pins v1 AND enqueues async H2D fill on copy_stream (before writer).
     - Barrier 2 after writer commits v2 (before reader attempts publish) -> guaranteed rejection.
  5. A5 REAL pending-CUDA-event slot reuse test:
     - Reader records `done_ev` on `compute_stream` and unpins WITHOUT calling `done_ev.synchronize()`,
       verifying `done_ev.query() == False` (genuinely pending on GPU) at unpin/reallocation time,
       while `copy_stream.wait_event(done_ev)` gates reuse of the same slot for another tenant.
  6. Part B explicitly scoped as a single-reader, 2-writer serialized-inference PyTorch+CUDA-stream
     one-token decode prototype (not continuous batching or multi-reader). Every per-request JSONL
     row joins its full 64-hex `state_sha256` against the independently replayed WAL `replayed_wal_sha256`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import sys
import threading
import time
import traceback
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.dont_write_bytecode = True

STAGE_DIR = Path(os.environ.get("R25_STAGE_DIR", "/tmp/deltadb-work/r25-stage"))
OUT_DIR = Path(os.environ.get("R25_OUT_DIR", "/tmp/r25_work/out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

REPO_DIR = STAGE_DIR / "repo"
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from memdelta._compiler import CompilerModel
from memdelta._compiler.lora.injection import apply_lora
from memdelta._compiler.lora.merger import combine_lora
from memdelta.checkpoint import digest as sha256_file, load_writer
from memdelta.state import pack_state, unpack_state

ENCODER_LAYERS = 22
READER_LAYERS = 36
SLOTS = 8
D_LATENT = 512
T_CRIT_DF2 = 4.302652729911275  # 95% t-CI for n=3 seeds (df=2)
BARRIER_TIMEOUT_S = 30.0


def tensor_sha256_full(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()


def file_sha256_full(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mean_ci95_df2(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    hw = T_CRIT_DF2 * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(m, 4),
        "std_ddof1": round(sd, 4),
        "ci95_halfwidth": round(hw, 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def run_threads_checked(targets: List[Tuple[str, Any]]) -> None:
    """Run threads and propagate any exception immediately so failures can never be silent."""
    errs: List[Tuple[str, str]] = []
    err_lock = threading.Lock()

    def _wrap(name: str, fn: Any) -> None:
        try:
            fn()
        except BaseException:
            with err_lock:
                errs.append((name, traceback.format_exc()))

    threads = [threading.Thread(target=_wrap, args=(name, fn), name=name) for name, fn in targets]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=BARRIER_TIMEOUT_S * 3)
        if th.is_alive():
            raise TimeoutError(f"Thread {th.name} timed out after {BARRIER_TIMEOUT_S * 3}s")
    if errs:
        msg = "\n".join(f"--- Thread {n} ---\n{tb}" for n, tb in errs)
        raise RuntimeError(f"Worker thread error(s):\n{msg}")


@dataclass
class RootSnap:
    uid: int
    version: int
    state_packed_cpu: torch.Tensor  # pinned CPU tensor [1, 22, 1, 8, 512] fp32
    state_sha256: str               # full 64-hex SHA-256
    sessions: List[Tuple[int, torch.Tensor, bool]]


@dataclass
class Tier1BSlot:
    slot_id: int
    uid: int = -1
    version: int = -1
    state_sha256: str = ""
    valid: bool = False
    pin_count: int = 0
    last_used: int = 0
    ready_event: Optional[torch.cuda.Event] = None
    done_event: Optional[torch.cuda.Event] = None


class Tier1BResidentStateCache:
    """Version-keyed GPU Tier-1B state pool with async H2D fill, pin ownership & CUDA-event reuse."""

    def __init__(self, k_slots: int, device: torch.device) -> None:
        self.k_slots = k_slots
        self.device = device
        self.pool = torch.empty((k_slots, 1, ENCODER_LAYERS, 1, SLOTS, D_LATENT), dtype=torch.float32, device=device)
        self.slots = [Tier1BSlot(slot_id=i) for i in range(k_slots)]
        self.key_to_slot: Dict[Tuple[int, int, str], int] = {}
        self.lock = threading.Lock()
        self.copy_stream = torch.cuda.Stream(device=device)
        self.clock = 0

        # Telemetry counters
        self.hits = 0
        self.misses = 0
        self.stale_fills_rejected = 0
        self.invalidated_slots = 0
        self.slot_reuses_event_waited = 0
        self.slot_reuses_pending_event_observed = 0
        self.reclaimed_invalid_slots = 0
        self.pin_wait_events = 0

    def try_pin_hit(self, uid: int, version: int, state_sha256: str) -> Optional[Tuple[int, torch.Tensor, Optional[torch.cuda.Event]]]:
        with self.lock:
            sid = self.key_to_slot.get((uid, version, state_sha256))
            if sid is not None:
                sl = self.slots[sid]
                if sl.valid and sl.uid == uid and sl.version == version and sl.state_sha256 == state_sha256:
                    sl.pin_count += 1
                    self.clock += 1
                    sl.last_used = self.clock
                    self.hits += 1
                    return sid, self.pool[sid], sl.ready_event
            self.misses += 1
            return None

    def allocate_victim_slot(self) -> Tuple[int, bool]:
        """Select a free or LRU unpinned slot; wait on done_event on copy_stream before reusing GPU memory."""
        while True:
            ev_to_wait = None
            with self.lock:
                cand = [s for s in self.slots if (not s.valid) and s.pin_count == 0]
                if not cand:
                    cand = [s for s in self.slots if s.pin_count == 0]
                if cand:
                    victim = min(cand, key=lambda s: (s.valid, s.last_used))
                    if victim.valid:
                        self.key_to_slot.pop((victim.uid, victim.version, victim.state_sha256), None)
                    else:
                        self.reclaimed_invalid_slots += 1
                    ev_to_wait = victim.done_event
                    victim.valid = False
                    victim.uid = -1
                    victim.version = -1
                    victim.state_sha256 = ""
                    victim.pin_count = 1
                    victim.ready_event = None
                    victim.done_event = None
                    self.clock += 1
                    victim.last_used = self.clock
                    sid = victim.slot_id
                    break
            self.pin_wait_events += 1
            time.sleep(0.0005)

        was_pending = False
        if ev_to_wait is not None:
            was_pending = (not ev_to_wait.query())
            if was_pending:
                self.slot_reuses_pending_event_observed += 1
            self.copy_stream.wait_event(ev_to_wait)
            self.slot_reuses_event_waited += 1
        return sid, was_pending

    def async_fill_and_try_publish(
        self,
        snap: RootSnap,
        store: Any,
        after_h2d_enqueue_barrier: Optional[threading.Barrier] = None,
        before_publish_barrier: Optional[threading.Barrier] = None,
    ) -> Tuple[int, torch.Tensor, torch.cuda.Event, bool, bool]:
        """Launch async H2D copy on copy_stream, optionally coordinate dual barriers, then
        atomically version-validate and publish under strict lock order:
            store.commit_lock -> self.lock
        """
        sid, was_pending = self.allocate_victim_slot()
        fill_ev = torch.cuda.Event()
        with torch.cuda.stream(self.copy_stream):
            self.pool[sid].copy_(snap.state_packed_cpu, non_blocking=True)
            fill_ev.record(self.copy_stream)

        if after_h2d_enqueue_barrier is not None:
            after_h2d_enqueue_barrier.wait(timeout=BARRIER_TIMEOUT_S)
        if before_publish_barrier is not None:
            before_publish_barrier.wait(timeout=BARRIER_TIMEOUT_S)

        with store.commit_lock:
            cur_ver = store.roots[snap.uid].version
            with self.lock:
                sl = self.slots[sid]
                sl.ready_event = fill_ev
                if cur_ver == snap.version:
                    sl.uid = snap.uid
                    sl.version = snap.version
                    sl.state_sha256 = snap.state_sha256
                    sl.valid = True
                    self.key_to_slot[(snap.uid, snap.version, snap.state_sha256)] = sid
                    published = True
                else:
                    sl.valid = False
                    self.stale_fills_rejected += 1
                    published = False
        return sid, self.pool[sid], fill_ev, published, was_pending

    def unpin_slot(self, sid: int, done_ev: torch.cuda.Event) -> None:
        with self.lock:
            sl = self.slots[sid]
            sl.done_event = done_ev
            sl.pin_count = max(0, sl.pin_count - 1)

    def invalidate_below(self, uid: int, new_version: int) -> int:
        inv = 0
        with self.lock:
            for sl in self.slots:
                if sl.valid and sl.uid == uid and sl.version < new_version:
                    self.key_to_slot.pop((sl.uid, sl.version, sl.state_sha256), None)
                    sl.valid = False
                    inv += 1
            self.invalidated_slots += inv
        return inv

    def active_pins(self) -> int:
        with self.lock:
            return sum(s.pin_count for s in self.slots)


class PretrainedMVCCStore:
    """Durable CRC32 WAL + full checksummed delta sidecars + per-tenant OCC/CAS store."""

    def __init__(self, store_dir: Path, writer_model, device: torch.device, tier1b: Tier1BResidentStateCache) -> None:
        self.store_dir = store_dir
        if self.store_dir.exists():
            shutil.rmtree(self.store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.wal_path = store_dir / "wal_gen1.jsonl"
        self.gen = 1
        self.writer_model = writer_model
        self.device = device
        self.tier1b = tier1b
        self.commit_lock = threading.Lock()
        self.gpu_writer_lock = threading.Lock()
        self.roots: Dict[int, RootSnap] = {}
        self.wal_records: List[Dict[str, Any]] = []
        self.commit_seq = 0
        self.cas_retries = 0
        self.compaction_count = 0

    def _run_writer_update(self, h_prev_packed_cpu: Optional[torch.Tensor], q_packed_cpu: torch.Tensor) -> torch.Tensor:
        with self.gpu_writer_lock, torch.no_grad():
            q_u = unpack_state(q_packed_cpu.to(self.device), READER_LAYERS)
            if h_prev_packed_cpu is None:
                h_u = q_u
            else:
                h_prev_u = unpack_state(h_prev_packed_cpu.to(self.device), READER_LAYERS)
                h_u = self.writer_model.update(h_prev_u, q_u)
            h_p = pack_state(h_u.detach().cpu().float(), ENCODER_LAYERS).contiguous().pin_memory()
            return h_p

    def _replay_sessions(self, sessions: List[Tuple[int, torch.Tensor, bool]]) -> torch.Tensor:
        h_p: Optional[torch.Tensor] = None
        for _, q_p, alive in sessions:
            if not alive:
                continue
            h_p = self._run_writer_update(h_p, q_p)
        assert h_p is not None
        return h_p

    def _append_wal_fsync(self, rec: Dict[str, Any], q_packed_cpu: Optional[torch.Tensor] = None) -> None:
        if q_packed_cpu is not None:
            q_file = self.store_dir / f"delta_cseq{rec['cseq']:06d}.npy"
            np.save(str(q_file), q_packed_cpu.detach().cpu().float().numpy())
            rec = {
                **rec,
                "delta_file": q_file.name,
                "delta_file_sha256": file_sha256_full(q_file),
                "delta_tensor_sha256": tensor_sha256_full(q_packed_cpu),
            }
        raw = json.dumps(rec, sort_keys=True).encode("utf-8")
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        line = json.dumps({"crc32": crc, "rec": rec}, sort_keys=True) + "\n"
        with open(self.wal_path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self.wal_records.append(rec)

    def verify_and_export_independent_serial_wal_replay(self) -> Dict[str, Any]:
        """Independently read persisted WAL + checksummed delta .npy files from disk, replay every
        committed SEED/APPEND/PURGE through writer_model, verify full 64-hex SHA-256 match for every
        (uid, version), and persist version_replay_map.json on disk."""
        per_uid_sessions: Dict[int, List[Tuple[int, torch.Tensor, bool]]] = {}
        version_map: Dict[str, Dict[str, Any]] = {}
        n_recs = 0
        with open(self.wal_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                rec = obj["rec"]
                raw = json.dumps(rec, sort_keys=True).encode("utf-8")
                assert (zlib.crc32(raw) & 0xFFFFFFFF) == obj["crc32"], "WAL CRC32 mismatch"
                n_recs += 1
                uid = int(rec["uid"])
                ver = int(rec["ver"])
                op = rec["op"]
                if op in ("SEED", "APPEND"):
                    df = self.store_dir / rec["delta_file"]
                    assert file_sha256_full(df) == rec["delta_file_sha256"], f"Delta file SHA mismatch: {df}"
                    q_arr = np.load(str(df))
                    q_t = torch.from_numpy(q_arr)
                    assert tensor_sha256_full(q_t) == rec["delta_tensor_sha256"], "Delta tensor SHA mismatch"
                    per_uid_sessions.setdefault(uid, []).append((int(rec["sid"]), q_t, True))
                elif op == "PURGE":
                    del_sid = int(rec["delete_sid"])
                    per_uid_sessions[uid] = [
                        (sid, q, (al and sid != del_sid)) for sid, q, al in per_uid_sessions[uid]
                    ]
                else:
                    continue
                h_replayed = self._replay_sessions(per_uid_sessions[uid])
                sha_replayed = tensor_sha256_full(h_replayed)
                assert sha_replayed == rec["state_sha256"], f"Independent WAL replay SHA mismatch at {rec}"
                version_map[f"{uid}:{ver}"] = {
                    "uid": uid,
                    "version": ver,
                    "cseq": int(rec["cseq"]),
                    "op": op,
                    "recorded_state_sha256": rec["state_sha256"],
                    "replayed_state_sha256": sha_replayed,
                    "exact_match": (sha_replayed == rec["state_sha256"]),
                    "delta_file": rec.get("delta_file"),
                    "delta_file_sha256": rec.get("delta_file_sha256"),
                }

        for uid, snap in self.roots.items():
            entry = version_map[f"{uid}:{snap.version}"]
            assert entry["replayed_state_sha256"] == snap.state_sha256

        map_path = self.store_dir / "version_replay_map.json"
        map_path.write_text(json.dumps({
            "wal_file": self.wal_path.name,
            "wal_file_sha256": file_sha256_full(self.wal_path),
            "wal_records_verified": n_recs,
            "versions_verified": len(version_map),
            "passed": True,
            "version_map": version_map,
        }, indent=2), encoding="utf-8")

        return {
            "wal_file": str(self.wal_path.relative_to(OUT_DIR)),
            "wal_file_sha256": file_sha256_full(self.wal_path),
            "version_replay_map_file": str(map_path.relative_to(OUT_DIR)),
            "version_replay_map_sha256": file_sha256_full(map_path),
            "wal_records_verified": n_recs,
            "versions_verified": len(version_map),
            "passed": True,
            "version_map": version_map,
        }

    def seed_tenant(self, uid: int, q0_packed_cpu: torch.Tensor) -> RootSnap:
        h0 = self._run_writer_update(None, q0_packed_cpu)
        sha0 = tensor_sha256_full(h0)
        with self.commit_lock:
            self.commit_seq += 1
            snap = RootSnap(uid=uid, version=1, state_packed_cpu=h0, state_sha256=sha0, sessions=[(1, q0_packed_cpu, True)])
            self.roots[uid] = snap
            self._append_wal_fsync({
                "cseq": self.commit_seq, "op": "SEED", "uid": uid, "ver": 1, "sid": 1, "state_sha256": sha0,
            }, q_packed_cpu=q0_packed_cpu)
            return snap

    def pin_root(self, uid: int) -> RootSnap:
        with self.commit_lock:
            return self.roots[uid]

    def commit_append(
        self,
        uid: int,
        q_packed_cpu: torch.Tensor,
        op_id: str,
        pre_compute_barrier: Optional[threading.Barrier] = None,
        pre_commit_barrier: Optional[threading.Barrier] = None,
    ) -> Tuple[RootSnap, int]:
        retries = 0
        while True:
            with self.commit_lock:
                base = self.roots[uid]
                exp_ver = base.version
                base_h = base.state_packed_cpu
                base_sess = list(base.sessions)
            if pre_compute_barrier is not None and retries == 0:
                pre_compute_barrier.wait(timeout=BARRIER_TIMEOUT_S)

            new_h = self._run_writer_update(base_h, q_packed_cpu)
            new_sha = tensor_sha256_full(new_h)
            next_sid = (max(s[0] for s in base_sess) + 1) if base_sess else 1
            new_sess = base_sess + [(next_sid, q_packed_cpu, True)]

            if pre_commit_barrier is not None and retries == 0:
                pre_commit_barrier.wait(timeout=BARRIER_TIMEOUT_S)

            with self.commit_lock:
                cur = self.roots[uid]
                if cur.version != exp_ver:
                    retries += 1
                    self.cas_retries += 1
                    continue
                self.commit_seq += 1
                new_ver = exp_ver + 1
                snap = RootSnap(uid=uid, version=new_ver, state_packed_cpu=new_h, state_sha256=new_sha, sessions=new_sess)
                self._append_wal_fsync({
                    "cseq": self.commit_seq, "op": "APPEND", "op_id": op_id,
                    "uid": uid, "ver": new_ver, "sid": next_sid, "state_sha256": new_sha,
                }, q_packed_cpu=q_packed_cpu)
                self.roots[uid] = snap
                self.tier1b.invalidate_below(uid, new_ver)
                return snap, retries

    def commit_purge(
        self,
        uid: int,
        delete_sid: int,
        op_id: str,
        pre_compute_barrier: Optional[threading.Barrier] = None,
        pre_commit_barrier: Optional[threading.Barrier] = None,
    ) -> Tuple[RootSnap, int]:
        retries = 0
        while True:
            with self.commit_lock:
                base = self.roots[uid]
                exp_ver = base.version
                base_sess = list(base.sessions)
            if pre_compute_barrier is not None and retries == 0:
                pre_compute_barrier.wait(timeout=BARRIER_TIMEOUT_S)

            new_sess = [(sid, q, (alive and sid != delete_sid)) for sid, q, alive in base_sess]
            new_h = self._replay_sessions(new_sess)
            new_sha = tensor_sha256_full(new_h)

            if pre_commit_barrier is not None and retries == 0:
                pre_commit_barrier.wait(timeout=BARRIER_TIMEOUT_S)

            with self.commit_lock:
                cur = self.roots[uid]
                if cur.version != exp_ver:
                    retries += 1
                    self.cas_retries += 1
                    continue
                self.commit_seq += 1
                new_ver = exp_ver + 1
                snap = RootSnap(uid=uid, version=new_ver, state_packed_cpu=new_h, state_sha256=new_sha, sessions=new_sess)
                self._append_wal_fsync({
                    "cseq": self.commit_seq, "op": "PURGE", "op_id": op_id,
                    "uid": uid, "ver": new_ver, "delete_sid": delete_sid, "state_sha256": new_sha,
                })
                self.roots[uid] = snap
                self.tier1b.invalidate_below(uid, new_ver)
                return snap, retries

    def compact_wal_metadata_separate(self) -> Dict[str, Any]:
        """Explicit separate WAL metadata compaction (retains pre-compaction wal_gen1.jsonl as
        wal_gen1_archived.jsonl for audit; note this prototype compacts metadata JSONL only,
        distinct from base Protocol A full physical managed-file purge)."""
        with self.commit_lock:
            old_bytes = self.wal_path.stat().st_size if self.wal_path.exists() else 0
            self.gen += 1
            new_wal = self.store_dir / f"wal_gen{self.gen}.jsonl"
            live_recs = []
            for uid, snap in sorted(self.roots.items()):
                for sid, _, alive in snap.sessions:
                    if alive:
                        live_recs.append({
                            "cseq": self.commit_seq, "op": "COMPACTED_LIVE",
                            "uid": uid, "ver": snap.version, "sid": sid, "state_sha256": snap.state_sha256,
                        })
            with open(new_wal, "w", encoding="utf-8") as f:
                for rec in live_recs:
                    raw = json.dumps(rec, sort_keys=True).encode("utf-8")
                    crc = zlib.crc32(raw) & 0xFFFFFFFF
                    f.write(json.dumps({"crc32": crc, "rec": rec}, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
            archived = self.store_dir / f"wal_gen{self.gen - 1}_pre_compact_audit.jsonl"
            shutil.copy2(self.wal_path, archived)
            self.wal_path.unlink()
            self.wal_path = new_wal
            new_bytes = self.wal_path.stat().st_size
            self.compaction_count += 1
            return {
                "generation": self.gen,
                "old_wal_bytes": old_bytes,
                "new_wal_bytes": new_bytes,
                "live_records": len(live_recs),
                "scope": "metadata_jsonl_compaction_only_delta_sidecars_retained_for_audit",
            }


def decode_and_forward_qwen3_async(
    compiler,
    prompt_ids: torch.Tensor,
    state_packed_gpu: torch.Tensor,
    wait_event: Optional[torch.cuda.Event],
    infer_lock: threading.Lock,
    compute_stream: Optional[torch.cuda.Stream] = None,
    gpu_busy_cycles: int = 0,
) -> Tuple[torch.Tensor, torch.cuda.Event]:
    """Launch unpack + HyperLoRA decode + Qwen3-8B forward asynchronously on compute_stream,
    returning GPU logits tensor and a recorded done_ev WITHOUT synchronizing the host."""
    with infer_lock, torch.inference_mode():
        stream = compute_stream if compute_stream is not None else torch.cuda.current_stream()
        with torch.cuda.stream(stream):
            if wait_event is not None:
                stream.wait_event(wait_event)
            if gpu_busy_cycles > 0:
                torch.cuda._sleep(gpu_busy_cycles)
            state_unpacked = unpack_state(state_packed_gpu, READER_LAYERS)
            param = next(compiler.head.parameters())
            lora_private = compiler.head(state_unpacked.to(device=param.device, dtype=param.dtype))
            lora_bias = compiler.head.get_head_bias() if compiler.config.head.use_bias else None
            n_qs = torch.tensor([1], device=compiler.device)
            lora_combined = combine_lora(lora_private, n_qs, lora_bias=lora_bias)
            apply_lora(compiler.base_model, compiler.config.layer_indices, lora_combined, n_qs)
            out = compiler.base_model(input_ids=prompt_ids, use_cache=False)
            first_logits_gpu = out.logits[0, -1, :].detach().clone()
            if gpu_busy_cycles > 0:
                torch.cuda._sleep(gpu_busy_cycles)
            done_ev = torch.cuda.Event()
            done_ev.record(stream)
            return first_logits_gpu, done_ev


def decode_and_forward_qwen3_sync(
    compiler,
    prompt_ids: torch.Tensor,
    state_packed_gpu: torch.Tensor,
    wait_event: Optional[torch.cuda.Event],
    infer_lock: threading.Lock,
) -> Tuple[int, torch.Tensor, torch.cuda.Event]:
    logits_gpu, done_ev = decode_and_forward_qwen3_async(compiler, prompt_ids, state_packed_gpu, wait_event, infer_lock)
    done_ev.synchronize()
    first_logits = logits_gpu.cpu().float()
    top_tok = int(torch.argmax(first_logits).item())
    return top_tok, first_logits, done_ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Quick 1-seed 8-read smoke check")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    assert torch.cuda.is_available(), "H100 CUDA required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[R25 Tier-1B] Loading real pretrained Qwen3-8B + ModernBERT + MemDelta on {gpu_name} (smoke={args.smoke})...", flush=True)

    compiler_path = STAGE_DIR / "compiler" / "pytorch_model.bin"
    writer_path = STAGE_DIR / "ckpt" / "writer.safetensors"
    base_model_dir = STAGE_DIR / "qwen3-8b"
    ctx_encoder_dir = STAGE_DIR / "modernbert"

    compiler_sha = sha256_file(compiler_path)
    writer_model, _, _ = load_writer(writer_path, compiler_sha256=compiler_sha, device=device)
    writer_model.eval()
    compiler = CompilerModel.from_checkpoint(
        str(compiler_path),
        device=str(device),
        use_flash_attn=False,
        base_model_path=str(base_model_dir),
        ctx_encoder_path=str(ctx_encoder_dir),
    )
    tokenizer = compiler.get_tokenizer()
    infer_lock = threading.Lock()
    compute_stream = torch.cuda.Stream(device=device)

    session_texts = [
        f"[Session {i}] User prefers domain_{i} vegetarian cuisine, Rust systems programming, SBB trains, and dark-mode Neovim in city_{i}."
        for i in range(16)
    ]
    print("[R25 Tier-1B] Encoding 16 real sessions with pretrained ModernBERT+Perceiver...", flush=True)
    session_deltas: List[torch.Tensor] = []
    with torch.no_grad():
        for txt in session_texts:
            emb = compiler.encode_session(txt)
            q_p = pack_state(emb.detach().cpu().float(), ENCODER_LAYERS).contiguous().pin_memory()
            session_deltas.append(q_p)

    prompt_text = "Recommend a meal, travel option, and developer tool setup tailored to my preferences."
    prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)

    oracle_cache: Dict[str, Tuple[int, torch.Tensor]] = {}

    def get_oracle(state_packed_cpu: torch.Tensor, sha: str) -> Tuple[int, torch.Tensor]:
        if sha not in oracle_cache:
            gpu_t = state_packed_cpu.to(device)
            tok, logits, _ = decode_and_forward_qwen3_sync(compiler, prompt_ids, gpu_t, None, infer_lock)
            oracle_cache[sha] = (tok, logits)
        return oracle_cache[sha]

    stores_root = OUT_DIR / "tier1b_stores"
    if stores_root.exists():
        shutil.rmtree(stores_root)
    stores_root.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PART A: 6 Deterministic Adversarial Barrier/Race Tests (Persisted Trace)
    # =========================================================================
    print("\n[R25 Tier-1B] === Part A: 6 Adversarial Barrier/Race Tests ===", flush=True)
    part_a: Dict[str, Any] = {}
    part_a_events: List[Dict[str, Any]] = []

    tier1b = Tier1BResidentStateCache(k_slots=4, device=device)
    store = PretrainedMVCCStore(stores_root / "part_a_main", writer_model, device, tier1b)
    store.seed_tenant(0, session_deltas[0])

    # A1: Dual-Barrier Forced Late Stale Async H2D Fill
    b1_after_enqueue = threading.Barrier(2)
    b2_after_commit = threading.Barrier(2)
    a1_out: Dict[str, Any] = {}

    def a1_reader() -> None:
        s = store.pin_root(0)
        assert s.version == 1
        sid, gpu_view, fill_ev, published, _ = tier1b.async_fill_and_try_publish(
            s, store,
            after_h2d_enqueue_barrier=b1_after_enqueue,
            before_publish_barrier=b2_after_commit,
        )
        tok, logits, done_ev = decode_and_forward_qwen3_sync(compiler, prompt_ids, gpu_view, fill_ev, infer_lock)
        tier1b.unpin_slot(sid, done_ev)
        ora_tok, ora_logits = get_oracle(s.state_packed_cpu, s.state_sha256)
        a1_out["published"] = published
        a1_out["state_sha256"] = s.state_sha256
        a1_out["diff_vs_v1_oracle"] = float((logits - ora_logits).abs().max().item())
        a1_out["tok_match"] = (tok == ora_tok)
        a1_out["slot_id"] = sid

    def a1_writer() -> None:
        b1_after_enqueue.wait(timeout=BARRIER_TIMEOUT_S)
        snap_v2, _ = store.commit_append(0, session_deltas[1], op_id="a1_app")
        a1_out["writer_ver"] = snap_v2.version
        a1_out["writer_sha256"] = snap_v2.state_sha256
        b2_after_commit.wait(timeout=BARRIER_TIMEOUT_S)

    run_threads_checked([("a1_reader", a1_reader), ("a1_writer", a1_writer)])
    assert a1_out["published"] is False and tier1b.stale_fills_rejected >= 1
    assert a1_out["diff_vs_v1_oracle"] == 0.0 and a1_out["tok_match"] is True
    part_a["A1_forced_late_stale_h2d_fill_rejected"] = {
        "passed": True,
        "dual_barrier_enforced": True,
        "published_to_tier1b": a1_out["published"],
        "stale_fills_rejected": tier1b.stale_fills_rejected,
        "reader_v1_sha256": a1_out["state_sha256"],
        "writer_v2_sha256": a1_out["writer_sha256"],
        "diff_vs_v1_oracle": a1_out["diff_vs_v1_oracle"],
    }
    part_a_events.append({"test": "A1", **part_a["A1_forced_late_stale_h2d_fill_rejected"]})

    # A2: Concurrent APPEND during Pinned Resident Tier-1B Hit
    s2 = store.pin_root(0)
    assert s2.version == 2
    sid2, _, ev2, pub2, _ = tier1b.async_fill_and_try_publish(s2, store)
    assert pub2 is True
    ev2.synchronize()
    tier1b.unpin_slot(sid2, ev2)

    b2_pin = threading.Barrier(2)
    b2_done = threading.Barrier(2)
    a2_out: Dict[str, Any] = {}

    def a2_reader() -> None:
        s = store.pin_root(0)
        hit = tier1b.try_pin_hit(0, s.version, s.state_sha256)
        assert hit is not None
        sid, gpu_view, r_ev = hit
        b2_pin.wait(timeout=BARRIER_TIMEOUT_S)
        b2_done.wait(timeout=BARRIER_TIMEOUT_S)
        tok, logits, done_ev = decode_and_forward_qwen3_sync(compiler, prompt_ids, gpu_view, r_ev, infer_lock)
        tier1b.unpin_slot(sid, done_ev)
        ora_tok, ora_logits = get_oracle(s.state_packed_cpu, s.state_sha256)
        a2_out["pinned_ver"] = s.version
        a2_out["pinned_sha256"] = s.state_sha256
        a2_out["diff_vs_v2_oracle"] = float((logits - ora_logits).abs().max().item())
        a2_out["tok_match"] = (tok == ora_tok)

    def a2_writer() -> None:
        b2_pin.wait(timeout=BARRIER_TIMEOUT_S)
        s3, _ = store.commit_append(0, session_deltas[2], op_id="a2_app")
        a2_out["writer_ver"] = s3.version
        b2_done.wait(timeout=BARRIER_TIMEOUT_S)

    run_threads_checked([("a2_reader", a2_reader), ("a2_writer", a2_writer)])
    assert a2_out["diff_vs_v2_oracle"] == 0.0 and a2_out["tok_match"] is True and tier1b.active_pins() == 0
    part_a["A2_concurrent_append_during_pinned_tier1b_hit"] = {
        "passed": True,
        "pinned_ver": a2_out["pinned_ver"],
        "writer_ver": a2_out["writer_ver"],
        "diff_vs_v2_oracle": a2_out["diff_vs_v2_oracle"],
        "active_pins_after": tier1b.active_pins(),
    }
    part_a_events.append({"test": "A2", **part_a["A2_concurrent_append_during_pinned_tier1b_hit"]})

    # A3: Concurrent PURGE during Pinned Tier-1B Hit + Separate Metadata Compaction
    s3 = store.pin_root(0)
    sid3, _, ev3, pub3, _ = tier1b.async_fill_and_try_publish(s3, store)
    assert pub3 is True
    ev3.synchronize()
    tier1b.unpin_slot(sid3, ev3)

    b3_pin = threading.Barrier(2)
    b3_done = threading.Barrier(2)
    a3_out: Dict[str, Any] = {}

    def a3_reader() -> None:
        s = store.pin_root(0)
        hit = tier1b.try_pin_hit(0, s.version, s.state_sha256)
        assert hit is not None
        sid, gpu_view, r_ev = hit
        b3_pin.wait(timeout=BARRIER_TIMEOUT_S)
        b3_done.wait(timeout=BARRIER_TIMEOUT_S)
        tok, logits, done_ev = decode_and_forward_qwen3_sync(compiler, prompt_ids, gpu_view, r_ev, infer_lock)
        tier1b.unpin_slot(sid, done_ev)
        ora_tok, ora_logits = get_oracle(s.state_packed_cpu, s.state_sha256)
        a3_out["v3_diff"] = float((logits - ora_logits).abs().max().item())

    def a3_writer() -> None:
        b3_pin.wait(timeout=BARRIER_TIMEOUT_S)
        s4, _ = store.commit_purge(0, delete_sid=2, op_id="a3_purge")
        a3_out["post_purge_ver"] = s4.version
        a3_out["wal_bytes_after_logical_purge"] = store.wal_path.stat().st_size
        b3_done.wait(timeout=BARRIER_TIMEOUT_S)

    run_threads_checked([("a3_reader", a3_reader), ("a3_writer", a3_writer)])
    s4 = store.pin_root(0)
    sid4, g4, ev4, _, _ = tier1b.async_fill_and_try_publish(s4, store)
    tok4, logits4, dev4 = decode_and_forward_qwen3_sync(compiler, prompt_ids, g4, ev4, infer_lock)
    tier1b.unpin_slot(sid4, dev4)
    ora4_tok, ora4_logits = get_oracle(s4.state_packed_cpu, s4.state_sha256)
    v4_diff = float((logits4 - ora4_logits).abs().max().item())
    # Independently verify Part A WAL BEFORE metadata compaction!
    part_a_wal_pre_compact = store.verify_and_export_independent_serial_wal_replay()
    comp_info = store.compact_wal_metadata_separate()
    assert a3_out["v3_diff"] == 0.0 and v4_diff == 0.0 and tok4 == ora4_tok
    assert comp_info["new_wal_bytes"] < comp_info["old_wal_bytes"]
    part_a["A3_concurrent_purge_during_pinned_hit_and_separate_compaction"] = {
        "passed": True,
        "v3_pinned_diff": a3_out["v3_diff"],
        "v4_post_purge_diff": v4_diff,
        "pre_compact_wal_versions_verified": part_a_wal_pre_compact["versions_verified"],
        "compaction": comp_info,
    }
    part_a_events.append({"test": "A3", **part_a["A3_concurrent_purge_during_pinned_hit_and_separate_compaction"]})

    # A4: Multi-Writer Same-Tenant OCC Conflict + Tier-1B Invalidation
    b4_pre = threading.Barrier(2)
    b4_com = threading.Barrier(2)
    a4_retries = [0, 0]

    def a4_w0() -> None:
        _, r = store.commit_append(0, session_deltas[3], op_id="a4_w0", pre_compute_barrier=b4_pre, pre_commit_barrier=b4_com)
        a4_retries[0] = r

    def a4_w1() -> None:
        _, r = store.commit_append(0, session_deltas[4], op_id="a4_w1", pre_compute_barrier=b4_pre, pre_commit_barrier=b4_com)
        a4_retries[1] = r

    run_threads_checked([("a4_w0", a4_w0), ("a4_w1", a4_w1)])
    assert sum(a4_retries) >= 1 and store.pin_root(0).version == 6
    part_a["A4_multiwriter_occ_conflict_and_invalidation"] = {
        "passed": True,
        "final_version": store.pin_root(0).version,
        "retries": a4_retries,
    }
    part_a_events.append({"test": "A4", **part_a["A4_multiwriter_occ_conflict_and_invalidation"]})

    # A5: REAL Pending-CUDA-Event Cross-Tenant Slot Eviction & Reuse (K_slots=1 direct pending
    # reuse across 4 tenants, so step t+1 allocates the JUST-unpinned slot BEFORE any next-step
    # apply_lora host sync, guaranteeing done_ev is genuinely pending on compute_stream when
    # copy_stream.wait_event(done_ev) gates the H2D overwrite!)
    small_t1b = Tier1BResidentStateCache(k_slots=1, device=device)
    small_store = PretrainedMVCCStore(stores_root / "part_a_k1_pending", writer_model, device, small_t1b)
    for u in range(4):
        small_store.seed_tenant(u, session_deltas[u])

    in_flight: List[Tuple[int, RootSnap, torch.Tensor, torch.cuda.Event]] = []
    for step in range(16):
        u = step % 4
        s = small_store.pin_root(u)
        hit = small_t1b.try_pin_hit(u, s.version, s.state_sha256)
        if hit is not None:
            sid, gview, ev = hit
            was_pending = False
        else:
            sid, gview, ev, _, was_pending = small_t1b.async_fill_and_try_publish(s, small_store)
        logits_gpu, done_ev = decode_and_forward_qwen3_async(
            compiler, prompt_ids, gview, ev, infer_lock,
            compute_stream=compute_stream, gpu_busy_cycles=120_000_000,
        )
        # Unpin IMMEDIATELY without host synchronize() so done_ev is genuinely pending on GPU!
        pending_at_unpin = (not done_ev.query())
        small_t1b.unpin_slot(sid, done_ev)
        in_flight.append((step, s, logits_gpu, done_ev))
        part_a_events.append({
            "test": "A5_step",
            "step": step,
            "uid": u,
            "slot_id": sid,
            "pending_at_unpin": pending_at_unpin,
            "reused_slot_with_pending_event": was_pending,
        })

    # Now drain and check EVERY in-flight GPU output against independent oracle!
    a5_max_diff = 0.0
    for step, s, logits_gpu, done_ev in in_flight:
        done_ev.synchronize()
        logits_cpu = logits_gpu.cpu().float()
        tok = int(torch.argmax(logits_cpu).item())
        ora_tok, ora_logits = get_oracle(s.state_packed_cpu, s.state_sha256)
        d = float((logits_cpu - ora_logits).abs().max().item())
        a5_max_diff = max(a5_max_diff, d)
        assert tok == ora_tok and d == 0.0, f"A5 mismatch at step {step}: diff={d}"

    assert small_t1b.slot_reuses_event_waited >= 10
    assert small_t1b.slot_reuses_pending_event_observed >= 1, (
        f"Expected >=1 genuinely pending CUDA event at slot reuse, got {small_t1b.slot_reuses_pending_event_observed}"
    )
    a5_wal_check = small_store.verify_and_export_independent_serial_wal_replay()
    part_a["A5_pending_cuda_event_cross_tenant_slot_reuse_k1"] = {
        "passed": True,
        "k_slots": 1,
        "slot_reuses_event_waited": small_t1b.slot_reuses_event_waited,
        "slot_reuses_pending_event_observed": small_t1b.slot_reuses_pending_event_observed,
        "max_logit_diff": a5_max_diff,
        "active_pins_after": small_t1b.active_pins(),
        "wal_versions_verified": a5_wal_check["versions_verified"],
    }
    part_a_events.append({"test": "A5_summary", **part_a["A5_pending_cuda_event_cross_tenant_slot_reuse_k1"]})

    # A6: Post-Reject Immediate Re-Fetch Serves Latest Oracle
    s_cur = store.pin_root(0)
    assert s_cur.version == 6
    sid6, g6, ev6, pub6, _ = tier1b.async_fill_and_try_publish(s_cur, store)
    tok6, logits6, dev6 = decode_and_forward_qwen3_sync(compiler, prompt_ids, g6, ev6, infer_lock)
    tier1b.unpin_slot(sid6, dev6)
    ora6_tok, ora6_logits = get_oracle(s_cur.state_packed_cpu, s_cur.state_sha256)
    diff6 = float((logits6 - ora6_logits).abs().max().item())
    assert pub6 is True and diff6 == 0.0 and tok6 == ora6_tok
    part_a["A6_post_reject_refetch_oracle_exact"] = {
        "passed": True,
        "version": s_cur.version,
        "state_sha256": s_cur.state_sha256,
        "diff_vs_oracle": diff6,
    }
    part_a_events.append({"test": "A6", **part_a["A6_post_reject_refetch_oracle_exact"]})

    part_a_trace_path = OUT_DIR / "r25_tier1b_part_a_trace.jsonl"
    with part_a_trace_path.open("w", encoding="utf-8") as f:
        for ev in part_a_events:
            f.write(json.dumps(ev, sort_keys=True) + "\n")

    print(
        f"  Part A: ALL 6/6 adversarial tests PASSED! "
        f"(A5 pending_events_at_reuse={small_t1b.slot_reuses_pending_event_observed}/{small_t1b.slot_reuses_event_waited})",
        flush=True,
    )

    # =========================================================================
    # PART B: 3-Seed Sustained Single-Reader + 2-Writer Pretrained Prototype
    # =========================================================================
    print("\n[R25 Tier-1B] === Part B: Sustained Single-Reader + 2-Writer Pretrained Prototype ===", flush=True)
    seeds = [101] if args.smoke else [101, 202, 303]
    n_tenants = 8
    n_reads_per_seed = 8 if args.smoke else 120
    n_ops_per_writer = 2 if args.smoke else 12
    k_slots = 4
    per_req_jsonl = OUT_DIR / "r25_tier1b_per_request.jsonl"
    per_seed_summaries: List[Dict[str, Any]] = []

    with per_req_jsonl.open("w", encoding="utf-8") as jf:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            seed_dir = stores_root / f"seed_{seed}"
            t1b = Tier1BResidentStateCache(k_slots=k_slots, device=device)
            st = PretrainedMVCCStore(seed_dir, writer_model, device, t1b)
            for u in range(n_tenants):
                st.seed_tenant(u, session_deltas[u % len(session_deltas)])

            stop_writers = threading.Event()
            writer_commits = [0, 0]

            def writer_worker(wid: int) -> None:
                wrng = np.random.default_rng(seed * 10 + wid)
                for op_i in range(n_ops_per_writer):
                    if stop_writers.is_set():
                        break
                    u = int(wrng.integers(0, n_tenants))
                    cur = st.pin_root(u)
                    alive_sids = [sid for sid, _, al in cur.sessions if al]
                    if len(alive_sids) >= 3 and (op_i % 3 == 2):
                        st.commit_purge(u, delete_sid=alive_sids[1], op_id=f"s{seed}_w{wid}_p{op_i}")
                    else:
                        q = session_deltas[int(wrng.integers(0, len(session_deltas)))]
                        st.commit_append(u, q, op_id=f"s{seed}_w{wid}_a{op_i}")
                    writer_commits[wid] += 1
                    time.sleep(0.015)

            # Zipf-skewed tenant IDs over 8 tenants
            weights = np.array([1.0 / ((i + 1) ** 1.1) for i in range(n_tenants)], dtype=np.float64)
            weights /= weights.sum()
            req_uids = [int(rng.choice(n_tenants, p=weights)) for _ in range(n_reads_per_seed)]

            read_records_seed: List[Dict[str, Any]] = []
            lat_all: List[float] = []
            lat_hit: List[float] = []
            lat_miss: List[float] = []

            def reader_worker() -> None:
                for r_idx, u in enumerate(req_uids):
                    t_r0 = time.perf_counter()
                    snap = st.pin_root(u)
                    hit = t1b.try_pin_hit(u, snap.version, snap.state_sha256)
                    if hit is not None:
                        sid, gview, ev = hit
                        path = "tier1b_hit"
                        published = True
                    else:
                        sid, gview, ev, published, _ = t1b.async_fill_and_try_publish(snap, st)
                        path = "async_h2d_fill"
                    tok, logits, done_ev = decode_and_forward_qwen3_sync(compiler, prompt_ids, gview, ev, infer_lock)
                    t_r1 = time.perf_counter()
                    t1b.unpin_slot(sid, done_ev)
                    lat_ms = (t_r1 - t_r0) * 1000.0
                    lat_all.append(lat_ms)
                    (lat_hit if path == "tier1b_hit" else lat_miss).append(lat_ms)

                    ora_tok, ora_logits = get_oracle(snap.state_packed_cpu, snap.state_sha256)
                    diff = float((logits - ora_logits).abs().max().item())
                    assert tok == ora_tok and diff == 0.0, f"Seed {seed} req {r_idx} mismatch: diff={diff}"
                    read_records_seed.append({
                        "seed": seed,
                        "req_idx": r_idx,
                        "uid": u,
                        "version": snap.version,
                        "state_sha256": snap.state_sha256,
                        "path": path,
                        "published": published,
                        "lat_ms": round(lat_ms, 4),
                        "tok": tok,
                        "ora_tok": ora_tok,
                        "max_logit_diff": diff,
                        "oracle_exact": (tok == ora_tok and diff == 0.0),
                    })

            run_threads_checked([
                ("writer_0", lambda: writer_worker(0)),
                ("writer_1", lambda: writer_worker(1)),
                ("reader", reader_worker),
            ])
            stop_writers.set()

            # Independently replay persisted WAL + checksummed delta .npy files from disk!
            wal_replay = st.verify_and_export_independent_serial_wal_replay()
            vmap = wal_replay["version_map"]

            # Join EVERY single read record against the independently replayed WAL version map!
            joined_exact = 0
            for rec in read_records_seed:
                vkey = f"{rec['uid']}:{rec['version']}"
                assert vkey in vmap, f"Read {vkey} missing from independent WAL replay map!"
                replayed_sha = vmap[vkey]["replayed_state_sha256"]
                assert rec["state_sha256"] == replayed_sha, (
                    f"Read SHA mismatch vs independent WAL replay at {vkey}"
                )
                rec["replayed_wal_sha256"] = replayed_sha
                rec["wal_replay_joined_exact"] = True
                joined_exact += 1
                jf.write(json.dumps(rec, sort_keys=True) + "\n")

            p50 = float(np.percentile(lat_all, 50, method="linear"))
            p99 = float(np.percentile(lat_all, 99, method="linear"))
            seed_sum = {
                "seed": seed,
                "store_dir": str(seed_dir.relative_to(OUT_DIR)),
                "n_reads": len(read_records_seed),
                "oracle_exact": sum(1 for r in read_records_seed if r["oracle_exact"]),
                "wal_replay_joined_exact": joined_exact,
                "max_logit_diff": max(r["max_logit_diff"] for r in read_records_seed),
                "independent_wal_replay_oracle": {
                    k: v for k, v in wal_replay.items() if k != "version_map"
                },
                "tier1b_hits": t1b.hits,
                "tier1b_misses": t1b.misses,
                "hit_rate_pct": round(100.0 * t1b.hits / max(1, t1b.hits + t1b.misses), 2),
                "stale_fills_rejected": t1b.stale_fills_rejected,
                "invalidated_slots": t1b.invalidated_slots,
                "slot_reuses_event_waited": t1b.slot_reuses_event_waited,
                "writer_commits": sum(writer_commits),
                "writer_cas_retries": st.cas_retries,
                "active_pins_after_drain": t1b.active_pins(),
                "p50_ms": round(p50, 4),
                "p99_ms": round(p99, 4),
                "mean_hit_ms": round(statistics.mean(lat_hit), 4) if lat_hit else 0.0,
                "mean_miss_ms": round(statistics.mean(lat_miss), 4) if lat_miss else 0.0,
            }
            per_seed_summaries.append(seed_sum)
            print(
                f"  Seed {seed}: {seed_sum['oracle_exact']}/{seed_sum['n_reads']} exact, "
                f"WAL joined {joined_exact}/{seed_sum['n_reads']} ({wal_replay['versions_verified']} versions), "
                f"hit={seed_sum['hit_rate_pct']}%, commits={seed_sum['writer_commits']} "
                f"(retries={seed_sum['writer_cas_retries']}), P50={p50:.2f}ms, P99={p99:.2f}ms",
                flush=True,
            )

    out_json = OUT_DIR / "r25_gpu_tier1b_durable_replay.json"
    summary = {
        "run_id": "r25_gpu_tier1b_durable_replay",
        "smoke": args.smoke,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_clock_sec": round(time.perf_counter() - t0_all, 3),
        "environment": {
            "gpu_name": gpu_name,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
        },
        "scope_note": (
            "Integrated pretrained Qwen3-8B (8.19B BF16) + ModernBERT-base (149M) + MemDelta "
            "(HyperLoRA 609M + DeltaWriter 890K) single-reader + 2-writer serialized-inference "
            "one-token decode PyTorch+CUDA-stream prototype (not vLLM continuous batching or "
            "multi-reader). Retains full 64-hex SHA-256 digests, persisted CRC32 WALs, checksummed "
            "delta .npy sidecars, and independently joined (uid, version) -> replayed_state_sha256 maps."
        ),
        "provenance": {
            "script": Path(__file__).name,
            "script_sha256": file_sha256_full(Path(__file__)),
            "per_request_jsonl": per_req_jsonl.name,
            "per_request_jsonl_sha256": file_sha256_full(per_req_jsonl),
            "part_a_trace_jsonl": part_a_trace_path.name,
            "part_a_trace_jsonl_sha256": file_sha256_full(part_a_trace_path),
            "compiler_sha256": compiler_sha,
        },
        "part_a_adversarial_barriers": part_a,
        "part_b_sustained_3seed": {
            "total_reads": sum(s["n_reads"] for s in per_seed_summaries),
            "total_oracle_exact": sum(s["oracle_exact"] for s in per_seed_summaries),
            "total_wal_replay_joined_exact": sum(s["wal_replay_joined_exact"] for s in per_seed_summaries),
            "total_wal_versions_verified": sum(
                s["independent_wal_replay_oracle"]["versions_verified"] for s in per_seed_summaries
            ),
            "max_logit_diff": max(s["max_logit_diff"] for s in per_seed_summaries),
            "total_stale_fills_rejected_sustained": sum(s["stale_fills_rejected"] for s in per_seed_summaries),
            "total_writer_commits": sum(s["writer_commits"] for s in per_seed_summaries),
            "total_writer_cas_retries": sum(s["writer_cas_retries"] for s in per_seed_summaries),
            "p50_ms": mean_ci95_df2([s["p50_ms"] for s in per_seed_summaries]),
            "p99_ms": mean_ci95_df2([s["p99_ms"] for s in per_seed_summaries]),
            "mean_hit_ms": mean_ci95_df2([s["mean_hit_ms"] for s in per_seed_summaries]),
            "mean_miss_ms": mean_ci95_df2([s["mean_miss_ms"] for s in per_seed_summaries]),
            "per_seed": per_seed_summaries,
        },
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[R25 Tier-1B] DONE in {summary['wall_clock_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
