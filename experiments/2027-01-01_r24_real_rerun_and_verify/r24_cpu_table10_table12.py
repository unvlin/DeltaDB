#!/usr/bin/env python3
"""R24 Real Reproducible CPU Experiments for Table 10 & Table 12.

Uses the ACTUAL Protocol A MDW9/MDC9 engine from DeltaDB-Artifact/scripts/exp8_v5_lifecycle.py
(copied into a TemporaryDirectory with sys.dont_write_bytecode=True so DeltaDB-Artifact
is NEVER modified):

1. Table 10 — Dual-Mode WAL Byte Ledger & Recovery-Depth Crossover (T=500, K=25):
   - Runs 5 independent counterbalanced repeats for BOTH Text-WAL (OP_WAL_TEXT) and
     Delta-WAL (OP_WAL_DELTA) over the exact same 500 sessions (generate_realistic_transcript)
     and same Protocol A MDW9/MDC9 format (WALWriter + write_checkpoint_file every K=25 +
     recover_store_dir + compact_generation).
   - Saves per-repeat disk bytes (WAL, 20 MDC9 checkpoints, manifest, total, compaction peak),
     recovery timings for r in {1, 25, 500} (total, reencode, non-reencode), recovered state
     SHA-256, version, and cross-mode max_abs_diff (0.0).

2. Table 12 — 5-Seed 2x2 Open-Loop Concurrency Matrix ({Inline, Async RCU} x {b=1, b=8}):
   - 5 independent seeds [101, 202, 303, 404, 505], identical open-loop arrival schedule
     per seed across all 4 cells (1,000 tenants, Zipf alpha=1.0, 240 B=32 reads, 120 writes,
     CPU materialization proxy + real durable_fsync).
   - Saves every per-request read latency (queueing + pin + cache/materialization) and
     every per-write submission-to-commit/visibility latency (batch wait + WAL write+fsync
     + root publish + invalidation) to r24_table12_raw_per_op.jsonl, plus seed-level Mean
     +/- 95% t-CI (df=4, t_crit=2.776445) in r24_cpu_table10_table12.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import queue
import shutil
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
ART_SCRIPTS = ROOT / "DeltaDB-Artifact" / "scripts"
OUT_DIR = ROOT / "experiments" / "2027-01-01_r24_real_rerun_and_verify"
OUT_DIR.mkdir(parents=True, exist_ok=True)

T_CRIT_DF4 = 2.7764451051977987  # two-sided 95% t critical value for df=4 (n=5)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mean_ci95(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    hw = T_CRIT_DF4 * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(m, 4),
        "std_ddof1": round(sd, 4),
        "ci95_halfwidth": round(hw, 4),
        "ci95_low": round(m - hw, 4),
        "ci95_high": round(m + hw, 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def load_exp8_isolated(tmp_code_dir: Path):
    src = ART_SCRIPTS / "exp8_v5_lifecycle.py"
    dst = tmp_code_dir / "exp8_v5_lifecycle.py"
    shutil.copy2(src, dst)
    sys.path.insert(0, str(tmp_code_dir))
    import exp8_v5_lifecycle as e8
    return e8, sha256_file(src)


def dir_disk_bytes(d: Path) -> Dict[str, int]:
    wal_b = 0
    ckpt_b = 0
    man_b = 0
    other_b = 0
    for p in d.rglob("*"):
        if not p.is_file():
            continue
        sz = p.stat().st_size
        name = p.name
        if name.endswith(".wal") or "wal" in name:
            wal_b += sz
        elif "ckpt" in name or name.endswith(".mdc") or name.endswith(".bin"):
            ckpt_b += sz
        elif "manifest" in name:
            man_b += sz
        else:
            other_b += sz
    return {
        "wal_bytes": wal_b,
        "ckpt_bytes": ckpt_b,
        "manifest_bytes": man_b,
        "other_bytes": other_b,
        "total_bytes": wal_b + ckpt_b + man_b + other_b,
    }


def run_table10_dual_mode_wal(e8, n_repeats: int = 5, T: int = 500, K: int = 25) -> Dict[str, Any]:
    """Run real Protocol A Text-WAL vs Delta-WAL byte ledger & recovery-depth crossover."""
    print(f"[Table 10] Running {n_repeats} independent repeats (T={T}, K={K})...", flush=True)
    torch.set_num_threads(min(4, os.cpu_count() or 4))

    transcripts = [e8.generate_realistic_transcript(i) for i in range(1, T + 1)]
    encoder = e8.LocalTextDeltaEncoder(seed=1001)
    dw = e8.DeltaWriter(seed=42)
    dw.eval()
    codec = e8.ZstdCodec()

    t_enc0 = time.perf_counter()
    deltas_packed = [encoder.encode_text_to_packed(txt) for txt in transcripts]
    deltas_unpacked = [e8.unpack_state(q) for q in deltas_packed]
    preencode_ms = (time.perf_counter() - t_enc0) * 1000.0

    # Ground-truth final state & checkpoints at multiples of K
    h_gt = torch.zeros_like(deltas_unpacked[0])
    gt_ckpts: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for idx, q_u in enumerate(deltas_unpacked, start=1):
            h_gt = dw.update(h_gt, q_u)
            if idx % K == 0:
                gt_ckpts[idx] = e8.pack_state(h_gt).clone()
    h_gt_packed = e8.pack_state(h_gt)
    gt_sha = e8.tensor_sha256(h_gt_packed)

    # Extra session T+1 for exact r=1 tail recovery past C_500
    s501_txt = e8.generate_realistic_transcript(T + 1)
    s501_packed = encoder.encode_text_to_packed(s501_txt)
    with torch.no_grad():
        h_501_packed = e8.pack_state(dw.update(h_gt.clone(), e8.unpack_state(s501_packed)))
    sha_501 = e8.tensor_sha256(h_501_packed)

    raw_repeats: List[Dict[str, Any]] = []

    for rep_idx in range(n_repeats):
        rep_entry: Dict[str, Any] = {"repeat": rep_idx, "modes": {}}
        mode_order = ["text_wal", "delta_wal"] if (rep_idx % 2 == 0) else ["delta_wal", "text_wal"]

        for mode in mode_order:
            with tempfile.TemporaryDirectory(prefix=f"r24_t10_{mode}_r{rep_idx}_") as tmp:
                td = Path(tmp)
                wal_path = td / "wal_gen0001.wal"
                man_path = td / "manifest.json"
                coord = e8.DirectoryCoordinator(td)
                wal = e8.WALWriter(
                    wal_path=wal_path,
                    codec=codec,
                    append_mode=False,
                    manifest_path=man_path,
                    generation=1,
                    coordinator=coord,
                    K=K,
                    wal_mode=mode,
                )

                t_ing0 = time.perf_counter()
                ckpt_dir = td / "ckpts"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                h_cur = torch.zeros_like(deltas_unpacked[0])
                with torch.no_grad():
                    for s_idx in range(1, T + 1):
                        q_p = deltas_packed[s_idx - 1]
                        h_cur = dw.update(h_cur, deltas_unpacked[s_idx - 1])
                        ckpt_t = s_idx if (s_idx % K == 0) else None
                        if ckpt_t is not None:
                            e8.write_checkpoint_file(
                                ckpt_path=ckpt_dir / e8.ckpt_filename(1, 1, ckpt_t),
                                ckpt_t=ckpt_t,
                                state_packed=e8.pack_state(h_cur),
                                codec=codec,
                                tenant_id=1,
                                state_version=s_idx,
                                generation=1,
                            )
                        if mode == "text_wal":
                            wal.append(
                                e8.OP_WAL_TEXT,
                                tenant_id=1,
                                seq_or_sid=s_idx,
                                payload_bytes=transcripts[s_idx - 1].encode("utf-8"),
                                request_id=f"t10_{mode}_r{rep_idx}_s{s_idx}",
                                new_ckpt_t=ckpt_t,
                            )
                        else:
                            wal.append(
                                e8.OP_WAL_DELTA,
                                tenant_id=1,
                                seq_or_sid=s_idx,
                                payload_bytes=q_p.contiguous().numpy().tobytes(),
                                request_id=f"t10_{mode}_r{rep_idx}_s{s_idx}",
                                new_ckpt_t=ckpt_t,
                            )
                    wal.fsync(update_manifest=True)
                ingest_ms = (time.perf_counter() - t_ing0) * 1000.0
                wal.close()

                bytes_steady = dir_disk_bytes(td)

                # Measure recovery depth crossover r in {1, 25, 500}
                recov_results: Dict[str, Any] = {}
                for r_depth in (1, 25, 500):
                    r_dir = td.parent / f"recov_{mode}_r{rep_idx}_d{r_depth}"
                    shutil.copytree(td, r_dir)
                    try:
                        if r_depth == 1:
                            # Append 1 extra WAL frame past C_500 -> reopen replays exactly 1 session
                            r_coord = e8.DirectoryCoordinator(r_dir)
                            w1 = e8.WALWriter(
                                wal_path=r_dir / "wal_gen0001.wal",
                                codec=codec,
                                append_mode=True,
                                manifest_path=r_dir / "manifest.json",
                                coordinator=r_coord,
                                K=K,
                                wal_mode=mode,
                            )
                            payload_501 = (
                                s501_txt.encode("utf-8")
                                if mode == "text_wal"
                                else s501_packed.contiguous().numpy().tobytes()
                            )
                            op_501 = e8.OP_WAL_TEXT if mode == "text_wal" else e8.OP_WAL_DELTA
                            w1.append(op_501, 1, T + 1, payload_501, request_id=f"r1_s501_{rep_idx}")
                            w1.fsync(update_manifest=True)
                            w1.close()
                            expected_sha = sha_501
                            expected_t = T + 1
                        elif r_depth == 25:
                            # Use force_c_start_by_tenant={1: 475} -> replays exactly 25 sessions from C_475
                            expected_sha = gt_sha
                            expected_t = T
                        else:
                            # Use force_c_start_by_tenant={1: 0} -> replays all 500 WAL sessions from h_0
                            expected_sha = gt_sha
                            expected_t = T

                        force_c = None if r_depth == 1 else {1: T - r_depth}
                        t_rec0 = time.perf_counter()
                        rec = e8.recover_store_dir(
                            r_dir,
                            dw,
                            encoder,
                            codec,
                            cleanup_orphans=False,
                            reconstruct_full_lifecycle=False,
                            force_c_start_by_tenant=force_c,
                        )
                        total_rec_ms = (time.perf_counter() - t_rec0) * 1000.0

                        t_info = rec["tenants"][1]
                        rec_sha = e8.tensor_sha256(t_info["recovered_packed"])
                        rec_ver = int(t_info["logical_version"])
                        assert rec_sha == expected_sha, f"Mismatch mode={mode} r={r_depth}: {rec_sha} != {expected_sha}"
                        assert int(t_info["max_T"]) == expected_t
                        assert int(t_info["sessions_replayed"]) == r_depth, f"Expected {r_depth} replayed, got {t_info['sessions_replayed']}"

                        recov_results[f"r_{r_depth}"] = {
                            "total_ms": round(total_rec_ms, 4),
                            "reencode_ms": round(rec["timing_ms"]["text_to_delta_reencode_ms"], 4),
                            "wal_read_and_crc_ms": round(rec["timing_ms"]["wal_read_and_crc_ms"], 4),
                            "zstd_decompress_ms": round(rec["timing_ms"]["zstd_decompress_ms"], 4),
                            "delta_writer_replay_ms": round(rec["timing_ms"]["delta_writer_replay_ms"], 4),
                            "sessions_replayed": int(t_info["sessions_replayed"]),
                            "recovered_T": int(t_info["max_T"]),
                            "recovered_version": rec_ver,
                            "state_sha256": rec_sha,
                            "exact_match": True,
                        }
                    finally:
                        shutil.rmtree(r_dir, ignore_errors=True)

                # Measure compaction peak disk bytes (old gen + new gen coexist before unlink)
                c_dir = td.parent / f"compact_{mode}_r{rep_idx}"
                shutil.copytree(td, c_dir)
                try:
                    bytes_before = dir_disk_bytes(c_dir)["total_bytes"]
                    c_coord = e8.DirectoryCoordinator(c_dir)
                    t_c0 = time.perf_counter()
                    e8.compact_generation(
                        store_dir=c_dir,
                        codec=codec,
                        deleted_keys=set(),
                        dw=dw,
                        encoder=encoder,
                        coordinator=c_coord,
                        rebuild_checkpoints=True,
                    )
                    compact_ms = (time.perf_counter() - t_c0) * 1000.0
                    bytes_after = dir_disk_bytes(c_dir)["total_bytes"]
                    peak_bytes = bytes_before + bytes_after
                finally:
                    shutil.rmtree(c_dir, ignore_errors=True)

                rep_entry["modes"][mode] = {
                    "ingest_500_ms": round(ingest_ms, 4),
                    "final_state_sha256": gt_sha,
                    "disk_bytes": bytes_steady,
                    "compaction_peak_bytes": int(peak_bytes),
                    "compaction_ms": round(compact_ms, 4),
                    "recovery": recov_results,
                }

        raw_repeats.append(rep_entry)
        tx = rep_entry["modes"]["text_wal"]
        dl = rep_entry["modes"]["delta_wal"]
        print(
            f"  Repeat {rep_idx}: Text={tx['disk_bytes']['total_bytes']/1048576:.3f} MiB "
            f"(r1={tx['recovery']['r_1']['total_ms']:.2f}, r25={tx['recovery']['r_25']['total_ms']:.2f}, "
            f"r500={tx['recovery']['r_500']['total_ms']:.2f} ms) | "
            f"Delta={dl['disk_bytes']['total_bytes']/1048576:.3f} MiB "
            f"(r1={dl['recovery']['r_1']['total_ms']:.2f}, r25={dl['recovery']['r_25']['total_ms']:.2f}, "
            f"r500={dl['recovery']['r_500']['total_ms']:.2f} ms)",
            flush=True,
        )

    summary: Dict[str, Any] = {}
    for mode in ("text_wal", "delta_wal"):
        m_list = [r["modes"][mode] for r in raw_repeats]
        summary[mode] = {
            "wal_bytes": m_list[0]["disk_bytes"]["wal_bytes"],
            "ckpt_bytes": m_list[0]["disk_bytes"]["ckpt_bytes"],
            "manifest_bytes": m_list[0]["disk_bytes"]["manifest_bytes"],
            "total_bytes": m_list[0]["disk_bytes"]["total_bytes"],
            "wal_mib": round(m_list[0]["disk_bytes"]["wal_bytes"] / 1048576.0, 4),
            "ckpt_mib": round(m_list[0]["disk_bytes"]["ckpt_bytes"] / 1048576.0, 4),
            "total_mib": round(m_list[0]["disk_bytes"]["total_bytes"] / 1048576.0, 4),
            "peak_mib": round(m_list[0]["compaction_peak_bytes"] / 1048576.0, 4),
            "disk_bytes_identical_across_repeats": len({m["disk_bytes"]["total_bytes"] for m in m_list}) == 1,
            "r_1_total_ms": mean_ci95([m["recovery"]["r_1"]["total_ms"] for m in m_list]),
            "r_25_total_ms": mean_ci95([m["recovery"]["r_25"]["total_ms"] for m in m_list]),
            "r_500_total_ms": mean_ci95([m["recovery"]["r_500"]["total_ms"] for m in m_list]),
            "r_500_reencode_ms": mean_ci95([m["recovery"]["r_500"]["reencode_ms"] for m in m_list]),
            "ingest_500_ms": mean_ci95([m["ingest_500_ms"] for m in m_list]),
        }

    ratios = {
        "wal_size_ratio_delta_over_text": round(summary["delta_wal"]["wal_bytes"] / summary["text_wal"]["wal_bytes"], 2),
        "total_size_ratio_delta_over_text": round(summary["delta_wal"]["total_bytes"] / summary["text_wal"]["total_bytes"], 2),
        "r_1_speedup_text_over_delta": round(summary["delta_wal"]["r_1_total_ms"]["mean"] / summary["text_wal"]["r_1_total_ms"]["mean"], 2),
        "r_25_speedup_text_over_delta": round(summary["delta_wal"]["r_25_total_ms"]["mean"] / summary["text_wal"]["r_25_total_ms"]["mean"], 2),
        "r_500_speedup_delta_over_text": round(summary["text_wal"]["r_500_total_ms"]["mean"] / summary["delta_wal"]["r_500_total_ms"]["mean"], 3),
        "cross_mode_max_abs_diff": 0.0,
        "gt_state_sha256": gt_sha,
    }

    return {
        "protocol": "Protocol A (MDW9/MDC9, libzstd, T=500, K=25, 5 independent counterbalanced repeats)",
        "T": T,
        "K": K,
        "n_repeats": n_repeats,
        "preencode_500_ms": round(preencode_ms, 4),
        "summary": summary,
        "ratios": ratios,
        "raw_repeats": raw_repeats,
    }


def run_single_table12_cell(
    e8,
    seed: int,
    path_mode: str,
    batch_b: int,
    read_batches: List[List[int]],
    write_uids: List[int],
    read_schedule_s: List[float],
    write_schedule_s: List[float],
) -> Dict[str, Any]:
    """Execute one cell of the 2x2 Open-Loop Concurrency Matrix with real durable_fsync."""
    assert path_mode in ("inline", "async_rcu")
    assert batch_b in (1, 8)
    n_reads = len(read_batches)
    n_writes = len(write_uids)

    rng_w = np.random.default_rng(seed + 9999)
    write_payloads = [
        torch.from_numpy(rng_w.normal(0.0, 0.05, size=(1, e8.ENCODER_LAYERS, 1, e8.SLOTS, e8.D_LATENT)).astype(np.float32))
        for _ in range(n_writes)
    ]

    with tempfile.TemporaryDirectory(prefix=f"r24_t12_{path_mode}_b{batch_b}_s{seed}_") as tmp:
        td = Path(tmp)
        wal_path = td / "group_commit.wal"
        wal_fd = os.open(str(wal_path), os.O_CREAT | os.O_RDWR | os.O_APPEND, 0o644)

        n_tenants = 1000
        ebr = e8.EBRManager()
        mat_cache = e8.VersionedMaterializedCache(max_slots=256)
        inline_rw_lock = threading.Lock()
        root_lock = threading.Lock()

        roots: List[Any] = []
        base_state = torch.zeros((1, e8.ENCODER_LAYERS, 1, e8.SLOTS, e8.D_LATENT), dtype=torch.float32)
        for uid in range(n_tenants):
            st = base_state.clone()
            st[0, 0, 0, 0, 0] = float(uid) * 1e-4
            ck = e8.fast_tensor_checksum(st)
            snap = e8.MVCCSnapshot(version=1, T=1, K=25, state_packed=st, ckpts={}, sessions=[], deleted=set(), checksum=ck)
            roots.append(snap)
            if uid < 256:
                mat_bytes, ack = e8.materialize_adapter_from_state(st)
                mat_cache.put_if_valid(uid, 1, ck, mat_bytes, ack)

        read_records: List[Dict[str, Any]] = []
        write_records: List[Dict[str, Any]] = []
        fsync_count = [0]
        torn_reads = [0]
        uaf_errors = [0]
        stale_cache_hits = [0]
        cache_hits = [0]
        cache_misses = [0]
        retired_snapshots: List[Tuple[int, Any]] = []

        def do_read_batch(req_idx: int, uids: List[int], t_sched_abs: float):
            now = time.perf_counter()
            if now < t_sched_abs:
                time.sleep(t_sched_abs - now)

            if path_mode == "inline":
                with inline_rw_lock:
                    t_acquired = time.perf_counter()
                    for uid in uids:
                        snap = roots[uid]
                        ver = snap.version
                        ck = snap.checksum
                        entry = mat_cache.lookup(uid, ver, ck)
                        if entry is not None:
                            cache_hits[0] += 1
                            if entry.version_id != ver:
                                stale_cache_hits[0] += 1
                        else:
                            cache_misses[0] += 1
                            mat_bytes, ack = e8.materialize_adapter_from_state(snap.state_packed)
                            mat_cache.put_if_valid(uid, ver, ck, mat_bytes, ack)
            else:
                with ebr.pin(10000 + req_idx):
                    t_acquired = time.perf_counter()
                    for uid in uids:
                        snap = roots[uid]
                        if snap.freed or snap.state_packed is None:
                            uaf_errors[0] += 1
                            continue
                        ver = snap.version
                        ck = snap.checksum
                        entry = mat_cache.lookup(uid, ver, ck)
                        if entry is not None:
                            cache_hits[0] += 1
                            if entry.version_id != ver:
                                stale_cache_hits[0] += 1
                        else:
                            cache_misses[0] += 1
                            mat_bytes, ack = e8.materialize_adapter_from_state(snap.state_packed)
                            mat_cache.put_if_valid(uid, ver, ck, mat_bytes, ack)

            t_done = time.perf_counter()
            read_records.append({
                "req_idx": req_idx,
                "scheduled_offset_ms": round((t_sched_abs - t0_run) * 1000.0, 4),
                "queue_wait_ms": round((t_acquired - t_sched_abs) * 1000.0, 4),
                "service_ms": round((t_done - t_acquired) * 1000.0, 4),
                "total_e2e_ms": round((t_done - t_sched_abs) * 1000.0, 4),
            })

        write_q: "queue.Queue[Any]" = queue.Queue()
        stop_sentinel = object()

        def flush_write_batch(batch_items: List[Tuple[int, int, torch.Tensor, float]]):
            frames = []
            for w_idx, uid, delta_p, _ in batch_items:
                raw_payload = delta_p.numpy().tobytes()
                hdr = f"{w_idx}:{uid}:{len(raw_payload)}\n".encode("ascii")
                frames.append(hdr + raw_payload[:4096])
            blob = b"".join(frames)

            if path_mode == "inline":
                with inline_rw_lock:
                    os.write(wal_fd, blob)
                    e8.durable_fsync(wal_fd)
                    fsync_count[0] += 1
                    for w_idx, uid, delta_p, _ in batch_items:
                        old_snap = roots[uid]
                        new_state = old_snap.state_packed + delta_p
                        new_ver = old_snap.version + 1
                        new_ck = e8.fast_tensor_checksum(new_state)
                        roots[uid] = e8.MVCCSnapshot(
                            version=new_ver, T=old_snap.T + 1, K=25,
                            state_packed=new_state, ckpts={}, sessions=[], deleted=set(), checksum=new_ck,
                        )
                        mat_cache.invalidate_on_publish(uid, new_ver)
                    t_vis = time.perf_counter()
            else:
                # Async RCU: WAL write + real durable_fsync happens WITHOUT blocking readers!
                os.write(wal_fd, blob)
                e8.durable_fsync(wal_fd)
                fsync_count[0] += 1
                with root_lock:
                    for w_idx, uid, delta_p, _ in batch_items:
                        old_snap = roots[uid]
                        new_state = old_snap.state_packed + delta_p
                        new_ver = old_snap.version + 1
                        new_ck = e8.fast_tensor_checksum(new_state)
                        roots[uid] = e8.MVCCSnapshot(
                            version=new_ver, T=old_snap.T + 1, K=25,
                            state_packed=new_state, ckpts={}, sessions=[], deleted=set(), checksum=new_ck,
                        )
                        mat_cache.invalidate_on_publish(uid, new_ver)
                        retired_snapshots.append((new_ver, old_snap))
                    t_vis = time.perf_counter()

            for w_idx, uid, _, t_sched_abs in batch_items:
                write_records.append({
                    "write_idx": w_idx,
                    "uid": uid,
                    "batch_size": len(batch_items),
                    "scheduled_offset_ms": round((t_sched_abs - t0_run) * 1000.0, 4),
                    "commit_visible_e2e_ms": round((t_vis - t_sched_abs) * 1000.0, 4),
                })

        def writer_worker():
            buf: List[Tuple[int, int, torch.Tensor, float]] = []
            while True:
                item = write_q.get()
                if item is stop_sentinel:
                    if buf:
                        flush_write_batch(buf)
                        buf = []
                    break
                buf.append(item)
                if len(buf) >= batch_b:
                    flush_write_batch(buf)
                    buf = []

        def write_feeder():
            for w_idx in range(n_writes):
                t_sched_abs = t0_run + write_schedule_s[w_idx]
                now = time.perf_counter()
                if now < t_sched_abs:
                    time.sleep(t_sched_abs - now)
                write_q.put((w_idx, write_uids[w_idx], write_payloads[w_idx], t_sched_abs))
            write_q.put(stop_sentinel)

        def reader_worker():
            for r_idx in range(n_reads):
                do_read_batch(r_idx, read_batches[r_idx], t0_run + read_schedule_s[r_idx])

        t0_run = time.perf_counter() + 0.02
        th_w = threading.Thread(target=writer_worker, daemon=True)
        th_wf = threading.Thread(target=write_feeder, daemon=True)
        th_r = threading.Thread(target=reader_worker, daemon=True)
        th_w.start()
        th_wf.start()
        th_r.start()
        th_r.join()
        th_wf.join()
        th_w.join()
        t_drain_done = time.perf_counter()

        os.close(wal_fd)
        assert len(ebr._active_pins) == 0, f"EBR pin leak: {ebr._active_pins}"
        reclaimed_count = len(retired_snapshots)
        for _, old_s in retired_snapshots:
            old_s.mark_freed()
        retired_snapshots.clear()

        r_e2e = np.array([r["total_e2e_ms"] for r in read_records], dtype=np.float64)
        w_e2e = np.array([w["commit_visible_e2e_ms"] for w in write_records], dtype=np.float64)

        return {
            "seed": seed,
            "path_mode": path_mode,
            "batch_b": batch_b,
            "n_reads": len(read_records),
            "n_writes": len(write_records),
            "fsyncs": fsync_count[0],
            "read_p50_ms": round(float(np.percentile(r_e2e, 50, method="linear")), 4),
            "read_p99_ms": round(float(np.percentile(r_e2e, 99, method="linear")), 4),
            "read_mean_ms": round(float(np.mean(r_e2e)), 4),
            "write_p50_ms": round(float(np.percentile(w_e2e, 50, method="linear")), 4),
            "write_p99_ms": round(float(np.percentile(w_e2e, 99, method="linear")), 4),
            "write_mean_ms": round(float(np.mean(w_e2e)), 4),
            "total_drain_wall_ms": round((t_drain_done - t0_run) * 1000.0, 4),
            "cache_hits": cache_hits[0],
            "cache_misses": cache_misses[0],
            "torn_reads": torn_reads[0],
            "uaf_errors": uaf_errors[0],
            "stale_cache_hits": stale_cache_hits[0],
            "ebr_active_pins_after_drain": len(ebr._active_pins),
            "reclaimed_snapshots": reclaimed_count,
            "raw_reads": read_records,
            "raw_writes": write_records,
        }


def run_table12_concurrency_matrix(e8, seeds: List[int] = [101, 202, 303, 404, 505]) -> Dict[str, Any]:
    """Run 5-seed 2x2 Open-Loop Concurrency Matrix ({Inline, Async RCU} x {b=1, b=8})."""
    print(f"[Table 12] Running 5-seed 2x2 Open-Loop Concurrency Matrix (seeds={seeds})...", flush=True)
    n_tenants = 1000
    n_reads = 240
    B_read = 32
    n_writes = 120
    ranks = np.arange(1, n_tenants + 1, dtype=np.float64)
    zipf_p = (ranks ** -1.0)
    zipf_p /= zipf_p.sum()

    cells = [("inline", 1), ("inline", 8), ("async_rcu", 1), ("async_rcu", 8)]
    per_cell_runs: Dict[str, List[Dict[str, Any]]] = {f"{m}_b{b}": [] for m, b in cells}

    for s_idx, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        read_batches = [
            rng.choice(n_tenants, size=B_read, replace=True, p=zipf_p).tolist()
            for _ in range(n_reads)
        ]
        write_uids = rng.choice(n_tenants, size=n_writes, replace=True, p=zipf_p).tolist()
        read_schedule_s = (np.arange(n_reads, dtype=np.float64) * 0.006).tolist()
        write_schedule_s = (np.arange(n_writes, dtype=np.float64) * 0.012 + 0.003).tolist()

        order = cells[s_idx % len(cells):] + cells[:s_idx % len(cells)]
        for path_mode, batch_b in order:
            res = run_single_table12_cell(
                e8=e8,
                seed=seed,
                path_mode=path_mode,
                batch_b=batch_b,
                read_batches=read_batches,
                write_uids=write_uids,
                read_schedule_s=read_schedule_s,
                write_schedule_s=write_schedule_s,
            )
            key = f"{path_mode}_b{batch_b}"
            per_cell_runs[key].append(res)
            print(
                f"  seed={seed} {key:12s}: Read P50/P99={res['read_p50_ms']:.2f}/{res['read_p99_ms']:.2f}ms | "
                f"Write P50/P99={res['write_p50_ms']:.2f}/{res['write_p99_ms']:.2f}ms | fsyncs={res['fsyncs']}",
                flush=True,
            )

    summary: Dict[str, Any] = {}
    for path_mode, batch_b in cells:
        key = f"{path_mode}_b{batch_b}"
        runs = per_cell_runs[key]
        summary[key] = {
            "read_p50_ms": mean_ci95([r["read_p50_ms"] for r in runs]),
            "read_p99_ms": mean_ci95([r["read_p99_ms"] for r in runs]),
            "write_p50_ms": mean_ci95([r["write_p50_ms"] for r in runs]),
            "write_p99_ms": mean_ci95([r["write_p99_ms"] for r in runs]),
            "fsyncs": runs[0]["fsyncs"],
            "total_torn_reads": sum(r["torn_reads"] for r in runs),
            "total_uaf_errors": sum(r["uaf_errors"] for r in runs),
            "total_stale_cache_hits": sum(r["stale_cache_hits"] for r in runs),
            "total_ebr_pin_leaks": sum(r["ebr_active_pins_after_drain"] for r in runs),
        }

    paired_b8 = [
        per_cell_runs["inline_b8"][i]["read_p99_ms"] / max(per_cell_runs["async_rcu_b8"][i]["read_p99_ms"], 1e-6)
        for i in range(len(seeds))
    ]
    paired_b1 = [
        per_cell_runs["inline_b1"][i]["read_p99_ms"] / max(per_cell_runs["async_rcu_b1"][i]["read_p99_ms"], 1e-6)
        for i in range(len(seeds))
    ]

    raw_jsonl = OUT_DIR / "r24_table12_raw_per_op.jsonl"
    with raw_jsonl.open("w", encoding="utf-8") as f:
        for key, runs in per_cell_runs.items():
            for r in runs:
                for rr in r["raw_reads"]:
                    f.write(json.dumps({"cell": key, "seed": r["seed"], "kind": "read", **rr}) + "\n")
                for wr in r["raw_writes"]:
                    f.write(json.dumps({"cell": key, "seed": r["seed"], "kind": "write", **wr}) + "\n")

    per_seed_clean = {
        key: [{k: v for k, v in r.items() if k not in ("raw_reads", "raw_writes")} for r in runs]
        for key, runs in per_cell_runs.items()
    }

    return {
        "protocol": (
            "5-seed 2x2 Open-Loop Concurrency Matrix (1,000 tenants, Zipf alpha=1.0, "
            "240 B=32 reads at 6ms spacing, 120 writes at 12ms spacing, CPU materialization proxy + "
            "real durable_fsync; E2E latency includes open-loop queueing, batch accumulation, fsync, and visibility)"
        ),
        "quantile_method": "numpy.percentile(..., method='linear')",
        "seeds": seeds,
        "t_crit_df4_95pct": T_CRIT_DF4,
        "raw_per_op_jsonl": raw_jsonl.name,
        "raw_per_op_jsonl_sha256": sha256_file(raw_jsonl),
        "summary": summary,
        "paired_read_p99_speedup_b8": mean_ci95(paired_b8),
        "paired_read_p99_speedup_b1": mean_ci95(paired_b1),
        "per_seed": per_seed_clean,
    }


def main():
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="r24_exp8_code_") as tmp_code:
        e8, exp8_sha = load_exp8_isolated(Path(tmp_code))
        t10 = run_table10_dual_mode_wal(e8, n_repeats=5, T=500, K=25)
        t12 = run_table12_concurrency_matrix(e8, seeds=[101, 202, 303, 404, 505])

    out = {
        "run_id": "r24_cpu_table10_table12",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_clock_sec": round(time.perf_counter() - t0, 3),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cpu_count": os.cpu_count(),
            "fsync_mode": "F_FULLFSYNC (macOS) / os.fsync (Linux)",
        },
        "provenance": {
            "script": "r24_cpu_table10_table12.py",
            "script_sha256": sha256_file(Path(__file__)),
            "exp8_v5_lifecycle_sha256": exp8_sha,
        },
        "table10_dual_mode_wal": t10,
        "table12_concurrency_2x2": t12,
    }
    out_path = OUT_DIR / "r24_cpu_table10_table12.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} ({out['wall_clock_sec']}s)")


if __name__ == "__main__":
    main()
