#!/usr/bin/env python3
"""
Experiment 5: Cost-Based Hybrid 3-Tier Buffer Pool + Real NVMe Tier-3 I/O Benchmark
              + Multi-Hypernet PMMS Generality Sweep (Pure CPU + Local NVMe, Zero GPU)

All files strictly under /tmp/deltadb-work/ (chmod 700).
Uses O_DIRECT + posix_fadvise(POSIX_FADV_DONTNEED) for genuine NVMe SSD I/O measurement.
"""

import os
import sys
import json
import math
import time
import mmap
import queue
import shutil
import random
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BASE_DIR = Path("/tmp/deltadb-work")
NVME_BENCH_DIR = BASE_DIR / "nvme_bench"
EXP1C_JSON = BASE_DIR / "exp1c_cudagraph.json"
EXP1D_JSON = BASE_DIR / "exp1d_ablation_vllm.json"
OUT_JSON = BASE_DIR / "exp5_cost_buffer_nvme.json"

STATE_BYTES = 352 * 1024          # 352 KiB (exact multiple of 4096)
LORA_BYTES = 18 * 1024 * 1024     # 18.0 MiB (exact multiple of 4096)
STATE_MIB = STATE_BYTES / (1024 * 1024)
LORA_MIB = LORA_BYTES / (1024 * 1024)


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


# ============================================================================
# PART A: Real NVMe SSD Tier-3 Cold-Miss I/O Benchmark (O_DIRECT)
# ============================================================================
def _write_direct_file(path: Path, size_bytes: int, chunk: bytes):
    fd = os.open(str(path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        remaining = size_bytes
        clen = len(chunk)
        while remaining > 0:
            n = min(remaining, clen)
            os.write(fd, chunk[:n])
            remaining -= n
        os.fsync(fd)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(fd, 0, size_bytes, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def _read_odirect_once(path: str, size_bytes: int, aligned_buf: mmap.mmap) -> int:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        total = 0
        mv = memoryview(aligned_buf)
        while total < size_bytes:
            n = os.preadv(fd, [mv[total:size_bytes]], total)
            if n == 0:
                break
            total += n
        return total
    finally:
        os.close(fd)


def run_part_a_nvme_benchmark():
    print("=" * 72)
    print("PART A: Real NVMe SSD Tier-3 Cold-Miss I/O Benchmark (O_DIRECT)")
    print("=" * 72)

    if NVME_BENCH_DIR.exists():
        shutil.rmtree(NVME_BENCH_DIR)
    NVME_BENCH_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(NVME_BENCH_DIR, 0o700)

    n_state_files = 200
    n_lora_files = 100
    rng = random.Random(42)

    try:
        seed_chunk = os.urandom(1024 * 1024)
        state_dir = NVME_BENCH_DIR / "states"
        lora_dir = NVME_BENCH_DIR / "loras"
        state_dir.mkdir(mode=0o700)
        lora_dir.mkdir(mode=0o700)

        t0 = time.perf_counter()
        state_paths = []
        for i in range(n_state_files):
            p = state_dir / f"state_{i:04d}.bin"
            _write_direct_file(p, STATE_BYTES, seed_chunk)
            state_paths.append(str(p))

        lora_paths = []
        for i in range(n_lora_files):
            p = lora_dir / f"lora_{i:04d}.bin"
            _write_direct_file(p, LORA_BYTES, seed_chunk)
            lora_paths.append(str(p))
        setup_s = time.perf_counter() - t0
        print(f"Created {n_state_files}x352KiB ({n_state_files*STATE_MIB:.1f} MiB) + "
              f"{n_lora_files}x18MiB ({n_lora_files*LORA_MIB:.1f} MiB) in {setup_s:.2f}s (fsync + FADV_DONTNEED)")

        # 1. Single-user cold miss (B=1)
        def bench_single(paths, size_bytes, n_reads):
            buf = mmap.mmap(-1, size_bytes)
            try:
                for i in range(5):
                    _read_odirect_once(paths[i % len(paths)], size_bytes, buf)
                lat_ms = []
                order = [rng.randrange(len(paths)) for _ in range(n_reads)]
                for idx in order:
                    s = time.perf_counter()
                    n = _read_odirect_once(paths[idx], size_bytes, buf)
                    e = time.perf_counter()
                    assert n == size_bytes
                    lat_ms.append((e - s) * 1000.0)
                avg_ms = statistics.mean(lat_ms)
                p50_ms = percentile(lat_ms, 50)
                p95_ms = percentile(lat_ms, 95)
                p99_ms = percentile(lat_ms, 99)
                bw_gbs = (size_bytes / 1e9) / (avg_ms / 1000.0)
                misses_per_s = 1000.0 / avg_ms
                return {
                    "n_reads": n_reads,
                    "size_bytes": size_bytes,
                    "size_mib": round(size_bytes / (1024 * 1024), 4),
                    "avg_ms": round(avg_ms, 4),
                    "p50_ms": round(p50_ms, 4),
                    "p95_ms": round(p95_ms, 4),
                    "p99_ms": round(p99_ms, 4),
                    "bw_gb_s": round(bw_gbs, 3),
                    "cold_misses_per_sec": round(misses_per_s, 1),
                }
            finally:
                buf.close()

        single_state = bench_single(state_paths, STATE_BYTES, 200)
        single_lora = bench_single(lora_paths, LORA_BYTES, 100)
        print(f"B=1 State (352 KiB): avg={single_state['avg_ms']:.3f} ms, p50={single_state['p50_ms']:.3f} ms, "
              f"p99={single_state['p99_ms']:.3f} ms, {single_state['bw_gb_s']:.2f} GB/s, {single_state['cold_misses_per_sec']:.0f} misses/s")
        print(f"B=1 LoRA  (18.0 MiB): avg={single_lora['avg_ms']:.3f} ms, p50={single_lora['p50_ms']:.3f} ms, "
              f"p99={single_lora['p99_ms']:.3f} ms, {single_lora['bw_gb_s']:.2f} GB/s, {single_lora['cold_misses_per_sec']:.1f} misses/s")

        # 2. Concurrent multi-threaded batch cold misses
        def bench_concurrent(paths, size_bytes, threads, batch_misses, n_trials):
            buf_pool = queue.Queue()
            for _ in range(threads):
                buf_pool.put(mmap.mmap(-1, size_bytes))

            def worker(p):
                b = buf_pool.get()
                try:
                    n = _read_odirect_once(p, size_bytes, b)
                    assert n == size_bytes
                finally:
                    buf_pool.put(b)

            try:
                with ThreadPoolExecutor(max_workers=threads) as ex:
                    warm_paths = [paths[rng.randrange(len(paths))] for _ in range(batch_misses)]
                    list(ex.map(worker, warm_paths))

                    batch_lat_ms = []
                    for _ in range(n_trials):
                        chosen = [paths[rng.randrange(len(paths))] for _ in range(batch_misses)]
                        s = time.perf_counter()
                        list(ex.map(worker, chosen))
                        e = time.perf_counter()
                        batch_lat_ms.append((e - s) * 1000.0)

                avg_ms = statistics.mean(batch_lat_ms)
                p50_ms = percentile(batch_lat_ms, 50)
                p99_ms = percentile(batch_lat_ms, 99)
                total_bytes = size_bytes * batch_misses
                bw_gbs = (total_bytes / 1e9) / (avg_ms / 1000.0)
                bw_mib_ms = (total_bytes / (1024 * 1024)) / avg_ms
                misses_per_s = batch_misses / (avg_ms / 1000.0)
                amortized_ms = avg_ms / batch_misses
                return {
                    "threads": threads,
                    "batch_misses": batch_misses,
                    "n_trials": n_trials,
                    "avg_batch_ms": round(avg_ms, 3),
                    "p50_batch_ms": round(p50_ms, 3),
                    "p99_batch_ms": round(p99_ms, 3),
                    "amortized_ms_per_miss": round(amortized_ms, 4),
                    "agg_bw_gb_s": round(bw_gbs, 3),
                    "agg_bw_mib_per_ms": round(bw_mib_ms, 3),
                    "cold_misses_per_sec": round(misses_per_s, 1),
                }
            finally:
                while not buf_pool.empty():
                    buf_pool.get().close()

        concurrent_results = []
        for threads in (8, 16):
            for batch_misses in (32, 64):
                st = bench_concurrent(state_paths, STATE_BYTES, threads, batch_misses, n_trials=12)
                lo = bench_concurrent(lora_paths, LORA_BYTES, threads, batch_misses, n_trials=6)
                speedup = lo["avg_batch_ms"] / st["avg_batch_ms"]
                concurrent_results.append({
                    "threads": threads,
                    "batch_misses": batch_misses,
                    "state_352kib": st,
                    "lora_18mib": lo,
                    "batch_latency_speedup_state_vs_lora": round(speedup, 2),
                })
                print(f"T={threads:2d}, B_miss={batch_misses:2d} | "
                      f"State: {st['avg_batch_ms']:6.2f} ms ({st['agg_bw_gb_s']:.2f} GB/s, {st['cold_misses_per_sec']:7.0f}/s) | "
                      f"LoRA: {lo['avg_batch_ms']:7.2f} ms ({lo['agg_bw_gb_s']:.2f} GB/s, {lo['cold_misses_per_sec']:5.1f}/s) | "
                      f"Speedup: {speedup:.2f}x")

        return {
            "io_mode": "O_DIRECT (preadv into page-aligned mmap, fsync + POSIX_FADV_DONTNEED)",
            "nvme_device": "SAMSUNG MZQL27T6HBLA-00A07 (PM9A3 7.68TB Enterprise NVMe)",
            "files_created": {"state_352kib": n_state_files, "lora_18mib": n_lora_files},
            "single_user_b1": {
                "state_352kib": single_state,
                "lora_18mib": single_lora,
                "latency_speedup_state_vs_lora": round(single_lora["avg_ms"] / single_state["avg_ms"], 2),
            },
            "concurrent_batch": concurrent_results,
        }
    finally:
        if NVME_BENCH_DIR.exists():
            shutil.rmtree(NVME_BENCH_DIR)
            print(f"Cleaned up {NVME_BENCH_DIR} successfully.")


# ============================================================================
# Hardware Parameter Calibration from Verified exp1c_cudagraph.json & Part A
# ============================================================================
def load_calibrated_params(nvme_res: dict):
    with open(EXP1C_JSON) as f:
        exp1c = json.load(f)
    with open(EXP1D_JSON) as f:
        exp1d = json.load(f)

    b64_rows = [r for r in exp1c["results"] if r["batch_size"] == 64]
    t_base_cg = exp1c["base_qwen3_cg_refs"]["64"]["avg_compute_ms"]
    t_base_lora = statistics.mean(r["slora_paging_cg"]["avg_compute_ms"] for r in b64_rows)
    t_pipe_full = statistics.mean(r["deltadb_pipelined_cg"]["avg_compute_ms"] for r in b64_rows)
    delta_dec_full = t_pipe_full - t_base_lora

    # Exact PCIe H2D bandwidth from SLoRA-Paging-CG B=64 runs
    pcie_bws = [r["slora_paging_cg"]["avg_h2d_mib"] / r["slora_paging_cg"]["avg_h2d_ms"] for r in b64_rows]
    bw_pcie_mib_ms = statistics.mean(pcie_bws)
    bw_pcie_gbs = bw_pcie_mib_ms * (1024 * 1024 / 1e9) * 1000.0

    # Real NVMe concurrent bandwidth (16 threads, B=64 misses)
    c16_64 = [x for x in nvme_res["concurrent_batch"] if x["threads"] == 16 and x["batch_misses"] == 64][0]
    nvme_state_ms_per_miss = c16_64["state_352kib"]["amortized_ms_per_miss"]
    nvme_lora_ms_per_miss = c16_64["lora_18mib"]["amortized_ms_per_miss"]
    nvme_state_bw_mib_ms = c16_64["state_352kib"]["agg_bw_mib_per_ms"]
    nvme_lora_bw_mib_ms = c16_64["lora_18mib"]["agg_bw_mib_per_ms"]

    # Validate analytical cost model against all B=64 measured points in exp1c_cudagraph.json
    val_rows = []
    for r in b64_rows:
        sl_hit = r["slora_paging_cg"]["cache_hit_rate_pct"] / 100.0
        sl_pred = t_base_lora + 64.0 * (1.0 - sl_hit) * (LORA_MIB / bw_pcie_mib_ms)
        sl_meas = r["slora_paging_cg"]["avg_ms"]
        sl_err_pct = abs(sl_pred - sl_meas) / sl_meas * 100.0

        db_hit = r["deltadb_pipelined_cg"]["cache_hit_rate_pct"] / 100.0
        db_pred = t_base_lora + delta_dec_full + 64.0 * (1.0 - db_hit) * (STATE_MIB / bw_pcie_mib_ms)
        db_meas = r["deltadb_pipelined_cg"]["avg_ms"]
        db_err_pct = abs(db_pred - db_meas) / db_meas * 100.0

        val_rows.append({
            "n_users": r["n_users"],
            "alpha": r["alpha"],
            "cache_budget_gb": r["cache_budget_gb"],
            "slora_meas_ms": sl_meas,
            "slora_pred_ms": round(sl_pred, 3),
            "slora_err_pct": round(sl_err_pct, 2),
            "deltadb_meas_ms": db_meas,
            "deltadb_pred_ms": round(db_pred, 3),
            "deltadb_err_pct": round(db_err_pct, 2),
        })

    all_errs = [v["slora_err_pct"] for v in val_rows] + [v["deltadb_err_pct"] for v in val_rows]

    params = {
        "batch_size": 64,
        "kv_len": 1024,
        "t_base_cg_ms": round(t_base_cg, 4),
        "t_base_lora_ms": round(t_base_lora, 4),
        "t_pipe_full_ms": round(t_pipe_full, 4),
        "delta_dec_full_ms": round(delta_dec_full, 4),
        "bw_pcie_mib_per_ms": round(bw_pcie_mib_ms, 4),
        "bw_pcie_gb_s": round(bw_pcie_gbs, 2),
        "t_h2d_lora_ms": round(LORA_MIB / bw_pcie_mib_ms, 5),
        "t_h2d_state_ms": round(STATE_MIB / bw_pcie_mib_ms, 5),
        "nvme_state_amortized_ms": round(nvme_state_ms_per_miss, 5),
        "nvme_lora_amortized_ms": round(nvme_lora_ms_per_miss, 5),
        "nvme_state_bw_mib_per_ms": round(nvme_state_bw_mib_ms, 4),
        "nvme_lora_bw_mib_per_ms": round(nvme_lora_bw_mib_ms, 4),
        "vllm_kv_16k_mib_per_user": exp1d["part_b_vllm_production_anchor"]["kv_cache_capacity"]["qwen3_8b_kv_mib_per_16k_user"],
        "validation_against_exp1c_b64": {
            "mean_abs_pct_error": round(statistics.mean(all_errs), 2),
            "max_abs_pct_error": round(max(all_errs), 2),
            "points": val_rows,
        },
    }
    return params


# ============================================================================
# Zipf Distribution Helper (Exact CDF via Vectorized NumPy)
# ============================================================================
_ZIPF_CACHE = {}

def get_zipf_cdf(n_users: int, alpha: float) -> np.ndarray:
    key = (n_users, round(alpha, 4))
    if key not in _ZIPF_CACHE:
        ranks = np.arange(1, n_users + 1, dtype=np.float64)
        weights = np.power(ranks, -alpha)
        probs = weights / weights.sum()
        cdf = np.empty(n_users + 1, dtype=np.float64)
        cdf[0] = 0.0
        np.cumsum(probs, out=cdf[1:])
        cdf[-1] = 1.0
        _ZIPF_CACHE[key] = cdf
    return _ZIPF_CACHE[key]


# ============================================================================
# Cost Model & Exact 1D Optimizer for Hybrid-PMMS
# ============================================================================
def eval_policy_latency(
    cdf: np.ndarray,
    n_users: int,
    m_hbm_gib: float,
    m_dram_gib: float,
    k_hot: int,
    s_adapter_mib: float,
    s_state_mib: float,
    delta_dec_full_ms: float,
    t_base_lora_ms: float,
    bw_pcie_mib_ms: float,
    nvme_bw_lora_mib_ms: float,
    nvme_bw_state_mib_ms: float,
    batch_size: int = 64,
    mode: str = "hybrid",
):
    m_hbm_mib = m_hbm_gib * 1024.0
    m_dram_mib = m_dram_gib * 1024.0 if math.isfinite(m_dram_gib) else float("inf")

    if mode == "slora":
        cap_hbm = min(n_users, int(m_hbm_mib // s_adapter_mib))
        cap_dram = n_users - cap_hbm if not math.isfinite(m_dram_mib) else min(n_users - cap_hbm, int(m_dram_mib // s_adapter_mib))
        p_hot = float(cdf[cap_hbm])
        p_dram = float(cdf[cap_hbm + cap_dram] - cdf[cap_hbm])
        p_nvme = max(0.0, 1.0 - float(cdf[cap_hbm + cap_dram]))

        t_dec = 0.0
        t_h2d = batch_size * (p_dram + p_nvme) * (s_adapter_mib / bw_pcie_mib_ms)
        t_nvme = batch_size * p_nvme * (s_adapter_mib / nvme_bw_lora_mib_ms)
        t_total = t_base_lora_ms + t_dec + t_h2d + t_nvme
        return {
            "k_hot": cap_hbm,
            "k_state_hbm": 0,
            "k_dram": cap_dram,
            "p_hot": round(p_hot, 5),
            "p_state_hbm": 0.0,
            "p_dram": round(p_dram, 5),
            "p_nvme": round(p_nvme, 5),
            "t_dec_ms": round(t_dec, 4),
            "t_h2d_ms": round(t_h2d, 4),
            "t_nvme_ms": round(t_nvme, 4),
            "t_total_ms": round(t_total, 4),
            "throughput_rps": round(batch_size / (t_total / 1000.0), 1),
        }

    if mode == "state_only":
        k_hot = 0
    k_hot = max(0, min(n_users, int(k_hot)))
    rem_hbm_mib = max(0.0, m_hbm_mib - k_hot * s_adapter_mib)
    k_state_hbm = min(n_users - k_hot, int(rem_hbm_mib // s_state_mib))
    k_hbm = k_hot + k_state_hbm

    if not math.isfinite(m_dram_mib):
        k_dram = n_users - k_hbm
    else:
        k_dram = min(n_users - k_hbm, int(m_dram_mib // s_state_mib))

    p_hot = float(cdf[k_hot])
    p_state_hbm = float(cdf[k_hbm] - cdf[k_hot])
    p_dram = float(cdf[k_hbm + k_dram] - cdf[k_hbm])
    p_nvme = max(0.0, 1.0 - float(cdf[k_hbm + k_dram]))

    p_dec = 1.0 - p_hot
    t_dec = delta_dec_full_ms * p_dec
    t_h2d = batch_size * (p_dram + p_nvme) * (s_state_mib / bw_pcie_mib_ms)
    t_nvme = batch_size * p_nvme * (s_state_mib / nvme_bw_state_mib_ms)
    t_total = t_base_lora_ms + t_dec + t_h2d + t_nvme

    return {
        "k_hot": k_hot,
        "k_state_hbm": k_state_hbm,
        "k_dram": k_dram,
        "hbm_lora_pct": round((k_hot * s_adapter_mib / m_hbm_mib) * 100.0, 1),
        "p_hot": round(p_hot, 5),
        "p_state_hbm": round(p_state_hbm, 5),
        "p_dram": round(p_dram, 5),
        "p_nvme": round(p_nvme, 5),
        "t_dec_ms": round(t_dec, 4),
        "t_h2d_ms": round(t_h2d, 4),
        "t_nvme_ms": round(t_nvme, 4),
        "t_total_ms": round(t_total, 4),
        "throughput_rps": round(batch_size / (t_total / 1000.0), 1),
    }


def optimize_hybrid_k_hot(
    cdf: np.ndarray,
    n_users: int,
    m_hbm_gib: float,
    m_dram_gib: float,
    s_adapter_mib: float,
    s_state_mib: float,
    delta_dec_full_ms: float,
    t_base_lora_ms: float,
    bw_pcie_mib_ms: float,
    nvme_bw_lora_mib_ms: float,
    nvme_bw_state_mib_ms: float,
    batch_size: int = 64,
):
    m_hbm_mib = m_hbm_gib * 1024.0
    m_dram_mib = m_dram_gib * 1024.0 if math.isfinite(m_dram_gib) else float("inf")
    max_k = min(n_users, int(m_hbm_mib // s_adapter_mib))

    ks = np.arange(0, max_k + 1, dtype=np.int64)
    rem_mib = np.maximum(0.0, m_hbm_mib - ks * s_adapter_mib)
    k_state = np.minimum(n_users - ks, np.floor(rem_mib / s_state_mib).astype(np.int64))
    k_hbm = ks + k_state

    if not math.isfinite(m_dram_mib):
        k_dram = n_users - k_hbm
    else:
        cap_dram = int(m_dram_mib // s_state_mib)
        k_dram = np.minimum(n_users - k_hbm, cap_dram)

    p_hot = cdf[ks]
    p_hbm_and_dram = cdf[k_hbm + k_dram]
    p_dram = p_hbm_and_dram - cdf[k_hbm]
    p_nvme = np.maximum(0.0, 1.0 - p_hbm_and_dram)

    t_dec = delta_dec_full_ms * (1.0 - p_hot)
    t_h2d = batch_size * (p_dram + p_nvme) * (s_state_mib / bw_pcie_mib_ms)
    t_nvme = batch_size * p_nvme * (s_state_mib / nvme_bw_state_mib_ms)
    t_total = t_base_lora_ms + t_dec + t_h2d + t_nvme

    best_idx = int(np.argmin(t_total))
    best_k = int(ks[best_idx])

    return eval_policy_latency(
        cdf, n_users, m_hbm_gib, m_dram_gib, best_k,
        s_adapter_mib, s_state_mib, delta_dec_full_ms, t_base_lora_ms,
        bw_pcie_mib_ms, nvme_bw_lora_mib_ms, nvme_bw_state_mib_ms,
        batch_size=batch_size, mode="hybrid",
    )


def simulate_online_hybrid_vs_oracle(params: dict, n_users: int, alpha: float, m_hbm_gib: float, m_dram_gib: float):
    rng = np.random.default_rng(12345)
    cdf = get_zipf_cdf(n_users, alpha)
    probs = np.diff(cdf)

    obs = rng.choice(n_users, size=200 * 64, p=probs)
    counts = np.bincount(obs, minlength=n_users)
    est_order = np.argsort(-counts)
    est_probs = counts[est_order] / counts.sum()
    est_cdf = np.empty(n_users + 1, dtype=np.float64)
    est_cdf[0] = 0.0
    np.cumsum(est_probs, out=est_cdf[1:])
    est_cdf[-1] = 1.0

    online_plan = optimize_hybrid_k_hot(
        est_cdf, n_users, m_hbm_gib, m_dram_gib,
        LORA_MIB, STATE_MIB, params["delta_dec_full_ms"], params["t_base_lora_ms"],
        params["bw_pcie_mib_per_ms"], params["nvme_lora_bw_mib_per_ms"], params["nvme_state_bw_mib_per_ms"],
        batch_size=64,
    )
    k_hot_online = online_plan["k_hot"]
    k_state_online = online_plan["k_state_hbm"]
    k_dram_online = online_plan["k_dram"]

    tier = np.full(n_users, 3, dtype=np.int8)
    tier[est_order[:k_hot_online]] = 0
    tier[est_order[k_hot_online:k_hot_online + k_state_online]] = 1
    tier[est_order[k_hot_online + k_state_online:k_hot_online + k_state_online + k_dram_online]] = 2

    test_batches = rng.choice(n_users, size=(500, 64), p=probs)
    t_online = []
    t_oracle = []

    oracle_plan = optimize_hybrid_k_hot(
        cdf, n_users, m_hbm_gib, m_dram_gib,
        LORA_MIB, STATE_MIB, params["delta_dec_full_ms"], params["t_base_lora_ms"],
        params["bw_pcie_mib_per_ms"], params["nvme_lora_bw_mib_per_ms"], params["nvme_state_bw_mib_per_ms"],
        batch_size=64,
    )
    k_hot_ora = oracle_plan["k_hot"]
    k_state_ora = oracle_plan["k_state_hbm"]
    k_dram_ora = oracle_plan["k_dram"]

    t_h2d_s = STATE_MIB / params["bw_pcie_mib_per_ms"]
    t_nvme_s = STATE_MIB / params["nvme_state_bw_mib_per_ms"]

    for b in test_batches:
        bt = tier[b]
        n_dec = int(np.sum(bt >= 1))
        n_h2d = int(np.sum(bt >= 2))
        n_nvme = int(np.sum(bt == 3))
        t_online.append(params["t_base_lora_ms"] + params["delta_dec_full_ms"] * (n_dec / 64.0) + n_h2d * t_h2d_s + n_nvme * t_nvme_s)

        n_dec_o = int(np.sum(b >= k_hot_ora))
        n_h2d_o = int(np.sum(b >= k_hot_ora + k_state_ora))
        n_nvme_o = int(np.sum(b >= k_hot_ora + k_state_ora + k_dram_ora))
        t_oracle.append(params["t_base_lora_ms"] + params["delta_dec_full_ms"] * (n_dec_o / 64.0) + n_h2d_o * t_h2d_s + n_nvme_o * t_nvme_s)

    avg_online = statistics.mean(t_online)
    avg_oracle = statistics.mean(t_oracle)
    gap_pct = (avg_online - avg_oracle) / avg_oracle * 100.0
    return {
        "n_users": n_users,
        "alpha": alpha,
        "m_hbm_gib": m_hbm_gib,
        "online_k_hot": k_hot_online,
        "oracle_k_hot": k_hot_ora,
        "online_avg_ms": round(avg_online, 4),
        "oracle_avg_ms": round(avg_oracle, 4),
        "gap_vs_oracle_pct": round(gap_pct, 3),
    }


# ============================================================================
# PART B: Cost-Based Hybrid Tiered Buffer Optimizer Sweep
# ============================================================================
def run_part_b_hybrid_optimizer(params: dict):
    print("\n" + "=" * 72)
    print("PART B: Cost-Based Hybrid 3-Tier Buffer Optimizer (Hybrid-PMMS)")
    print("=" * 72)

    alphas = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
    n_users_list = [10_000, 100_000]
    m_hbm_list = [2.0, 4.0, 8.0, 16.0]

    regimes = {
        "three_tier_256gib_dram": 256.0,
        "two_tier_unlimited_dram": float("inf"),
    }

    sweep_results = {}
    for rname, m_dram in regimes.items():
        rows = []
        for n_users in n_users_list:
            for m_hbm in m_hbm_list:
                for alpha in alphas:
                    cdf = get_zipf_cdf(n_users, alpha)
                    slora = eval_policy_latency(
                        cdf, n_users, m_hbm, m_dram, 0,
                        LORA_MIB, STATE_MIB, params["delta_dec_full_ms"], params["t_base_lora_ms"],
                        params["bw_pcie_mib_per_ms"], params["nvme_lora_bw_mib_per_ms"], params["nvme_state_bw_mib_per_ms"],
                        batch_size=64, mode="slora",
                    )
                    state_only = eval_policy_latency(
                        cdf, n_users, m_hbm, m_dram, 0,
                        LORA_MIB, STATE_MIB, params["delta_dec_full_ms"], params["t_base_lora_ms"],
                        params["bw_pcie_mib_per_ms"], params["nvme_lora_bw_mib_per_ms"], params["nvme_state_bw_mib_per_ms"],
                        batch_size=64, mode="state_only",
                    )
                    hybrid = optimize_hybrid_k_hot(
                        cdf, n_users, m_hbm, m_dram,
                        LORA_MIB, STATE_MIB, params["delta_dec_full_ms"], params["t_base_lora_ms"],
                        params["bw_pcie_mib_per_ms"], params["nvme_lora_bw_mib_per_ms"], params["nvme_state_bw_mib_per_ms"],
                        batch_size=64,
                    )
                    rows.append({
                        "n_users": n_users,
                        "m_hbm_gib": m_hbm,
                        "m_dram_gib": m_dram if math.isfinite(m_dram) else "unlimited",
                        "alpha": alpha,
                        "slora_only": slora,
                        "deltadb_state_only": state_only,
                        "deltadb_cost_hybrid": hybrid,
                        "speedup_hybrid_vs_slora": round(slora["t_total_ms"] / hybrid["t_total_ms"], 3),
                        "speedup_hybrid_vs_state_only": round(state_only["t_total_ms"] / hybrid["t_total_ms"], 3),
                    })
        sweep_results[rname] = rows

    print("\nKey Table (M_HBM = 4 GiB, B = 64, 3-Tier with M_DRAM = 256 GiB):")
    print(f"{'N':>7} {'alpha':>5} | {'SLoRA(ms)':>9} {'StateOnly':>9} {'Hybrid':>8} | {'k_hot':>5} {'HBM%1A':>6} | {'vsSLoRA':>7} {'vsState':>7}")
    for row in sweep_results["three_tier_256gib_dram"]:
        if row["m_hbm_gib"] == 4.0:
            print(f"{row['n_users']:7d} {row['alpha']:5.1f} | "
                  f"{row['slora_only']['t_total_ms']:9.2f} {row['deltadb_state_only']['t_total_ms']:9.2f} "
                  f"{row['deltadb_cost_hybrid']['t_total_ms']:8.2f} | "
                  f"{row['deltadb_cost_hybrid']['k_hot']:5d} {row['deltadb_cost_hybrid']['hbm_lora_pct']:5.1f}% | "
                  f"{row['speedup_hybrid_vs_slora']:6.2f}x {row['speedup_hybrid_vs_state_only']:6.3f}x")

    print("\nKey Table (M_HBM = 4 GiB, B = 64, Pure 2-Tier HBM+DRAM, Zero NVMe Spill):")
    print(f"{'N':>7} {'alpha':>5} | {'SLoRA(ms)':>9} {'StateOnly':>9} {'Hybrid':>8} | {'k_hot':>5} {'HBM%1A':>6} | {'vsSLoRA':>7} {'vsState':>7}")
    for row in sweep_results["two_tier_unlimited_dram"]:
        if row["m_hbm_gib"] == 4.0:
            print(f"{row['n_users']:7d} {row['alpha']:5.1f} | "
                  f"{row['slora_only']['t_total_ms']:9.2f} {row['deltadb_state_only']['t_total_ms']:9.2f} "
                  f"{row['deltadb_cost_hybrid']['t_total_ms']:8.2f} | "
                  f"{row['deltadb_cost_hybrid']['k_hot']:5d} {row['deltadb_cost_hybrid']['hbm_lora_pct']:5.1f}% | "
                  f"{row['speedup_hybrid_vs_slora']:6.2f}x {row['speedup_hybrid_vs_state_only']:6.3f}x")

    online_val = []
    for n_users in (10_000, 100_000):
        for alpha in (0.8, 1.0, 1.4, 1.6):
            online_val.append(simulate_online_hybrid_vs_oracle(params, n_users, alpha, 4.0, 256.0))
    print("\nOnline Histogram Estimator vs Oracle-Static (M_HBM = 4 GiB, 500 test batches):")
    for o in online_val:
        print(f"N={o['n_users']:6d} alpha={o['alpha']:.1f}: online_k_hot={o['online_k_hot']:3d} "
              f"(oracle={o['oracle_k_hot']:3d}), online={o['online_avg_ms']:.3f}ms vs oracle={o['oracle_avg_ms']:.3f}ms "
              f"(gap={o['gap_vs_oracle_pct']:+.2f}%)")

    return {
        "regimes": sweep_results,
        "online_histogram_vs_oracle": online_val,
    }


# ============================================================================
# PART C: Multi-Hypernet PMMS Generality Sweep + Theoretical Threshold E*
# ============================================================================
def run_part_c_generality(params: dict):
    print("\n" + "=" * 72)
    print("PART C: Multi-Hypernet PMMS Generality Sweep & Theoretical E*")
    print("=" * 72)

    architectures = [
        {
            "name": "Compact Text-to-LoRA (q/v_proj, r=8)",
            "s_adapter_mib": 7.0,
            "s_state_mib": STATE_MIB,
            "expansion_ratio": round(7.0 / STATE_MIB, 1),
        },
        {
            "name": "Qwen3-4B MemDelta (r=8)",
            "s_adapter_mib": 13.5,
            "s_state_mib": STATE_MIB,
            "expansion_ratio": round(13.5 / STATE_MIB, 1),
        },
        {
            "name": "Qwen3-8B MemDelta (r=8)",
            "s_adapter_mib": 18.0,
            "s_state_mib": STATE_MIB,
            "expansion_ratio": round(18.0 / STATE_MIB, 1),
        },
        {
            "name": "RPMem / Full-MLP HyperLoRA (r=16, gate+up+down)",
            "s_adapter_mib": 54.0,
            "s_state_mib": STATE_MIB,
            "expansion_ratio": round(54.0 / STATE_MIB, 1),
        },
    ]

    def arch_delta_dec(s_adapter_mib: float) -> float:
        return params["delta_dec_full_ms"] * (0.35 + 0.65 * (s_adapter_mib / LORA_MIB))

    arch_rows = []
    for arch in architectures:
        s_ad = arch["s_adapter_mib"]
        s_st = arch["s_state_mib"]
        d_dec = arch_delta_dec(s_ad)
        for n_users in (10_000, 100_000):
            for alpha in (0.8, 1.0, 1.2, 1.4):
                cdf = get_zipf_cdf(n_users, alpha)
                slora_2t = eval_policy_latency(
                    cdf, n_users, 4.0, float("inf"), 0,
                    s_ad, s_st, d_dec, params["t_base_lora_ms"],
                    params["bw_pcie_mib_per_ms"], params["nvme_lora_bw_mib_per_ms"], params["nvme_state_bw_mib_per_ms"],
                    batch_size=64, mode="slora",
                )
                hyb_2t = optimize_hybrid_k_hot(
                    cdf, n_users, 4.0, float("inf"),
                    s_ad, s_st, d_dec, params["t_base_lora_ms"],
                    params["bw_pcie_mib_per_ms"], params["nvme_lora_bw_mib_per_ms"], params["nvme_state_bw_mib_per_ms"],
                    batch_size=64,
                )
                slora_3t = eval_policy_latency(
                    cdf, n_users, 4.0, 256.0, 0,
                    s_ad, s_st, d_dec, params["t_base_lora_ms"],
                    params["bw_pcie_mib_per_ms"], params["nvme_lora_bw_mib_per_ms"], params["nvme_state_bw_mib_per_ms"],
                    batch_size=64, mode="slora",
                )
                hyb_3t = optimize_hybrid_k_hot(
                    cdf, n_users, 4.0, 256.0,
                    s_ad, s_st, d_dec, params["t_base_lora_ms"],
                    params["bw_pcie_mib_per_ms"], params["nvme_lora_bw_mib_per_ms"], params["nvme_state_bw_mib_per_ms"],
                    batch_size=64,
                )
                arch_rows.append({
                    "architecture": arch["name"],
                    "s_adapter_mib": s_ad,
                    "s_state_kib": 352.0,
                    "expansion_ratio": arch["expansion_ratio"],
                    "delta_dec_ms": round(d_dec, 3),
                    "n_users": n_users,
                    "alpha": alpha,
                    "m_hbm_gib": 4.0,
                    "two_tier_slora_ms": slora_2t["t_total_ms"],
                    "two_tier_hybrid_ms": hyb_2t["t_total_ms"],
                    "two_tier_speedup": round(slora_2t["t_total_ms"] / hyb_2t["t_total_ms"], 3),
                    "two_tier_hybrid_k_hot": hyb_2t["k_hot"],
                    "three_tier_slora_ms": slora_3t["t_total_ms"],
                    "three_tier_hybrid_ms": hyb_3t["t_total_ms"],
                    "three_tier_speedup": round(slora_3t["t_total_ms"] / hyb_3t["t_total_ms"], 3),
                })

    print("\nMulti-Hypernet PMMS Sweep (M_HBM = 4 GiB, B = 64, N = 10k & 100k, alpha = 1.0):")
    print(f"{'Architecture':<46} {'E':>6} {'N':>7} | {'2T SLoRA':>8} {'2T Hyb':>7} {'2T Spd':>7} | {'3T SLoRA':>8} {'3T Hyb':>7} {'3T Spd':>7}")
    for r in arch_rows:
        if r["alpha"] == 1.0:
            print(f"{r['architecture']:<46} {r['expansion_ratio']:5.1f}x {r['n_users']:7d} | "
                  f"{r['two_tier_slora_ms']:8.2f} {r['two_tier_hybrid_ms']:7.2f} {r['two_tier_speedup']:6.2f}x | "
                  f"{r['three_tier_slora_ms']:8.2f} {r['three_tier_hybrid_ms']:7.2f} {r['three_tier_speedup']:6.2f}x")

    t_h2d_state = STATE_MIB / params["bw_pcie_mib_per_ms"]
    e_star_stream = 1.0 + params["delta_dec_full_ms"] / (64.0 * t_h2d_state)

    e_star_table = []
    for n_users in (10_000, 100_000):
        for alpha in (0.6, 0.8, 1.0, 1.2, 1.4):
            cdf = get_zipf_cdf(n_users, alpha)
            m_hbm_mib = 4.0 * 1024.0
            cap_state = min(n_users, int(m_hbm_mib // STATE_MIB))
            miss_state = 1.0 - float(cdf[cap_state])

            def net_gain(E):
                cap_ad = min(n_users, int(m_hbm_mib // (E * STATE_MIB)))
                miss_ad = 1.0 - float(cdf[cap_ad])
                return 64.0 * t_h2d_state * (E * miss_ad - miss_state) - params["delta_dec_full_ms"]

            lo, hi = 1.0, 200.0
            if net_gain(hi) <= 0:
                e_star = None
            else:
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if net_gain(mid) > 0:
                        hi = mid
                    else:
                        lo = mid
                e_star = round(hi, 2)
            e_star_table.append({
                "n_users": n_users,
                "alpha": alpha,
                "m_hbm_gib": 4.0,
                "e_star_state_beats_slora": e_star,
            })

    print(f"\nTheoretical Break-Even Expansion Threshold E*:")
    print(f"  Streaming / Cold Limit (F -> 0): E*_stream = 1 + delta_dec / (B * t_h2d_state) = {e_star_stream:.2f}x")
    for row in e_star_table:
        print(f"  N={row['n_users']:6d}, alpha={row['alpha']:.1f}, M_HBM=4GiB -> E* = {row['e_star_state_beats_slora']}x")

    return {
        "architectures": architectures,
        "sweep_results": arch_rows,
        "theoretical_threshold_e_star": {
            "formula_streaming_limit": "E*_stream = 1 + delta_dec / (B * t_h2d_state)",
            "e_star_streaming_limit": round(e_star_stream, 2),
            "by_workload_m_hbm_4gib": e_star_table,
        },
    }


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "Must run with CUDA_VISIBLE_DEVICES=''"
    part_a = run_part_a_nvme_benchmark()
    params = load_calibrated_params(part_a)
    print("\nCalibrated H100 + NVMe Parameters:")
    print(f"  T_base_cg={params['t_base_cg_ms']}ms, T_base_lora={params['t_base_lora_ms']}ms, "
          f"delta_dec_full={params['delta_dec_full_ms']}ms")
    print(f"  PCIe H2D BW={params['bw_pcie_gb_s']} GB/s ({params['bw_pcie_mib_per_ms']} MiB/ms) -> "
          f"LoRA={params['t_h2d_lora_ms']}ms, State={params['t_h2d_state_ms']}ms")
    print(f"  Model validation vs exp1c_cudagraph.json (B=64): "
          f"MAPE={params['validation_against_exp1c_b64']['mean_abs_pct_error']}%, "
          f"MaxErr={params['validation_against_exp1c_b64']['max_abs_pct_error']}%")

    part_b = run_part_b_hybrid_optimizer(params)
    part_c = run_part_c_generality(params)

    out = {
        "experiment": "exp5_cost_buffer_nvme",
        "calibrated_params": params,
        "part_a_nvme_benchmark": part_a,
        "part_b_hybrid_buffer_optimizer": part_b,
        "part_c_multi_hypernet_generality": part_c,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    os.chmod(OUT_JSON, 0o600)
    print(f"\nSaved full structured JSON to {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
