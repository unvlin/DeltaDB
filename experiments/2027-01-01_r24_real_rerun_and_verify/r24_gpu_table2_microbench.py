#!/usr/bin/env python3
"""R24 Real H100 Microbenchmark for Table 2 & Figure 2 (5 Seeds x 1,000 Measured Batches).

Runs the ACTUAL exp1c_cudagraph.py CUDA-Graphed single-step engines on an exclusive
NVIDIA H100 80GB HBM3 GPU across all 5 workloads from Table 2:
  1. 1K,   Zipf alpha=1.0, 4 GiB HBM
  2. 10K,  Zipf alpha=0.8, 4 GiB HBM
  3. 10K,  Zipf alpha=1.0, 4 GiB HBM
  4. 100K, Zipf alpha=1.0, 4 GiB HBM
  5. 100K, Zipf alpha=1.0, 16 GiB HBM

Protocol improvements over legacy exp1c (100 batches, 1 seed, no raw arrays):
  - 5 independent paired seeds [101, 202, 303, 404, 505].
  - 50 warmup batches + 1,000 measured batches per seed per engine (5,000 measured
    batches per engine per workload).
  - Counterbalanced engine execution order across seeds (alternating Materialized-LRU-CG
    first vs. DeltaDB-Pipelined-CG first) on the exact same paired Zipf batch trace.
  - Saves ALL raw per-batch arrays (total_ms, compute_ms, h2d_ms, hits, misses, h2d_mib)
    to r24_table2_raw_batches.npz for independent audit & quantile recomputation.
  - Reports explicit quantile definition (numpy.percentile(..., method="linear")),
    seed-level Mean +/- 95% t-CI (df=4, t_crit=2.776445), and explicitly separates
    active adapter tensor ledger, nominal cache-only budget, and whole-GPU peak HBM
    (torch.cuda.max_memory_allocated()).
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

T_CRIT_DF4 = 2.7764451051977987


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


def benchmark_engine_raw(
    engine,
    bytes_per_miss: int,
    batches: List[List[int]],
    warmup: int = 50,
    measured: int = 1000,
) -> Dict[str, Any]:
    """Run warmup + measured batches via engine.step_timed() and return full raw per-batch arrays."""
    total_needed = warmup + measured
    assert len(batches) >= total_needed, f"Need {total_needed} batches, got {len(batches)}"

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    for i in range(warmup):
        engine.step_timed(batches[i])
    torch.cuda.synchronize()

    tot_arr = np.empty(measured, dtype=np.float64)
    cmp_arr = np.empty(measured, dtype=np.float64)
    h2d_arr = np.empty(measured, dtype=np.float64)
    hits_arr = np.empty(measured, dtype=np.int32)
    miss_arr = np.empty(measured, dtype=np.int32)
    h2d_mib_arr = np.empty(measured, dtype=np.float64)

    B = len(batches[0])
    for idx in range(measured):
        _, hits, n_miss_xfer, h2d_ms, compute_ms, total_ms = engine.step_timed(batches[warmup + idx])
        tot_arr[idx] = float(total_ms)
        cmp_arr[idx] = float(compute_ms)
        h2d_arr[idx] = float(h2d_ms)
        hits_arr[idx] = int(hits)
        miss_arr[idx] = int(n_miss_xfer)
        h2d_mib_arr[idx] = (float(n_miss_xfer) * bytes_per_miss) / (1024.0 ** 2)

    torch.cuda.synchronize()
    peak_hbm_gib = torch.cuda.max_memory_allocated() / (1024.0 ** 3)

    avg_ms = float(np.mean(tot_arr))
    p50_ms = float(np.percentile(tot_arr, 50, method="linear"))
    p99_ms = float(np.percentile(tot_arr, 99, method="linear"))
    hit_pct = 100.0 * float(np.sum(hits_arr)) / float(measured * B)

    return {
        "summary": {
            "measured_batches": measured,
            "warmup_batches": warmup,
            "hit_pct": round(hit_pct, 4),
            "avg_ms": round(avg_ms, 4),
            "p50_ms": round(p50_ms, 4),
            "p99_ms": round(p99_ms, 4),
            "compute_ms_mean": round(float(np.mean(cmp_arr)), 4),
            "h2d_ms_mean": round(float(np.mean(h2d_arr)), 4),
            "h2d_mib_mean": round(float(np.mean(h2d_mib_arr)), 4),
            "decode_tok_per_sec": round((B * 1000.0) / avg_ms, 2),
            "peak_whole_gpu_hbm_gib": round(peak_hbm_gib, 4),
        },
        "raw": {
            "total_ms": tot_arr,
            "compute_ms": cmp_arr,
            "h2d_ms": h2d_arr,
            "hits": hits_arr,
            "misses": miss_arr,
            "h2d_mib": h2d_mib_arr,
        },
    }


def main():
    t0_all = time.perf_counter()
    work_dir = Path(os.environ.get("R24_WORK_DIR", "/tmp/r24_work"))
    out_dir = Path(os.environ.get("R24_OUT_DIR", str(work_dir / "out")))
    out_dir.mkdir(parents=True, exist_ok=True)
    exp1c_path = Path(os.environ["EXP1C_SCRIPT_PATH"])

    spec_mod = importlib.util.spec_from_file_location("exp1c_cudagraph", str(exp1c_path))
    e1c = importlib.util.module_from_spec(spec_mod)
    sys.modules["exp1c_cudagraph"] = e1c
    assert spec_mod.loader is not None
    spec_mod.loader.exec_module(e1c)

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    B = 64
    kv_len = 1024
    warmup = 50
    measured = 1000
    seeds = [101, 202, 303, 404, 505]

    mspec = e1c.ModelSpec()
    backbone = e1c.Qwen3Backbone(mspec).to(device=device, dtype=dtype).eval()
    head = e1c.build_hyper_head(mspec, device=device, dtype=dtype, seed=123)
    x = torch.randn((B, 1, mspec.hidden_size), device=device, dtype=dtype) * 0.1
    k_caches = [
        torch.randn((B, mspec.n_kv_heads, kv_len + 1, mspec.head_dim), device=device, dtype=dtype) * 0.1
        for _ in range(mspec.n_layers)
    ]
    v_caches = [
        torch.randn((B, mspec.n_kv_heads, kv_len + 1, mspec.head_dim), device=device, dtype=dtype) * 0.1
        for _ in range(mspec.n_layers)
    ]
    bytes_lora = mspec.full_lora_bytes_bf16
    bytes_state = mspec.packed_state_bytes_fp32
    torch.cuda.synchronize()

    smoke_mode = ("--smoke" in sys.argv)
    if smoke_mode:
        warmup, measured, seeds = 1, 2, [101]
        print("[R24 Table 2] SMOKE MODE (warmup=1, measured=2, 1 seed, 1 workload)", flush=True)

    # Measure Base-Qwen3-CG (via native .benchmark()) and DeltaDB-Naive-CG reference anchors
    print("[R24 Table 2] Building reference anchors (Base-Qwen3-CG, DeltaDB-Naive-CG)...", flush=True)
    base_eng = e1c.BaseQwen3CGEngine(mspec, backbone, device, dtype, x, k_caches, v_caches, kv_len)
    base_summary = base_eng.benchmark(warmup, measured)
    base_eng.release()
    del base_eng
    gc.collect()
    torch.cuda.empty_cache()

    ref_batches = e1c.generate_zipf_batches(10_000, 0.8, B, warmup + measured, seed=101)
    naive_eng = e1c.DeltaDBNaiveCGEngine(
        mspec, backbone, head, device, dtype, B, 10_000, 4.0, x, k_caches, v_caches, kv_len
    )
    naive_res = benchmark_engine_raw(naive_eng, bytes_state, ref_batches, warmup=warmup, measured=measured)
    naive_eng.release()
    del naive_eng
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"  Base-Qwen3-CG: avg={base_summary['avg_compute_ms']:.3f}ms, p99={base_summary['p99_compute_ms']:.3f}ms | "
        f"DeltaDB-Naive-CG: avg={naive_res['summary']['avg_ms']:.3f}ms, p99={naive_res['summary']['p99_ms']:.3f}ms",
        flush=True,
    )

    workloads = [
        {"tag": "1K_a1.0_4G", "n_users": 1_000, "alpha": 1.0, "budget_gb": 4.0},
        {"tag": "10K_a0.8_4G", "n_users": 10_000, "alpha": 0.8, "budget_gb": 4.0},
        {"tag": "10K_a1.0_4G", "n_users": 10_000, "alpha": 1.0, "budget_gb": 4.0},
        {"tag": "100K_a1.0_4G", "n_users": 100_000, "alpha": 1.0, "budget_gb": 4.0},
        {"tag": "100K_a1.0_16G", "n_users": 100_000, "alpha": 1.0, "budget_gb": 16.0},
    ]
    if smoke_mode:
        workloads = workloads[:1]

    npz_arrays: Dict[str, np.ndarray] = {}
    workload_results: List[Dict[str, Any]] = []

    for wl in workloads:
        tag = wl["tag"]
        n_users = wl["n_users"]
        alpha = wl["alpha"]
        budget_gb = wl["budget_gb"]
        print(f"\n[R24 Table 2] Workload {tag} (N={n_users}, alpha={alpha}, budget={budget_gb} GiB)...", flush=True)

        per_seed_mat: List[Dict[str, Any]] = []
        per_seed_pipe: List[Dict[str, Any]] = []
        paired_speedup_tput: List[float] = []
        paired_speedup_p99: List[float] = []

        for s_idx, seed in enumerate(seeds):
            batches = e1c.generate_zipf_batches(n_users, alpha, B, warmup + measured, seed=seed)
            order = ["mat_lru", "deltadb_pipe"] if (s_idx % 2 == 0) else ["deltadb_pipe", "mat_lru"]
            seed_out: Dict[str, Any] = {}

            for eng_name in order:
                if eng_name == "mat_lru":
                    eng = e1c.SLoRAPagingCGEngine(
                        mspec, backbone, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len
                    )
                    res = benchmark_engine_raw(eng, bytes_lora, batches, warmup=warmup, measured=measured)
                else:
                    eng = e1c.DeltaDBPipelinedCGEngine(
                        mspec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len
                    )
                    res = benchmark_engine_raw(eng, bytes_state, batches, warmup=warmup, measured=measured)
                seed_out[eng_name] = res["summary"]
                for k_arr, arr in res["raw"].items():
                    npz_arrays[f"{tag}_s{seed}_{eng_name}_{k_arr}"] = arr
                eng.release()
                del eng
                gc.collect()
                torch.cuda.empty_cache()

            m_s = seed_out["mat_lru"]
            p_s = seed_out["deltadb_pipe"]
            sp_tput = p_s["decode_tok_per_sec"] / m_s["decode_tok_per_sec"]
            sp_p99 = m_s["p99_ms"] / p_s["p99_ms"]
            paired_speedup_tput.append(sp_tput)
            paired_speedup_p99.append(sp_p99)
            per_seed_mat.append({"seed": seed, "order": order, **m_s})
            per_seed_pipe.append({"seed": seed, "order": order, **p_s})
            print(
                f"  seed={seed} ({order[0][:3]}->): MatLRU avg/p99={m_s['avg_ms']:.3f}/{m_s['p99_ms']:.3f}ms "
                f"(hit={m_s['hit_pct']:.2f}%) | DeltaDB avg/p99={p_s['avg_ms']:.3f}/{p_s['p99_ms']:.3f}ms "
                f"(hit={p_s['hit_pct']:.2f}%) | tput={sp_tput:.3f}x, p99={sp_p99:.3f}x",
                flush=True,
            )

        workload_results.append({
            "workload": wl,
            "memory_accounting": {
                "nominal_cache_budget_gib": budget_gb,
                "active_adapter_tensor_ledger_mib": {"mat_lru": 1152.0, "deltadb_pipe": 41.0, "ratio": round(1152.0 / 41.0, 2)},
                "peak_whole_gpu_hbm_gib": {
                    "mat_lru": mean_ci95([r["peak_whole_gpu_hbm_gib"] for r in per_seed_mat]),
                    "deltadb_pipe": mean_ci95([r["peak_whole_gpu_hbm_gib"] for r in per_seed_pipe]),
                },
            },
            "mat_lru_summary": {
                "hit_pct": mean_ci95([r["hit_pct"] for r in per_seed_mat]),
                "avg_ms": mean_ci95([r["avg_ms"] for r in per_seed_mat]),
                "p50_ms": mean_ci95([r["p50_ms"] for r in per_seed_mat]),
                "p99_ms": mean_ci95([r["p99_ms"] for r in per_seed_mat]),
                "compute_ms": mean_ci95([r["compute_ms_mean"] for r in per_seed_mat]),
                "h2d_ms": mean_ci95([r["h2d_ms_mean"] for r in per_seed_mat]),
                "h2d_mib": mean_ci95([r["h2d_mib_mean"] for r in per_seed_mat]),
                "decode_tok_per_sec": mean_ci95([r["decode_tok_per_sec"] for r in per_seed_mat]),
            },
            "deltadb_pipe_summary": {
                "hit_pct": mean_ci95([r["hit_pct"] for r in per_seed_pipe]),
                "avg_ms": mean_ci95([r["avg_ms"] for r in per_seed_pipe]),
                "p50_ms": mean_ci95([r["p50_ms"] for r in per_seed_pipe]),
                "p99_ms": mean_ci95([r["p99_ms"] for r in per_seed_pipe]),
                "compute_ms": mean_ci95([r["compute_ms_mean"] for r in per_seed_pipe]),
                "h2d_ms": mean_ci95([r["h2d_ms_mean"] for r in per_seed_pipe]),
                "h2d_mib": mean_ci95([r["h2d_mib_mean"] for r in per_seed_pipe]),
                "decode_tok_per_sec": mean_ci95([r["decode_tok_per_sec"] for r in per_seed_pipe]),
            },
            "paired_speedup_decode_tok_s": mean_ci95(paired_speedup_tput),
            "paired_speedup_p99": mean_ci95(paired_speedup_p99),
            "per_seed": {"mat_lru": per_seed_mat, "deltadb_pipe": per_seed_pipe},
        })

    if smoke_mode:
        print(f"[SMOKE_PASS] workloads={len(workload_results)}, arrays={len(npz_arrays)}", flush=True)
        return
    npz_path = out_dir / "r24_table2_raw_batches.npz"
    np.savez_compressed(str(npz_path), **npz_arrays)

    out = {
        "run_id": "r24_gpu_table2_microbench",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_clock_sec": round(time.perf_counter() - t0_all, 3),
        "environment": {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_total_mib": round(torch.cuda.get_device_properties(0).total_memory / 1048576.0, 2),
            "cuda_version": torch.version.cuda,
            "pytorch_version": torch.__version__,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "protocol": {
            "batch_size": B,
            "kv_len": kv_len,
            "warmup_batches": warmup,
            "measured_batches_per_seed": measured,
            "seeds": seeds,
            "counterbalanced_order": True,
            "quantile_definition": "numpy.percentile(..., method='linear') per seed, then seed-level Mean +/- 95% t-CI (df=4, t_crit=2.776445)",
            "weights_scope": "Shape-matched Qwen3-8B single-step CUDA-Graphed microbenchmark (2B pinned host pool)",
        },
        "provenance": {
            "script": "r24_gpu_table2_microbench.py",
            "script_sha256": sha256_file(Path(__file__)),
            "exp1c_cudagraph_sha256": sha256_file(exp1c_path),
            "raw_batches_npz": npz_path.name,
            "raw_batches_npz_sha256": sha256_file(npz_path),
            "raw_batches_array_count": len(npz_arrays),
        },
        "reference_anchors": {
            "base_qwen3_cg": base_summary,
            "deltadb_naive_cg": naive_res["summary"],
        },
        "workloads": workload_results,
    }
    json_path = out_dir / "r24_gpu_table2_microbench.json"
    json_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved {json_path} & {npz_path} ({out['wall_clock_sec']}s)")


if __name__ == "__main__":
    main()
