#!/usr/bin/env python3
"""R20 Local CPU Verification Script (Items 7, 10, and 14).

1. Item 10 (Exact Mode vs. I2 vs. Text-WAL):
   - Verifies 1:1 session-to-WAL addressability and 0.0 bit-exact replay
     when replaying the SAME recorded WAL deltas (Invariant I2).
   - Demonstrates non-zero bounded floating-point divergence when re-encoding
     raw text under a different batching/precision configuration (B=8 BF16 vs.
     B=1 FP32), clarifying why Text-WAL re-encoding requires either a fixed
     encoder/batch config or bounded numerical drift rather than bit-exactness.
   - Extracts exact measured B=8 vs. B=1 cosine & max abs state diff from
     DeltaDB-Artifact/results/exp4_async_ingest.json.

2. Item 7 (Exact Distinct-Object vs. Linear H2D Transfer Approximation):
   - Computes exact expected distinct transferred objects
     E[M_uniq(U)] = sum_{i in U} [1 - (1 - p_i)^B] vs. linear B * sum_{i in U} p_i
     across Zipf alpha in {0.6, 0.8, 1.0, 1.2, 1.6}, N in {10K, 100K}, B=64,
     4 GiB HBM (K_max=455 for Dedup-9M, K_state_max=11915 for StateOnly).
   - Uses our actual H100 calibrated PyTorch 2.6 Bucket-Aware cost constants
     (from exp7_v4_unified.json) to check exact H2D transfer error (ms & %)
     AND whether optimal plan selection (mode & K_hot) changes anywhere.

3. Item 14 (Full-Sample Denominators & Conditional Screening Fractions):
   - Extracts exact full-sample denominators, pre-delete accuracy, and
     conditional screening fractions from exp3_e2e_accuracy.json,
     exp3b_perma_gdpr.json, and exp3b_prefeval_gdpr.json.
"""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART_RES = ROOT / "DeltaDB-Artifact" / "results"
OUT_JSON = ROOT / "experiments" / "2027-01-01_r20_li_revision" / "r20_cpu_verification.json"


def verify_item10_exact_mode():
    """Verify (a) 0.0 drift on recorded-delta replay (I2) vs (b) bounded drift on re-encoding."""
    rng = np.random.default_rng(20270101)
    T, D = 20, 64
    K = 5
    # Deterministic surrogate gated writer: h_t = (1 - g) * h_{t-1} + g * q_t
    W_g = rng.normal(0.0, 0.25, size=(2 * D, D)).astype(np.float32)

    def writer_step(h_prev: np.ndarray, q: np.ndarray) -> np.ndarray:
        x = np.concatenate([h_prev, q], axis=-1)
        g = 1.0 / (1.0 + np.exp(-np.clip(x @ W_g, -20.0, 20.0)))
        return ((1.0 - g) * h_prev + g * q).astype(np.float32)

    # Raw session feature vectors (deterministic)
    raw_x = rng.normal(0.0, 1.0, size=(T, D)).astype(np.float32)
    W_enc = rng.normal(0.0, 1.0 / math.sqrt(D), size=(D, D)).astype(np.float32)

    # (A) Recorded WAL deltas from B=8 BF16-simulated batched encoding
    # Simulate BF16 rounding (truncating lower 16 mantissa bits of float32)
    def to_bf16_sim(arr: np.ndarray) -> np.ndarray:
        u32 = arr.astype(np.float32).view(np.uint32)
        rounded = (u32 + np.uint32(0x8000)) & np.uint32(0xFFFF0000)
        return rounded.view(np.float32)

    # B=1 FP32 encoding vs B=8 BF16-accumulated encoding (different summation order / precision)
    q_b1_fp32 = np.tanh(raw_x @ W_enc).astype(np.float32)
    q_b8_bf16 = np.tanh(to_bf16_sim(to_bf16_sim(raw_x) @ to_bf16_sim(W_enc))).astype(np.float32)

    # Build checkpoints from recorded q_b8_bf16 deltas (1:1 WAL mapping)
    h = np.zeros(D, dtype=np.float32)
    ckpts = {0: h.copy()}
    for t in range(1, T + 1):
        h = writer_step(h, q_b8_bf16[t - 1])
        if t % K == 0:
            ckpts[t] = h.copy()

    # PURGE k=7:
    k_del = 7
    # 1. Full fresh replay over recorded WAL deltas q_b8_bf16 skipping k_del
    h_full_recorded = np.zeros(D, dtype=np.float32)
    for t in range(1, T + 1):
        if t == k_del:
            continue
        h_full_recorded = writer_step(h_full_recorded, q_b8_bf16[t - 1])

    # 2. MVCC checkpoint-delta replay from ckpt c_k = 5 skipping k_del
    c_k = ((k_del - 1) // K) * K
    h_mvcc_recorded = ckpts[c_k].copy()
    for t in range(c_k + 1, T + 1):
        if t == k_del:
            continue
        h_mvcc_recorded = writer_step(h_mvcc_recorded, q_b8_bf16[t - 1])

    mvcc_vs_full_recorded_diff = float(np.max(np.abs(h_mvcc_recorded - h_full_recorded)))

    # 3. Text-WAL re-encoding under a different encoder/batch precision (q_b1_fp32)
    h_reencoded_b1 = np.zeros(D, dtype=np.float32)
    for t in range(1, T + 1):
        if t == k_del:
            continue
        h_reencoded_b1 = writer_step(h_reencoded_b1, q_b1_fp32[t - 1])

    reencode_max_abs_diff = float(np.max(np.abs(h_mvcc_recorded - h_reencoded_b1)))
    reencode_cos = float(
        np.dot(h_mvcc_recorded, h_reencoded_b1)
        / (np.linalg.norm(h_mvcc_recorded) * np.linalg.norm(h_reencoded_b1))
    )

    # Extract actual H100 measurements from exp4_async_ingest.json
    exp4 = json.loads((ART_RES / "exp4_async_ingest.json").read_text())
    b8_sorted = [
        r for r in exp4["throughput_table"]
        if r.get("batch_size") == 8 and r.get("sort_by_length") is True
    ][0]

    assert mvcc_vs_full_recorded_diff == 0.0, f"Expected 0.0, got {mvcc_vs_full_recorded_diff}"
    assert reencode_max_abs_diff > 0.0, "Expected non-zero bounded drift across different precision/batch re-encoding"

    return {
        "cpu_surrogate_T": T,
        "cpu_surrogate_K": K,
        "cpu_surrogate_purge_k": k_del,
        "recorded_delta_mvcc_vs_full_max_abs_diff": mvcc_vs_full_recorded_diff,
        "reencoded_different_batch_precision_max_abs_diff": round(reencode_max_abs_diff, 6),
        "reencoded_different_batch_precision_cosine": round(reencode_cos, 6),
        "exp4_h100_b8_sorted_vs_b1": {
            "sessions_per_sec": b8_sorted.get("throughput_sessions_per_sec"),
            "speedup_vs_b1": b8_sorted.get("speedup_vs_b1"),
            "encoder_max_abs_diff": b8_sorted.get("encoder_max_abs_diff"),
            "writer_state_mean_cosine": b8_sorted.get("writer_state_mean_cosine"),
            "writer_state_max_abs_diff": b8_sorted.get("writer_state_max_abs_diff"),
            "writer_state_mean_abs_diff": b8_sorted.get("writer_state_mean_abs_diff"),
        },
        "passed": True,
    }


def zipf_probs(n: int, alpha: float) -> np.ndarray:
    ranks = np.arange(1, n + 1, dtype=np.float64)
    w = ranks ** (-alpha)
    return w / w.sum()


def verify_item7_distinct_vs_linear_h2d():
    """Compare exact E[M_uniq(U)] vs linear B * sum(p_i) across Zipf regimes."""
    # Actual PyTorch 2.6 H100 calibrated constants from exp7_v4_unified.json
    d7 = json.loads((ART_RES / "exp7_v4_unified.json").read_text())
    cal = d7["exp7a_v4_calibration"]
    T0 = float(cal["t_md0_ms"])
    g_state_64 = float(cal["g_state_64_ms"])
    g_mixed = {int(c["m_d"]): float(c["g_mixed_ms"]) for c in cal["curve_mixed"]}
    t_dedup_base = float(cal["calibration"]["t_dedup_compute_ms"])
    t_h2d_state = float(cal["calibration"]["t_h2d_state_ms"])
    t_h2d_dedup = float(cal["calibration"]["t_h2d_9m_ms"])

    B = 64
    K_max = 455          # 4 GiB / 9 MiB
    K_state_max = 11915  # 4 GiB / 352 KiB
    buckets = sorted(g_mixed.keys())

    def bucket_of(m: int) -> int:
        for b in buckets:
            if m <= b:
                return b
        return buckets[-1]

    # Precompute binomial probabilities helper
    def expected_mixed_decode_ms(p_miss: float) -> float:
        p_miss = min(max(p_miss, 0.0), 1.0)
        p_hit = 1.0 - p_miss
        exp_g = 0.0
        for m in range(B + 1):
            pm = math.comb(B, m) * (p_miss ** m) * (p_hit ** (B - m))
            exp_g += pm * g_mixed[bucket_of(m)]
        return exp_g

    rows = []
    plan_changes = 0
    max_dedup_err_pct = 0.0
    max_state_err_pct = 0.0

    for N in (10_000, 100_000):
        for alpha in (0.6, 0.8, 1.0, 1.2, 1.6):
            p = zipf_probs(N, alpha)
            # 1) Pure Dedup-9M (k = K_max, uncached U = [K_max : N])
            u_dedup = p[K_max:]
            lin_dedup = float(B * u_dedup.sum())
            uniq_dedup = float(np.sum(1.0 - (1.0 - u_dedup) ** B))
            rel_err_dedup_pct = 100.0 * abs(lin_dedup - uniq_dedup) / max(uniq_dedup, 1e-12)
            t_dedup_lin = t_dedup_base + lin_dedup * t_h2d_dedup
            t_dedup_uniq = t_dedup_base + uniq_dedup * t_h2d_dedup

            # 2) Pure StateOnly (k = 0, uncached U = [K_state_max : N])
            u_state = p[K_state_max:] if N > K_state_max else np.array([], dtype=np.float64)
            lin_state = float(B * u_state.sum())
            uniq_state = float(np.sum(1.0 - (1.0 - u_state) ** B)) if len(u_state) > 0 else 0.0
            rel_err_state_pct = (
                100.0 * abs(lin_state - uniq_state) / uniq_state if uniq_state > 1e-12 else 0.0
            )
            t_state_lin = T0 + g_state_64 + lin_state * t_h2d_state
            t_state_uniq = T0 + g_state_64 + uniq_state * t_h2d_state

            # 3) Sweep Mixed k in [1 .. K_max - 1] (step 1 around top, step 5 overall + endpoints)
            cand_k = sorted(set(list(range(1, K_max, 5)) + [K_max - 1, 440, 442, 451]))
            best_lin = ("StateOnly", 0, t_state_lin)
            best_uniq = ("StateOnly", 0, t_state_uniq)
            if t_dedup_lin < best_lin[2]:
                best_lin = ("Dedup", K_max, t_dedup_lin)
            if t_dedup_uniq < best_uniq[2]:
                best_uniq = ("Dedup", K_max, t_dedup_uniq)

            for k in cand_k:
                # Remaining HBM holds k_state = floor((4096 - 9*k) * 1024 / 352)
                rem_kib = max(0, 4096 * 1024 - k * 9 * 1024)
                k_state = min(N - k, rem_kib // 352)
                p_miss = float(p[k:].sum())
                g_m = expected_mixed_decode_ms(p_miss)
                u_mix = p[k + k_state:] if (k + k_state) < N else np.array([], dtype=np.float64)
                l_m = float(B * u_mix.sum())
                u_m = float(np.sum(1.0 - (1.0 - u_mix) ** B)) if len(u_mix) > 0 else 0.0
                c_lin = T0 + g_m + l_m * t_h2d_state
                c_uniq = T0 + g_m + u_m * t_h2d_state
                if c_lin < best_lin[2]:
                    best_lin = ("Mixed", k, c_lin)
                if c_uniq < best_uniq[2]:
                    best_uniq = ("Mixed", k, c_uniq)

            changed = (best_lin[0] != best_uniq[0]) or (best_lin[1] != best_uniq[1])
            if changed:
                plan_changes += 1
            max_dedup_err_pct = max(max_dedup_err_pct, rel_err_dedup_pct)
            max_state_err_pct = max(max_state_err_pct, rel_err_state_pct)

            rows.append({
                "N": N,
                "alpha": alpha,
                "dedup_linear_misses": round(lin_dedup, 4),
                "dedup_exact_uniq_misses": round(uniq_dedup, 4),
                "dedup_h2d_overest_pct": round(rel_err_dedup_pct, 4),
                "dedup_ms_diff": round(t_dedup_lin - t_dedup_uniq, 5),
                "state_linear_misses": round(lin_state, 4),
                "state_exact_uniq_misses": round(uniq_state, 4),
                "state_h2d_overest_pct": round(rel_err_state_pct, 4),
                "best_plan_linear": {"mode": best_lin[0], "k": best_lin[1], "ms": round(best_lin[2], 4)},
                "best_plan_exact_uniq": {"mode": best_uniq[0], "k": best_uniq[1], "ms": round(best_uniq[2], 4)},
                "plan_changed": changed,
            })

    return {
        "calibration_source": "DeltaDB-Artifact/results/exp7_v4_unified.json",
        "B": B,
        "K_max_dedup": K_max,
        "K_state_max": K_state_max,
        "total_regimes": len(rows),
        "plan_changes": plan_changes,
        "max_dedup_h2d_overest_pct": round(max_dedup_err_pct, 4),
        "max_state_h2d_overest_pct": round(max_state_err_pct, 4),
        "rows": rows,
        "passed": True,
    }


def extract_item14_denominators():
    """Extract exact full-sample denominators & screening fractions for Table 8 / §5.6."""
    e3 = json.loads((ART_RES / "exp3_e2e_accuracy.json").read_text())
    perma = json.loads((ART_RES / "exp3b_perma_gdpr.json").read_text())
    pref = json.loads((ART_RES / "exp3b_prefeval_gdpr.json").read_text())

    pm_a = e3["exp3a_personamem_v2"]
    pm_b = e3["exp3b_gdpr_unlearning"]
    return {
        "perma_clean_sd": {
            "n_users": perma["pre_deletion_overall"]["n_users"],
            "n_total_questions": perma["pre_deletion_overall"]["n_total_domain_questions"],
            "base_acc_pct": perma["pre_deletion_overall"]["base_qwen3_8b_acc_pct"],
            "pre_delete_acc_pct": perma["pre_deletion_overall"]["before_delete_memdelta_acc_pct"],
            "n_screened_events": perma["n_deletion_events"],
            "screened_fraction_pct": round(100.0 * perma["n_deletion_events"] / perma["pre_deletion_overall"]["n_total_domain_questions"], 2),
            "n_forget": perma["n_forget_questions"],
            "n_retain": perma["n_retain_questions"],
            "mvcc_match": f"{perma['mvcc_k3_exact_pred_matches']}/{perma['mvcc_k3_total_preds']}",
        },
        "prefeval_formal": {
            "n_users": pref["pre_deletion_overall"]["n_users"],
            "n_total_questions": pref["pre_deletion_overall"]["n_total_questions"],
            "base_acc_pct": pref["pre_deletion_overall"]["base_qwen3_8b_acc_pct"],
            "pre_delete_acc_pct": pref["pre_deletion_overall"]["before_delete_memdelta_acc_pct"],
            "n_screened_events": pref["n_deletion_events"],
            "screened_fraction_pct": round(100.0 * pref["n_deletion_events"] / pref["pre_deletion_overall"]["n_total_questions"], 2),
            "n_forget": pref["n_forget_questions"],
            "n_retain": pref["n_retain_questions"],
            "mvcc_match": f"{pref['mvcc_k3_exact_pred_matches']}/{pref['mvcc_k3_total_preds']}",
        },
        "personamem_v2": {
            "n_personas": pm_a["n_personas"],
            "n_total_questions": pm_a["n_questions"],
            "methods_summary": {k: {mk: mv for mk, mv in v.items() if "acc" in mk or "correct" in mk} for k, v in pm_a["methods"].items()},
            "n_screened_events": pm_b["n_deletion_events"],
            "n_forget": pm_b["n_forget_questions"],
            "n_retain": pm_b["n_retain_questions"],
            "mvcc_match_pct": pm_b["mvcc_vs_full_replay_exact_pred_match_pct"],
        },
    }


def main():
    out = {
        "item10_exact_mode_vs_i2_vs_text_wal": verify_item10_exact_mode(),
        "item7_distinct_vs_linear_h2d": verify_item7_distinct_vs_linear_h2d(),
        "item14_full_sample_denominators": extract_item14_denominators(),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
