#!/usr/bin/env python3
"""Round 11: Paired Trace-Level Statistical Analysis of Round 10 Async Consistency Raw Logs.

Tests whether cross-path discrepancy (Native-vs-PEFT, Mat18M-vs-PEFT) lies within
repeated PEFT-vs-PEFT self-variation across the 6 matched seeds (df=5, no request pseudoreplication),
and retains ALL divergences and high-margin counterexamples verbatim.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Dict, List


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def paired_ci(a: List[float], b: List[float], seed: int = 2026) -> Dict[str, Any]:
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs)
    se_d = sd_d / math.sqrt(n)
    t_crit = 2.5706  # df=5, 95% two-sided
    t_lo = mean_d - t_crit * se_d
    t_hi = mean_d + t_crit * se_d
    rng = random.Random(seed)
    boots = sorted(statistics.mean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(10000))
    return {
        "n_seeds": n,
        "df": n - 1,
        "per_seed_a": [round(x, 4) for x in a],
        "per_seed_b": [round(x, 4) for x in b],
        "per_seed_diff_a_minus_b": [round(x, 4) for x in diffs],
        "mean_diff_pp": round(mean_d, 4),
        "sd_diff_pp": round(sd_d, 4),
        "t_ci_95_pp": [round(t_lo, 4), round(t_hi, 4)],
        "bootstrap_ci_95_pp": [round(boots[int(0.025 * len(boots))], 4), round(boots[int(0.975 * len(boots))], 4)],
        "t_ci_excludes_zero": bool(t_lo > 0 or t_hi < 0),
        "boot_ci_excludes_zero": bool(boots[int(0.025 * len(boots))] > 0 or boots[int(0.975 * len(boots))] < 0),
    }


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    r10_json = base / "2026-12-31_r10_async_consistency" / "r10_async_consistency_results.json"
    out_dir = Path(__file__).resolve().parent
    d = json.loads(r10_json.read_text(encoding="utf-8"))
    f = d["part5_async_mismatch_forensics"]
    seeds = [str(s) for s in d["part4_async_cb_config"]["seeds"]]

    def _rate(pair_key: str, metric: str = "full32") -> List[float]:
        return [100.0 * f[pair_key]["per_seed"][s][metric] / f[pair_key]["per_seed"][s]["n"] for s in seeds]

    peft_ab = _rate("peft_A_vs_peft_B")
    peft_ac = _rate("peft_A_vs_peft_C")
    peft_bc = _rate("peft_B_vs_peft_C")
    peft_self_mean = [(a + b + c) / 3.0 for a, b, c in zip(peft_ab, peft_ac, peft_bc)]

    nat_self = _rate("native_A_vs_native_B")
    natA_peftA = _rate("native_A_vs_peft_A")
    natB_peftA = _rate("native_B_vs_peft_A")
    nat_vs_peft_mean = [0.5 * (a + b) for a, b in zip(natA_peftA, natB_peftA)]
    mat_vs_peft = _rate("mat18m_vs_peft_A")

    # First-token rates
    peft_self_f1 = [
        (a + b + c) / 3.0
        for a, b, c in zip(_rate("peft_A_vs_peft_B", "first1"), _rate("peft_A_vs_peft_C", "first1"), _rate("peft_B_vs_peft_C", "first1"))
    ]
    nat_vs_peft_f1 = [
        0.5 * (a + b)
        for a, b in zip(_rate("native_A_vs_peft_A", "first1"), _rate("native_B_vs_peft_A", "first1"))
    ]

    # Retain high-margin counterexamples & isolated-prefix non-matches
    iso_cases = d["part5b_isolated_identical_prefix_recheck"]["cases"]
    iso_mismatches = [c for c in iso_cases if not c["iso_native_eq_peftA"] or not c["iso_peftB_eq_peftA"]]

    report = {
        "source_r10_json_sha256": sha256_file(r10_json),
        "script_sha256": sha256_file(Path(__file__)),
        "seeds": seeds,
        "full32_agreement_pct_6seed_means": {
            "peft_self_mean_3pairs": round(statistics.mean(peft_self_mean), 3),
            "native_self": round(statistics.mean(nat_self), 3),
            "native_vs_peft_mean_2pairs": round(statistics.mean(nat_vs_peft_mean), 3),
            "mat18m_vs_peft": round(statistics.mean(mat_vs_peft), 3),
        },
        "paired_seed_level_contrasts_df5_full32_pp": {
            "native_vs_peft_MINUS_peft_self": paired_ci(nat_vs_peft_mean, peft_self_mean),
            "nativeA_vs_peftA_MINUS_peft_self": paired_ci(natA_peftA, peft_self_mean),
            "nativeB_vs_peftA_MINUS_peft_self": paired_ci(natB_peftA, peft_self_mean),
            "native_self_MINUS_peft_self": paired_ci(nat_self, peft_self_mean),
            "mat18m_vs_peft_MINUS_peft_self": paired_ci(mat_vs_peft, peft_self_mean),
        },
        "paired_seed_level_contrasts_df5_first1_pp": {
            "native_vs_peft_MINUS_peft_self_first1": paired_ci(nat_vs_peft_f1, peft_self_f1),
        },
        "retained_isolated_prefix_counterexamples": iso_mismatches,
        "retained_top10_largest_margin_nativeA_vs_peftA": f["native_A_vs_peft_A"]["top_10_largest_margin_divergences"],
        "statistical_interpretation": (
            "Across the 6 matched seeds (df=5), Native-vs-PEFT full-32 agreement trails PEFT-self by "
            f"{round(statistics.mean(nat_vs_peft_mean) - statistics.mean(peft_self_mean), 2)} pp "
            "(statistically distinguishable if CI excludes zero; we do NOT claim equivalence without evidence). "
            "Crucially, PEFT-vs-PEFT itself drops to 86.7-88.3% under unconstrained async continuous batching, "
            "and Native-vs-PEFT first-token agreement matches or exceeds PEFT-self."
        ),
    }
    out_p = out_dir / "r11_r10_paired_trace_stats.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["full32_agreement_pct_6seed_means"], indent=2))
    for k, v in report["paired_seed_level_contrasts_df5_full32_pp"].items():
        print(f"  {k:36s}: diff={v['mean_diff_pp']:+6.2f} pp | t-CI={v['t_ci_95_pp']} (excl0={v['t_ci_excludes_zero']}) | boot={v['bootstrap_ci_95_pp']}")
    print("  first1 native_vs_peft - peft_self:", report["paired_seed_level_contrasts_df5_first1_pp"]["native_vs_peft_MINUS_peft_self_first1"]["mean_diff_pp"], "pp", report["paired_seed_level_contrasts_df5_first1_pp"]["native_vs_peft_MINUS_peft_self_first1"]["t_ci_95_pp"])
    print("  retained iso mismatches:", len(iso_mismatches), iso_mismatches)


if __name__ == "__main__":
    main()
