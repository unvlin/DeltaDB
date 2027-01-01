#!/usr/bin/env python3
"""Statistical SLO, Paired-CI, Bootstrap & Output-Equivalence Analyzer for Fair A/B JSONL Logs.

Reads raw per-request JSONL records produced by `fair_ab_production_harness.py` and computes:
  - Per-system / per-tier / per-batch-size P50, P95, P99, mean, sample SD (ddof=1), min, max
  - Request throughput (req/s) and decode token throughput (tok/s)
  - Paired differences (A - B) with 95% Student-t CI and 10,000-resample paired bootstrap CI
  - Output equivalence verification (token exact-match rate & max logit diff across decode steps)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


# Two-sided 95% Student-t critical values for df = 1..30, plus normal fallback for df > 30
T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
    22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
    29: 2.045, 30: 2.042,
}


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 100])."""
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def summarize_metric(values: Sequence[float]) -> Dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n": 0}
    mean_v = statistics.mean(values)
    sd_v = statistics.stdev(values) if n >= 2 else 0.0
    return {
        "n": n,
        "mean": round(mean_v, 4),
        "sd_ddof1": round(sd_v, 4),
        "p50": round(percentile(values, 50.0), 4),
        "p95": round(percentile(values, 95.0), 4),
        "p99": round(percentile(values, 99.0), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def paired_ci(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    n_boot: int = 10000,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """Compute paired difference (A - B) mean, 95% Student-t CI, and paired bootstrap CI."""
    if len(a_vals) != len(b_vals) or len(a_vals) < 2:
        raise ValueError(f"Need matched pairs with n>=2, got {len(a_vals)} vs {len(b_vals)}")
    diffs = [float(a) - float(b) for a, b in zip(a_vals, b_vals)]
    n = len(diffs)
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs)
    se_d = sd_d / math.sqrt(n)
    t_crit = T_CRIT_95.get(n - 1, 1.960)
    t_lo = mean_d - t_crit * se_d
    t_hi = mean_d + t_crit * se_d

    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    b_lo = percentile(boot_means, 2.5)
    b_hi = percentile(boot_means, 97.5)

    return {
        "n_pairs": n,
        "mean_diff_a_minus_b": round(mean_d, 4),
        "sd_diff_ddof1": round(sd_d, 4),
        "t_ci_95": [round(t_lo, 4), round(t_hi, 4)],
        "bootstrap_ci_95": [round(b_lo, 4), round(b_hi, 4)],
        "ci_excludes_zero_t": bool(t_lo > 0.0 or t_hi < 0.0),
        "ci_excludes_zero_boot": bool(b_lo > 0.0 or b_hi < 0.0),
    }


def verify_output_equivalence(
    records: Sequence[Dict[str, Any]],
    ref_system: str,
    max_logit_tol: float = 1e-2,
) -> Dict[str, Any]:
    """Check per-request token exact match and max logit diff against reference system."""
    by_key: Dict[Tuple[int, int, str, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in records:
        key = (int(r["round_idx"]), int(r["request_idx"]), str(r["tier"]), int(r["batch_size"]))
        by_key[key][str(r["system"])] = r

    checked = 0
    token_mismatches = 0
    logit_violations = 0
    worst_logit_diff = 0.0
    for key, sys_map in by_key.items():
        if ref_system not in sys_map:
            continue
        ref = sys_map[ref_system]
        ref_tokens = ref.get("token_ids", [])
        for sname, rec in sys_map.items():
            if sname == ref_system:
                continue
            checked += 1
            if rec.get("token_ids", []) != ref_tokens:
                token_mismatches += 1
            ld = float(rec.get("max_logit_diff", 0.0))
            worst_logit_diff = max(worst_logit_diff, ld)
            if ld > max_logit_tol:
                logit_violations += 1

    return {
        "ref_system": ref_system,
        "pairs_checked": checked,
        "token_mismatches": token_mismatches,
        "logit_violations": logit_violations,
        "worst_max_logit_diff": round(worst_logit_diff, 6),
        "passed": bool(checked > 0 and token_mismatches == 0 and logit_violations == 0),
    }


def analyze_jsonl(jsonl_path: Path, ref_system: str = "") -> Dict[str, Any]:
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"No records in {jsonl_path}")

    groups: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    systems_seen = set()
    for r in records:
        systems_seen.add(str(r["system"]))
        groups[(str(r["system"]), str(r["tier"]), int(r["batch_size"]))].append(r)

    summary_groups: Dict[str, Any] = {}
    for (sys_name, tier, bs), recs in sorted(groups.items()):
        total_e2e_s = sum(float(x["e2e_ms"]) for x in recs) / 1000.0
        total_dec_toks = sum(int(x.get("decode_tokens", len(x.get("token_ids", [])))) for x in recs)
        gkey = f"{sys_name}|{tier}|B={bs}"
        summary_groups[gkey] = {
            "system": sys_name,
            "tier": tier,
            "batch_size": bs,
            "n_requests": len(recs),
            "prep_ms": summarize_metric([float(x["prep_total_ms"]) for x in recs]),
            "prefill_ms": summarize_metric([float(x["prefill_ms"]) for x in recs]),
            "ttft_ms": summarize_metric([float(x["ttft_ms"]) for x in recs]),
            "tpot_ms": summarize_metric([float(x["tpot_ms"]) for x in recs]),
            "e2e_ms": summarize_metric([float(x["e2e_ms"]) for x in recs]),
            "peak_hbm_mib_max": round(max(float(x.get("peak_hbm_mib", 0.0)) for x in recs), 2),
            "req_per_sec": round(len(recs) / total_e2e_s, 3) if total_e2e_s > 0 else 0.0,
            "decode_tok_per_sec": round(total_dec_toks / total_e2e_s, 3) if total_e2e_s > 0 else 0.0,
        }

    # Paired comparisons across shared (tier, batch_size)
    paired_out: Dict[str, Any] = {}
    by_tb: Dict[Tuple[str, int], Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_tb[(str(r["tier"]), int(r["batch_size"]))][str(r["system"])].append(r)

    for (tier, bs), smap in sorted(by_tb.items()):
        snames = sorted(smap.keys())
        for i in range(len(snames)):
            for j in range(i + 1, len(snames)):
                sa, sb = snames[i], snames[j]
                map_a = {(int(r["round_idx"]), int(r["request_idx"])): r for r in smap[sa]}
                map_b = {(int(r["round_idx"]), int(r["request_idx"])): r for r in smap[sb]}
                common = sorted(set(map_a.keys()) & set(map_b.keys()))
                if len(common) >= 2:
                    pkey = f"{sa}_vs_{sb}|{tier}|B={bs}"
                    paired_out[pkey] = {
                        "ttft_ms": paired_ci(
                            [float(map_a[k]["ttft_ms"]) for k in common],
                            [float(map_b[k]["ttft_ms"]) for k in common],
                        ),
                        "prep_ms": paired_ci(
                            [float(map_a[k]["prep_total_ms"]) for k in common],
                            [float(map_b[k]["prep_total_ms"]) for k in common],
                        ),
                    }

    if not ref_system:
        ref_system = sorted(systems_seen)[0]
    equiv = verify_output_equivalence(records, ref_system=ref_system)

    return {
        "input_jsonl": str(jsonl_path.name),
        "total_records": len(records),
        "is_smoke_test": any(bool(r.get("is_smoke_test", False)) for r in records),
        "groups": summary_groups,
        "paired_comparisons": paired_out,
        "equivalence": equiv,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze Fair A/B JSONL per-request logs")
    ap.add_argument("--jsonl", required=True, type=Path)
    ap.add_argument("--ref-system", default="")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    res = analyze_jsonl(args.jsonl, ref_system=args.ref_system)
    txt = json.dumps(res, indent=2)
    if args.out is not None:
        args.out.write_text(txt + "\n", encoding="utf-8")
    else:
        print(txt)


if __name__ == "__main__":
    main()
