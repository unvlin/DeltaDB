#!/usr/bin/env python3
"""Local CPU Smoke-Test Suite for the Round 4 Fair Production A/B Harness.

Validates:
  1. Preflight environment detector runs cleanly without network/GPU.
  2. Deterministic Zipf trace generation & SHA-256 repeatability across runs.
  3. Equal-budget arithmetic (288 MiB -> 16 full 18 MiB LoRAs vs 30 dedup / 803 states).
  4. Counterbalanced randomized A/B scheduling (equal first-position counts for 2 systems).
  5. End-to-end CPU smoke run -> per-request JSONL -> SLO P50/P95/P99 + paired 95% t/bootstrap CI.
  6. Equivalence verifier passes on matching tokens/logits AND catches injected token/logit mismatches.
  7. Preflight gate refuses Suite A / Suite B on CPU-only host with exit code 2 (no silent fallback).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyze_ab_results import analyze_jsonl, verify_output_equivalence
from fair_ab_production_harness import detect_environment, run_cpu_smoke_validation
from workload_gen import BudgetSpec, generate_batch_trace, generate_randomized_ab_schedule


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="deltadb_r4_smoke_"))
    try:
        print("=== ROUND 4 FAIR A/B HARNESS — LOCAL CPU SMOKE SUITE ===")

        # 1. Preflight
        env = detect_environment(Path("/tmp/m12"))
        assert "cuda_available" in env and "packages" in env and len(env["script_sha256"]) == 64
        print(f"[PASS] 1. Preflight: platform={env['machine']}, cuda={env['cuda_available']}, vllm={env['packages']['vllm']}, slora={env['genuine_slora_installed']}")

        # 2. Deterministic workload generation
        t1 = generate_batch_trace(n_tenants=100, alpha=1.0, batch_size=16, n_batches=12, prompt_len=1024, decode_len=32, seed=77)
        t2 = generate_batch_trace(n_tenants=100, alpha=1.0, batch_size=16, n_batches=12, prompt_len=1024, decode_len=32, seed=77)
        assert t1["trace_sha256"] == t2["trace_sha256"] and len(t1["batches"]) == 12
        print(f"[PASS] 2. Deterministic Zipf trace: sha256={t1['trace_sha256'][:16]}...")

        # 3. Equal-budget arithmetic
        b = BudgetSpec(hbm_budget_mib=288.0).to_dict()
        assert b["vllm_max_loras"] == 16
        assert b["deltadb_net_mib"] == 276.25
        assert b["deltadb_max_dedup_loras"] == 30
        assert b["deltadb_max_states"] == 803
        print(f"[PASS] 3. Equal-budget 288 MiB: vLLM=16 full LoRAs vs DeltaDB net=276.25 MiB (30 dedup / 803 states)")

        # 4. Counterbalanced randomized A/B schedule
        sched = generate_randomized_ab_schedule(["vllm_multilora", "deltadb_real"], n_rounds=10, seed=99)
        first_a = sum(1 for s in sched if s[0] == "vllm_multilora")
        first_b = sum(1 for s in sched if s[0] == "deltadb_real")
        assert first_a == 5 and first_b == 5
        print(f"[PASS] 4. Counterbalanced randomized schedule (10 rounds): first_counts=({first_a}, {first_b})")

        # 5. End-to-end CPU smoke run + paired CI analyzer
        res = run_cpu_smoke_validation(tmp / "smoke_out", n_rounds=8)
        an = res["analysis"]
        assert an["is_smoke_test"] is True
        assert an["total_records"] == 64
        assert an["equivalence"]["passed"] is True
        assert an["equivalence"]["pairs_checked"] == 32
        assert len(an["paired_comparisons"]) == 1
        print(f"[PASS] 5. End-to-end CPU smoke run: records={an['total_records']}, pairs_checked={an['equivalence']['pairs_checked']}, equiv=PASS, is_smoke_test=True")

        # 6. Intentional equivalence mismatch detection (target a candidate non-ref record)
        recs = [json.loads(l) for l in (tmp / "smoke_out" / "smoke_per_request.jsonl").read_text().splitlines() if l.strip()]
        cand_idx = next(i for i, r in enumerate(recs) if r["system"] != "vllm_multilora_smoke_mock")
        recs_bad_tok = [dict(r) for r in recs]
        recs_bad_tok[cand_idx]["token_ids"] = [999, 999]
        eq_bad_tok = verify_output_equivalence(recs_bad_tok, ref_system="vllm_multilora_smoke_mock")
        assert eq_bad_tok["passed"] is False and eq_bad_tok["token_mismatches"] == 1

        recs_bad_logit = [dict(r) for r in recs]
        recs_bad_logit[cand_idx]["max_logit_diff"] = 0.25
        eq_bad_logit = verify_output_equivalence(recs_bad_logit, ref_system="vllm_multilora_smoke_mock", max_logit_tol=0.01)
        assert eq_bad_logit["passed"] is False and eq_bad_logit["logit_violations"] == 1
        print(f"[PASS] 6. Mismatch injection caught: token_mismatches={eq_bad_tok['token_mismatches']}, logit_violations={eq_bad_logit['logit_violations']}")

        # 7. Preflight gate refuses GPU suites cleanly on CPU-only host
        if not env["ready_for_suite_a_vllm_ab"]:
            proc = subprocess.run(
                [sys.executable, str(HERE / "fair_ab_production_harness.py"), "--mode", "suite_a_vllm_ab"],
                capture_output=True, text=True,
            )
            assert proc.returncode == 2 and "PREFLIGHT_BLOCKED_SUITE_A" in proc.stdout
            print("[PASS] 7. GPU preflight gate cleanly blocks Suite A on CPU-only host (rc=2, no silent fallback)")

        print("\n=== ALL 7 ROUND 4 HARNESS SMOKE CHECKS PASSED ===")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
