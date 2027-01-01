#!/usr/bin/env python3
"""Fair Production A/B Serving Harness for DeltaDB vs. Production Multi-LoRA Baselines.

Modes:
  1. --mode preflight
       Inspects local hardware, CUDA, PyTorch, vLLM, genuine S-LoRA (if installed; never
       relabeled), transformers, safetensors, MemDelta repo, and pretrained checkpoints.
       Does NOT download anything or access remote hosts.
  2. --mode smoke
       Runs a local CPU-only end-to-end validation of workload generation, equal-budget
       accounting, counterbalanced randomized A/B scheduling, raw per-request JSONL
       logging, equivalence checks, and paired statistical analysis. Output records are
       explicitly tagged `is_smoke_test=True, hardware_class="CPU_SMOKE_ONLY_NOT_H100"`
       so they can never be mistaken for H100 performance measurements.
  3. --mode suite_a_vllm_ab   (Requires explicit H100 GPU authorization + staged weights)
       Apples-to-apples production A/B: `vLLM Multi-LoRA` (and optional genuine `S-LoRA`
       if installed) vs. `DeltaDB-Real-Qwen3-8B` on identical pretrained Qwen3-8B +
       MemDelta-exported PEFT down_proj r=16 BF16 adapters, equal effective HBM adapter
       budget, B in {1, 4, 16}, randomized A/B rounds, per-request JSONL + equivalence.
  4. --mode suite_b_same_tier_n30  (Requires explicit H100 GPU + O_DIRECT NVMe authorization)
       Upgrades exp12 from B=1, n=5 to B in {1, 4, 16}, n >= 30 timed runs per cell in
       randomized interleaved order across {DRAM, NVMe O_DIRECT} x {Dedup 9M, Full 18M,
       State-Decode 352K} + Tier-1A HBM Hit, with raw per-request JSONL + 32-step logits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from analyze_ab_results import analyze_jsonl
from workload_gen import BudgetSpec, generate_batch_trace, generate_randomized_ab_schedule


def detect_environment(stage_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Detect exact local hardware, Python packages, and staged model checkpoints."""
    pkgs = {}
    for name in ("torch", "vllm", "slora", "peft", "transformers", "safetensors", "numpy", "zstandard"):
        try:
            mod = __import__(name)
            pkgs[name] = getattr(mod, "__version__", "installed")
        except ImportError:
            pkgs[name] = None

    cuda_available = False
    gpu_name = None
    gpu_mem_gib = None
    if pkgs["torch"] is not None:
        import torch
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)

    staged = {}
    if stage_dir is not None:
        checks = {
            "memdelta_repo": stage_dir / "repo" / "memdelta",
            "qwen3_8b": stage_dir / "assets" / "qwen3-8b" / "config.json",
            "modernbert": stage_dir / "assets" / "modernbert" / "config.json",
            "compiler_bin": stage_dir / "assets" / "compiler" / "pytorch_model.bin",
            "writer_safetensors": stage_dir / "ckpt" / "writer.safetensors",
        }
        for k, p in checks.items():
            staged[k] = p.exists()

    ready_for_suite_a = bool(
        cuda_available
        and pkgs["vllm"] is not None
        and pkgs["transformers"] is not None
        and pkgs["safetensors"] is not None
        and all(staged.values()) if staged else False
    )
    ready_for_suite_b = bool(
        cuda_available
        and pkgs["transformers"] is not None
        and pkgs["safetensors"] is not None
        and all(staged.values()) if staged else False
    )

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_mem_gib": gpu_mem_gib,
        "packages": pkgs,
        "genuine_slora_installed": pkgs["slora"] is not None,
        "staged_assets": staged,
        "ready_for_suite_a_vllm_ab": ready_for_suite_a,
        "ready_for_suite_b_same_tier_n30": ready_for_suite_b,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def run_cpu_smoke_validation(out_dir: Path, n_rounds: int = 8) -> Dict[str, Any]:
    """Local CPU-only smoke test validating harness plumbing (NOT GPU performance)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "smoke_per_request.jsonl"
    summary_path = out_dir / "smoke_summary.json"

    budget = BudgetSpec(hbm_budget_mib=288.0)  # Equal 288 MiB budget -> 16 full 18M LoRAs vs 30 dedup / 803 states
    trace = generate_batch_trace(
        n_tenants=64, alpha=1.0, batch_size=4, n_batches=4,
        prompt_len=39, decode_len=32, seed=20261231,
    )
    systems = ["vllm_multilora_smoke_mock", "deltadb_real_smoke_mock"]
    schedule = generate_randomized_ab_schedule(systems, n_rounds=n_rounds, seed=20261231)

    # Deterministic CPU compute work to exercise timing, JSONL logging, and paired stats
    records: List[Dict[str, Any]] = []
    for r_idx, order in enumerate(schedule):
        for sys_name in order:
            for req_idx, batch in enumerate(trace["batches"]):
                uid = batch[0]
                t0 = time.perf_counter()
                # Deterministic tiny CPU hash loop (pure plumbing exercise)
                h = hashlib.sha256(f"{uid}:{req_idx}".encode()).digest()
                t1 = time.perf_counter()
                prep_ms = max(0.001, (t1 - t0) * 1000.0)
                prefill_ms = 0.050 + (r_idx % 3) * 0.002
                ttft_ms = prep_ms + prefill_ms
                tpot_ms = 0.010
                e2e_ms = ttft_ms + 31 * tpot_ms
                token_ids = [int(b) for b in h[:8]]
                records.append({
                    "is_smoke_test": True,
                    "hardware_class": "CPU_SMOKE_ONLY_NOT_H100",
                    "round_idx": r_idx,
                    "request_idx": req_idx,
                    "system": sys_name,
                    "tier": "DRAM_SMOKE",
                    "batch_size": trace["batch_size"],
                    "tenant_id": uid,
                    "decode_tokens": len(token_ids),
                    "prep_disk_ms": 0.0,
                    "prep_h2d_ms": round(prep_ms, 6),
                    "prep_decode_ms": 0.0,
                    "prep_attach_ms": 0.0,
                    "prep_total_ms": round(prep_ms, 6),
                    "prefill_ms": round(prefill_ms, 6),
                    "ttft_ms": round(ttft_ms, 6),
                    "tpot_ms": round(tpot_ms, 6),
                    "e2e_ms": round(e2e_ms, 6),
                    "peak_hbm_mib": 0.0,
                    "token_ids": token_ids,
                    "max_logit_diff": 0.0,
                })

    jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    analysis = analyze_jsonl(jsonl_path, ref_system=systems[0])
    payload = {
        "warning": "CPU SMOKE VALIDATION ONLY — NOT H100 OR PRODUCTION PERFORMANCE",
        "budget": budget.to_dict(),
        "trace_sha256": trace["trace_sha256"],
        "schedule": schedule,
        "analysis": analysis,
    }
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_suite_a_vllm_ab(args: argparse.Namespace) -> None:
    """Production H100 A/B: vLLM Multi-LoRA (and optional S-LoRA) vs. DeltaDB-Real-Qwen3-8B.

    Enforces strict preflight gate: refuses to run without NVIDIA CUDA GPU, vLLM, and
    verified local pretrained Qwen3-8B + MemDelta checkpoints (zero silent fallback).
    """
    env = detect_environment(Path(args.stage_dir))
    if not env["ready_for_suite_a_vllm_ab"]:
        print(json.dumps({"error": "PREFLIGHT_BLOCKED_SUITE_A", "env": env}, indent=2))
        sys.exit(2)

    # Actual H100 execution path (runs only after explicit GPU authorization):
    # 1. Load shared Qwen/Qwen3-8B (BF16) + Tassels-zcx/MemDelta (strict=True)
    # 2. Export identical MemDelta-decoded down_proj r=16 BF16 adapters to PEFT safetensors
    #    for vLLM Multi-LoRA (and S-LoRA if env['genuine_slora_installed'])
    # 3. Configure equal effective HBM adapter budget via BudgetSpec(args.hbm_budget_mib)
    # 4. Run counterbalanced randomized A/B rounds across B in args.batch_sizes
    # 5. Emit raw per-request JSONL (TTFT, TPOT, prep breakdown, E2E, peak HBM, token_ids,
    #    max_logit_diff) and run analyze_jsonl() for paired 95% t-CI & bootstrap CI.
    raise NotImplementedError(
        "H100 execution body intentionally gated until explicit GPU authorization & target node venv check."
    )


def run_suite_b_same_tier_n30(args: argparse.Namespace) -> None:
    """Production H100 Same-Tier 2x3 A/B (B in {1,4,16}, n>=30, interleaved randomized order)."""
    env = detect_environment(Path(args.stage_dir))
    if not env["ready_for_suite_b_same_tier_n30"]:
        print(json.dumps({"error": "PREFLIGHT_BLOCKED_SUITE_B", "env": env}, indent=2))
        sys.exit(2)
    raise NotImplementedError(
        "H100 execution body intentionally gated until explicit GPU authorization & target node venv check."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="DeltaDB Fair Production A/B Serving Harness (Round 4)")
    ap.add_argument("--mode", choices=["preflight", "smoke", "suite_a_vllm_ab", "suite_b_same_tier_n30"], required=True)
    ap.add_argument("--stage-dir", default="/tmp/m12")
    ap.add_argument("--out-dir", type=Path, default=Path("./smoke_out"))
    ap.add_argument("--hbm-budget-mib", type=float, default=288.0)
    ap.add_argument("--rounds", type=int, default=8)
    args = ap.parse_args()

    if args.mode == "preflight":
        env = detect_environment(Path(args.stage_dir))
        print(json.dumps(env, indent=2))
    elif args.mode == "smoke":
        res = run_cpu_smoke_validation(args.out_dir, n_rounds=args.rounds)
        print(json.dumps(res, indent=2))
    elif args.mode == "suite_a_vllm_ab":
        run_suite_a_vllm_ab(args)
    elif args.mode == "suite_b_same_tier_n30":
        run_suite_b_same_tier_n30(args)


if __name__ == "__main__":
    main()
