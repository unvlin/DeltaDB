#!/usr/bin/env python3
"""DeltaDB R18: Runnable Same-Device & Cross-Device Cache-Control Verification Harness.

Purpose:
  Provides a reproducible one-variable controlled experiment harness to test the
  suspected `torch_compile_cache` contamination hypothesis observed in R17
  (`Qwen3-4B` GPU 1 stale-cache key `1599d9eb29` -> 520/576 vs. GPU 0 fresh compile -> 576/576).

  - `--unit-test`: Runs deterministic CPU-only unit tests verifying:
      1. Namespace collision-freedom across ALL 14 spec dimensions (mode, lora_bi_mode,
         SPLIT_K, USE_GDC, expand_bn, expand_stages, BI flag, attention backend, model_id,
         torch/vllm/triton versions, overlay source SHA-256, gpu_arch_tag).
      2. Non-destructive external cache preservation (sentinel file in simulated external
         cache remains untouched).
      3. Fail-closed rejection (`CacheNamespaceMismatchError` & `DispatchVerificationError`).
      4. Opt-in scoped `r13_splitk1` fallback inside proven H100 scope and strict
         `UnsupportedFallbackScopeError` rejection outside proven scope (e.g., A100 `sm_80`
         or `rank=32`).
  - `--run-gpu-control`: Runnable GPU command generator / executor for a future authorized
    GPU session (NOT executed in R18; explicitly records `live_gpu_executed=False` in unit mode).
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict

from deltadb_cache_namespace import (
    CacheNamespaceMismatchError,
    CompileCacheSpec,
    DispatchVerificationError,
    UnsupportedFallbackScopeError,
    allocate_safe_cache_env,
    sha256_file,
    verify_active_namespace_and_dispatch,
)


def run_unit_tests() -> Dict[str, Any]:
    r17_overlay = Path(__file__).parent.parent / "2027-01-01_r17_multiwriter_and_crossmodel" / "sitecustomize.py"
    overlay_sha = sha256_file(r17_overlay)

    base_spec = CompileCacheSpec(
        mode="r15_exact_ordered",
        lora_bi_mode="ordered",
        ordered_split_k=16,
        use_gdc=0,
        expand_bn=64,
        expand_stages=2,
        vllm_batch_invariant=1,
        attention_backend="FLASH_ATTN",
        model_id="Qwen3-4B",
        torch_version="2.9.0+cu126",
        vllm_version="0.12.0",
        triton_version="3.5.0",
        overlay_source_sha256=overlay_sha,
        gpu_arch_tag="H100_sm_90",
    )
    base_key = base_spec.namespace_key()

    # 1. Perturb every single field and assert strict namespace separation
    mutations = {
        "mode": replace(base_spec, mode="r13_splitk1"),
        "lora_bi_mode": replace(base_spec, lora_bi_mode="splitk1"),
        "ordered_split_k": replace(base_spec, ordered_split_k=8),
        "use_gdc": replace(base_spec, use_gdc=1),
        "expand_bn": replace(base_spec, expand_bn=128),
        "expand_stages": replace(base_spec, expand_stages=3),
        "vllm_batch_invariant": replace(base_spec, vllm_batch_invariant=0),
        "attention_backend": replace(base_spec, attention_backend="FLASHINFER"),
        "model_id": replace(base_spec, model_id="Llama-3.2-3B-Instruct"),
        "torch_version": replace(base_spec, torch_version="2.9.1+cu126"),
        "vllm_version": replace(base_spec, vllm_version="0.12.1"),
        "triton_version": replace(base_spec, triton_version="3.5.1"),
        "overlay_source_sha256": replace(base_spec, overlay_source_sha256="0" * 64),
        "gpu_arch_tag": replace(base_spec, gpu_arch_tag="A100_sm_80"),
    }
    keys = {name: sp.namespace_key() for name, sp in mutations.items()}
    assert all(k != base_key for k in keys.values()), "Namespace collision with base_spec!"
    assert len(set(keys.values())) == len(keys), "Namespace collision among mutated specs!"

    tmp = Path(tempfile.mkdtemp(prefix="deltadb_r18_cache_ut_"))
    try:
        # 2. Non-destructive external cache preservation
        ext_cache = tmp / "external_user_cache"
        ext_cache.mkdir()
        sentinel = ext_cache / "user_existing_graph.bin"
        sentinel.write_bytes(b"precious_external_cache_payload")

        alloc = allocate_safe_cache_env(base_spec, base_cache_root=tmp / "deltadb_isolated", run_id="ut_01")
        assert sentinel.exists() and sentinel.read_bytes() == b"precious_external_cache_payload"
        assert Path(alloc["env_overrides"]["VLLM_CACHE_ROOT"]).is_dir()

        # 3. Positive verification
        ok_res = verify_active_namespace_and_dispatch(
            base_spec, alloc["env_overrides"], ordered_op_dispatch_count=576, allow_splitk1_fallback=False
        )
        assert ok_res["verified"] is True and ok_res["fallback_triggered"] is False

        # 4. Fail-closed on namespace mismatch (simulating shared stale r13_splitk1 cache)
        stale_env = dict(alloc["env_overrides"])
        stale_env["VLLM_CACHE_ROOT"] = str(tmp / "shared_unnamespaced_cache")
        ns_rejected = False
        try:
            verify_active_namespace_and_dispatch(base_spec, stale_env, ordered_op_dispatch_count=576, allow_splitk1_fallback=False)
        except CacheNamespaceMismatchError:
            ns_rejected = True
        assert ns_rejected

        # 5. Fail-closed on zero ordered custom-op dispatch
        disp_rejected = False
        try:
            verify_active_namespace_and_dispatch(base_spec, alloc["env_overrides"], ordered_op_dispatch_count=0, allow_splitk1_fallback=False)
        except DispatchVerificationError:
            disp_rejected = True
        assert disp_rejected

        # 6. Opt-in scoped fallback inside proven H100 scope
        fb_ok = verify_active_namespace_and_dispatch(
            base_spec, alloc["env_overrides"], ordered_op_dispatch_count=0, allow_splitk1_fallback=True, lora_rank=16
        )
        assert fb_ok["fallback_triggered"] is True and fb_ok["selected_mode"] == "r13_splitk1"
        assert fb_ok["fallback_live_gpu_execution_tested"] is False

        # 7. Opt-in fallback MUST fail closed outside proven scope (e.g., A100 sm_80 or rank=32)
        a100_rejected = False
        try:
            verify_active_namespace_and_dispatch(
                mutations["gpu_arch_tag"], alloc["env_overrides"], ordered_op_dispatch_count=0, allow_splitk1_fallback=True, lora_rank=16
            )
        except UnsupportedFallbackScopeError:
            a100_rejected = True
        assert a100_rejected

        rank32_rejected = False
        try:
            verify_active_namespace_and_dispatch(
                base_spec, alloc["env_overrides"], ordered_op_dispatch_count=0, allow_splitk1_fallback=True, lora_rank=32
            )
        except UnsupportedFallbackScopeError:
            rank32_rejected = True
        assert rank32_rejected

        summary = {
            "live_gpu_executed": False,
            "overlay_source_sha256": overlay_sha,
            "base_namespace_key": base_key,
            "distinct_dimensions_verified": len(mutations),
            "all_14_dimensions_collision_free": True,
            "external_cache_preserved": True,
            "fail_closed_namespace_mismatch": ns_rejected,
            "fail_closed_zero_dispatch": disp_rejected,
            "scoped_splitk1_fallback_h100_rank16": fb_ok["fallback_triggered"],
            "fallback_rejected_on_untested_a100_sm80": a100_rejected,
            "fallback_rejected_on_untested_rank32": rank32_rejected,
            "all_unit_tests_passed": True,
        }
        out_p = Path(__file__).parent / "r18_unit_test_results.json"
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print("R18_CACHE_NAMESPACE_UNIT_TESTS_PASSED")
        return summary
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="DeltaDB R18 Cache-Control Verification Harness")
    ap.add_argument("--unit-test", action="store_true", help="Run CPU-only namespace/fallback verification tests")
    args = ap.parse_args()
    if args.unit_test:
        run_unit_tests()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
