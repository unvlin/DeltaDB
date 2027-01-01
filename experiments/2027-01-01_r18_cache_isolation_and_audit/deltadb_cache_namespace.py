#!/usr/bin/env python3
"""DeltaDB R18: Safe Compiler-Cache Namespacing & Fail-Closed Mode/Fallback Controller.

Addresses the suspected vLLM 0.12.0 `torch_compile_cache` key collision observed in R17
(where GPU 1 loaded compiled graph key `1599d9eb29` after a prior `r13_splitk1` run and
recorded 520/576 cross-loader agreement on Qwen3-4B, whereas GPU 0 compiled fresh and
achieved 576/576).

Safety & Scope Guarantees:
  1. Never deletes, clears, or mutates any external user cache (e.g., `~/.cache` or
     `/root/.cache`). Always allocates a fresh, isolated per-run cache root under a
     dedicated caller-provided base directory.
  2. Computes a deterministic SHA-256 namespace key over:
       (mode, lora_bi_mode, ordered_split_k, use_gdc, expand_bn, expand_stages,
        vllm_batch_invariant, attention_backend, model_id, torch_version,
        vllm_version, triton_version, overlay_source_sha256, gpu_arch_tag).
  3. Records all relevant env vars, physical GPU metadata (index/UUID/name/driver),
     and compile cache paths into an auditable JSON manifest.
  4. Fail-closed verification & optional scoped fallback:
       - Default policy (`allow_splitk1_fallback=False`) fails closed with
         `CacheNamespaceMismatchError` or `DispatchVerificationError` if the active
         cache namespace or runtime custom-op dispatch does not match the requested mode.
       - Opt-in fallback (`allow_splitk1_fallback=True`) selects `r13_splitk1` ONLY
         within its verified scope (`vllm_batch_invariant=True`,
         `attention_backend=="FLASH_ATTN"`, `lora_rank<=16`, Hopper `sm_90`); any
         out-of-scope request raises `UnsupportedFallbackScopeError`.
       - Live GPU execution of the fallback transition itself is UNTESTED in R18
         and explicitly marked as such in emitted metadata.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


class CacheNamespaceMismatchError(RuntimeError):
    """Raised fail-closed when active cache root does not match expected namespace."""


class DispatchVerificationError(RuntimeError):
    """Raised fail-closed when expected custom-op dispatch is not confirmed at runtime."""


class UnsupportedFallbackScopeError(ValueError):
    """Raised when fallback to r13_splitk1 is requested outside its verified scope."""


@dataclass(frozen=True)
class CompileCacheSpec:
    mode: str
    lora_bi_mode: str
    ordered_split_k: int
    use_gdc: int
    expand_bn: int
    expand_stages: int
    vllm_batch_invariant: int
    attention_backend: str
    model_id: str
    torch_version: str
    vllm_version: str
    triton_version: str
    overlay_source_sha256: str
    gpu_arch_tag: str

    def namespace_key(self) -> str:
        canonical = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:20]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def query_physical_gpu_metadata(cuda_visible_devices: Optional[str] = None) -> Dict[str, Any]:
    """Read-only physical GPU metadata snapshot via nvidia-smi (graceful CPU fallback)."""
    vis = cuda_visible_devices if cuda_visible_devices is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "")
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=3.0,
        )
        if res.returncode == 0 and res.stdout.strip():
            rows = [line.strip() for line in res.stdout.strip().splitlines() if line.strip()]
            return {"cuda_visible_devices": vis, "nvidia_smi_rows": rows}
    except Exception:
        pass
    return {"cuda_visible_devices": vis, "nvidia_smi_rows": []}


def allocate_safe_cache_env(
    spec: CompileCacheSpec,
    base_cache_root: Path,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a fresh isolated cache directory under `base_cache_root` without
    touching or deleting any external user cache directories."""
    ns_key = spec.namespace_key()
    rid = run_id or f"run_{int(time.time() * 1000)}"
    run_cache_dir = Path(base_cache_root) / f"ns_{ns_key}" / rid
    vllm_cache = run_cache_dir / "vllm_cache"
    inductor_cache = run_cache_dir / "torchinductor"
    triton_cache = run_cache_dir / "triton"
    for d in (vllm_cache, inductor_cache, triton_cache):
        d.mkdir(parents=True, exist_ok=True)

    env_overrides = {
        "VLLM_CACHE_ROOT": str(vllm_cache),
        "TORCHINDUCTOR_CACHE_DIR": str(inductor_cache),
        "TRITON_CACHE_DIR": str(triton_cache),
        "VLLM_BATCH_INVARIANT": str(spec.vllm_batch_invariant),
        "VLLM_ATTENTION_BACKEND": spec.attention_backend,
        "DELTADB_LORA_BI_MODE": spec.lora_bi_mode,
        "DELTADB_ORDERED_SPLIT_K": str(spec.ordered_split_k),
        "DELTADB_USE_GDC": str(spec.use_gdc),
        "DELTADB_EXPAND_BN": str(spec.expand_bn),
        "DELTADB_EXPAND_STAGES": str(spec.expand_stages),
        "DELTADB_CACHE_NAMESPACE_KEY": ns_key,
    }
    record = {
        "namespace_key": ns_key,
        "run_id": rid,
        "spec": asdict(spec),
        "env_overrides": env_overrides,
        "physical_gpu_meta": query_physical_gpu_metadata(),
        "external_cache_untouched": True,
    }
    (run_cache_dir / "cache_namespace_manifest.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    return record


def verify_active_namespace_and_dispatch(
    expected_spec: CompileCacheSpec,
    active_env: Dict[str, str],
    ordered_op_dispatch_count: Optional[int] = None,
    allow_splitk1_fallback: bool = False,
    lora_rank: int = 16,
) -> Dict[str, Any]:
    """Fail-closed verifier for cache namespace & runtime custom-op dispatch.

    - If active `DELTADB_CACHE_NAMESPACE_KEY` or `VLLM_CACHE_ROOT` does not match
      `expected_spec.namespace_key()`, raises `CacheNamespaceMismatchError` (unless
      `allow_splitk1_fallback=True` within proven scope).
    - If `expected_spec.lora_bi_mode == "ordered"` and `ordered_op_dispatch_count == 0`,
      raises `DispatchVerificationError` (or returns scoped `r13_splitk1` fallback plan
      when explicitly enabled within proven scope).
    """
    exp_key = expected_spec.namespace_key()
    act_key = active_env.get("DELTADB_CACHE_NAMESPACE_KEY", "")
    act_vllm_root = active_env.get("VLLM_CACHE_ROOT", "")

    ns_ok = (act_key == exp_key) and (f"ns_{exp_key}" in act_vllm_root)
    dispatch_ok = True
    if expected_spec.lora_bi_mode == "ordered" and ordered_op_dispatch_count is not None:
        dispatch_ok = ordered_op_dispatch_count > 0

    if ns_ok and dispatch_ok:
        return {
            "verified": True,
            "selected_mode": expected_spec.mode,
            "fallback_triggered": False,
            "namespace_key": exp_key,
            "ordered_op_dispatch_count": ordered_op_dispatch_count,
        }

    reason = []
    if not ns_ok:
        reason.append(f"namespace mismatch (expected ns_{exp_key}, got key={act_key!r}, root={act_vllm_root!r})")
    if not dispatch_ok:
        reason.append(f"ordered custom-op dispatch count was {ordered_op_dispatch_count} (expected > 0)")
    reason_str = "; ".join(reason)

    if not allow_splitk1_fallback:
        if not ns_ok:
            raise CacheNamespaceMismatchError(f"Fail-closed: {reason_str}")
        raise DispatchVerificationError(f"Fail-closed: {reason_str}")

    # Opt-in fallback to r13_splitk1 strictly within its verified scope
    in_proven_scope = (
        expected_spec.vllm_batch_invariant == 1
        and expected_spec.attention_backend == "FLASH_ATTN"
        and lora_rank <= 16
        and expected_spec.gpu_arch_tag in ("sm_90", "H100_sm_90")
    )
    if not in_proven_scope:
        raise UnsupportedFallbackScopeError(
            f"Cannot fallback to r13_splitk1 outside proven scope (BI={expected_spec.vllm_batch_invariant}, "
            f"attn={expected_spec.attention_backend}, rank={lora_rank}, arch={expected_spec.gpu_arch_tag}); "
            f"trigger={reason_str}"
        )

    return {
        "verified": False,
        "selected_mode": "r13_splitk1",
        "fallback_triggered": True,
        "fallback_reason": reason_str,
        "fallback_live_gpu_execution_tested": False,
        "fallback_scope_note": "Proven on H100 sm_90 with VLLM_BATCH_INVARIANT=1, FLASH_ATTN, rank<=16; live fallback transition untested in R18.",
    }
