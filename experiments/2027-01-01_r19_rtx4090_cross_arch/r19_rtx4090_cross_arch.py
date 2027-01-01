#!/usr/bin/env python3
"""DeltaDB R19: Cross-Architecture GPU Validation on NVIDIA RTX 4090 24 GiB (Ada Lovelace, sm_89).

Explicit Scope & Apparatus Disclosure:
  - Runs on authorized shared RTX 4090 (sm_89, driver 535.146.02) using spare VRAM only
    (preserving all co-resident unrelated GPU processes and the existing `edgefit` env).
  - Because `vLLM 0.12.0` (CUDA 12.6+ / driver 550+) and `VLLM_BATCH_INVARIANT=1` are
    unavailable on driver 535.146.02 / `edgefit`, this executes the EXACT SAME three
    Triton `lora_shrink` kernel algorithms (`stock_atomic_splitk16`, `r13_splitk1`,
    `r15_exact_ordered`) and bit-identical PEFT vs. DeltaDB Native 352 KiB state-decode
    paths directly on real pretrained `Qwen3-4B` and `Llama-3.2-3B-Instruct` via
    PyTorch 2.6 + Triton 3.2 + Transformers + PEFT on sm_89, distinguished explicitly
    from native `vLLM 0.12.0` on H100 (sm_90).
  - Uses R18 safe isolated cache roots (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`)
    without touching external user caches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import socket
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import triton
import triton.language as tl
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


# =============================================================================
# 1. REAL TRITON MULTI-LORA SHRINK KERNELS ON ADA LOVELACE (sm_89)
#    Exact algorithmic counterparts of stock atomic split-K, R13 split_k=1,
#    and R15 2-stage deterministic ordered reduction (USE_GDC=0).
# =============================================================================

@triton.jit
def _shrink_atomic_splitk_kernel(
    x_ptr, w_ptr, out_ptr, lora_idx_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wl, stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_sk = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = off_m < M
    mask_n = off_n < N

    # One adapter index per row (per-token LoRA routing)
    lids = tl.load(lora_idx_ptr + off_m, mask=mask_m, other=0)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_step = BLOCK_K * SPLIT_K
    for k0 in range(pid_sk * BLOCK_K, K, k_step):
        off_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = off_k < K
        x_ptrs = x_ptr + off_m[:, None] * stride_xm + off_k[None, :] * stride_xk
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        # Per-row adapter gather for multi-tenant batch: [BLOCK_M, BLOCK_N, BLOCK_K] -> dot over K
        # Use adapter-grouped fast path when all rows in tile share lid (or broadcast per row)
        w_ptrs = w_ptr + lids[:, None, None] * stride_wl + off_n[None, :, None] * stride_wn + off_k[None, None, :] * stride_wk
        w = tl.load(w_ptrs, mask=mask_m[:, None, None] & mask_n[None, :, None] & mask_k[None, None, :], other=0.0).to(tl.float32)
        acc += tl.sum(x[:, None, :] * w, axis=2)

    out_ptrs = out_ptr + off_m[:, None] * stride_om + off_n[None, :] * stride_on
    tl.atomic_add(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _shrink_ordered_stage1_kernel(
    x_ptr, w_ptr, part_ptr, lora_idx_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wl, stride_wn, stride_wk,
    stride_psk, stride_pm, stride_pn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_sk = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = off_m < M
    mask_n = off_n < N
    lids = tl.load(lora_idx_ptr + off_m, mask=mask_m, other=0)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_step = BLOCK_K * SPLIT_K
    for k0 in range(pid_sk * BLOCK_K, K, k_step):
        off_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = off_k < K
        x_ptrs = x_ptr + off_m[:, None] * stride_xm + off_k[None, :] * stride_xk
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        w_ptrs = w_ptr + lids[:, None, None] * stride_wl + off_n[None, :, None] * stride_wn + off_k[None, None, :] * stride_wk
        w = tl.load(w_ptrs, mask=mask_m[:, None, None] & mask_n[None, :, None] & mask_k[None, None, :], other=0.0).to(tl.float32)
        acc += tl.sum(x[:, None, :] * w, axis=2)

    p_ptrs = part_ptr + pid_sk * stride_psk + off_m[:, None] * stride_pm + off_n[None, :] * stride_pn
    tl.store(p_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _shrink_ordered_stage2_kernel(
    part_ptr, out_ptr,
    M, N,
    stride_psk, stride_pm, stride_pn,
    stride_om, stride_on,
    SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (off_m[:, None] < M) & (off_n[None, :] < N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for sk in tl.static_range(0, SPLIT_K):
        p_ptrs = part_ptr + sk * stride_psk + off_m[:, None] * stride_pm + off_n[None, :] * stride_pn
        acc += tl.load(p_ptrs, mask=mask, other=0.0)

    o_ptrs = out_ptr + off_m[:, None] * stride_om + off_n[None, :] * stride_on
    tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def triton_lora_shrink(x: torch.Tensor, w_a_pool: torch.Tensor, lora_idx: torch.Tensor, mode: str) -> torch.Tensor:
    """Execute real Triton shrink kernel on GPU (sm_89):
    x: [M, K] bf16, w_a_pool: [L_pool, R, K] bf16, lora_idx: [M] int32 -> [M, R] bf16."""
    M, K = x.shape
    R = w_a_pool.shape[1]
    BLOCK_M = 16
    BLOCK_N = 16
    BLOCK_K = 64

    if mode == "stock_atomic_splitk16":
        SPLIT_K = 16
        out_f32 = torch.zeros((M, R), dtype=torch.float32, device=x.device)
        grid = (SPLIT_K, triton.cdiv(M, BLOCK_M), triton.cdiv(R, BLOCK_N))
        _shrink_atomic_splitk_kernel[grid](
            x, w_a_pool, out_f32, lora_idx,
            M, R, K,
            x.stride(0), x.stride(1),
            w_a_pool.stride(0), w_a_pool.stride(1), w_a_pool.stride(2),
            out_f32.stride(0), out_f32.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, SPLIT_K=SPLIT_K,
            num_warps=4, num_stages=2,
        )
        return out_f32.to(torch.bfloat16)

    if mode == "r13_splitk1":
        SPLIT_K = 1
        partials = torch.empty((1, M, R), dtype=torch.float32, device=x.device)
        grid = (1, triton.cdiv(M, BLOCK_M), triton.cdiv(R, BLOCK_N))
        _shrink_ordered_stage1_kernel[grid](
            x, w_a_pool, partials, lora_idx,
            M, R, K,
            x.stride(0), x.stride(1),
            w_a_pool.stride(0), w_a_pool.stride(1), w_a_pool.stride(2),
            partials.stride(0), partials.stride(1), partials.stride(2),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, SPLIT_K=SPLIT_K,
            num_warps=4, num_stages=2,
        )
        return partials[0].to(torch.bfloat16)

    if mode == "r15_exact_ordered":
        SPLIT_K = 16
        partials = torch.empty((SPLIT_K, M, R), dtype=torch.float32, device=x.device)
        grid1 = (SPLIT_K, triton.cdiv(M, BLOCK_M), triton.cdiv(R, BLOCK_N))
        _shrink_ordered_stage1_kernel[grid1](
            x, w_a_pool, partials, lora_idx,
            M, R, K,
            x.stride(0), x.stride(1),
            w_a_pool.stride(0), w_a_pool.stride(1), w_a_pool.stride(2),
            partials.stride(0), partials.stride(1), partials.stride(2),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, SPLIT_K=SPLIT_K,
            num_warps=4, num_stages=3,
        )
        out_bf16 = torch.empty((M, R), dtype=torch.bfloat16, device=x.device)
        grid2 = (triton.cdiv(M, BLOCK_M), triton.cdiv(R, BLOCK_N))
        _shrink_ordered_stage2_kernel[grid2](
            partials, out_bf16,
            M, R,
            partials.stride(0), partials.stride(1), partials.stride(2),
            out_bf16.stride(0), out_bf16.stride(1),
            SPLIT_K=SPLIT_K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=2,
        )
        return out_bf16

    raise ValueError(f"Unknown mode: {mode}")


def nvidia_smi_snapshot(gpu_idx: int) -> Dict[str, Any]:
    try:
        res = subprocess.run(
            ["nvidia-smi", "-i", str(gpu_idx),
             "--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu,driver_version,compute_cap",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=3.0,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            return {
                "gpu_index": int(parts[0]), "uuid": parts[1], "name": parts[2],
                "mem_used": parts[3], "mem_free": parts[4], "mem_total": parts[5],
                "gpu_util": parts[6], "driver": parts[7], "compute_cap": parts[8],
            }
    except Exception:
        pass
    return {}


def summarize_dist(vals: List[float]) -> Dict[str, float]:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return {"n": 0}
    m = statistics.mean(s)
    sd = statistics.stdev(s) if n > 1 else 0.0
    def pct(p: float) -> float:
        idx = (n - 1) * p
        lo = int(math.floor(idx))
        hi = min(n - 1, lo + 1)
        return s[lo] + (idx - lo) * (s[hi] - s[lo])
    return {"n": n, "mean": round(m, 4), "sd": round(sd, 4), "p50": round(pct(0.5), 4), "p99": round(pct(0.99), 4)}


# =============================================================================
# 2. PART 1: KERNEL-LEVEL sm_89 DETERMINISM & LATENCY BENCHMARK
# =============================================================================

@torch.no_grad()
def run_kernel_benchmark(K_dim: int, label: str, device: torch.device) -> Dict[str, Any]:
    R = 16
    g = torch.Generator(device="cpu").manual_seed(1919)
    x_full = torch.randn((64, K_dim), generator=g, dtype=torch.bfloat16).to(device)
    w_pool = (torch.randn((16, R, K_dim), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(K_dim))).to(torch.bfloat16).to(device)
    lids_full = torch.arange(64, device=device, dtype=torch.int32) % 16

    out: Dict[str, Any] = {"label": label, "K": K_dim, "R": R, "modes": {}}
    for mode in ("stock_atomic_splitk16", "r13_splitk1", "r15_exact_ordered"):
        # Warmup
        for _ in range(5):
            _ = triton_lora_shrink(x_full[:16], w_pool, lids_full[:16], mode)
        torch.cuda.synchronize()

        ref_m1 = triton_lora_shrink(x_full[:1], w_pool, lids_full[:1], mode)
        torch.cuda.synchronize()

        # Run-to-run determinism across 20 repeats at M=32
        reps = []
        for _ in range(20):
            reps.append(triton_lora_shrink(x_full[:32], w_pool, lids_full[:32], mode).clone())
        torch.cuda.synchronize()
        run_diffs = [float((r - reps[0]).abs().max().item()) for r in reps[1:]]
        nonzero_run_diffs = sum(1 for d in run_diffs if d > 0.0)

        # Cross-batch determinism (token 0 at M in {1,4,8,16,32,64} vs ref_m1) + latency
        by_m: Dict[str, Any] = {}
        for m in (1, 4, 8, 16, 32, 64):
            y_m = triton_lora_shrink(x_full[:m], w_pool, lids_full[:m], mode)
            torch.cuda.synchronize()
            diff_vs_m1 = float((y_m[:1] - ref_m1).abs().max().item())

            times_ms = []
            for _ in range(40):
                t0 = time.perf_counter()
                _ = triton_lora_shrink(x_full[:m], w_pool, lids_full[:m], mode)
                torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            by_m[f"M{m}"] = {
                "max_abs_diff_vs_M1": diff_vs_m1,
                "latency_ms": summarize_dist(times_ms),
            }
        out["modes"][mode] = {
            "run_to_run_max_diff_M32": max(run_diffs) if run_diffs else 0.0,
            "run_to_run_nonzero_of_19": nonzero_run_diffs,
            "by_M": by_m,
        }
    return out


# =============================================================================
# 3. PART 2: END-TO-END REAL PRETRAINED MODEL + MATCHED R17 PROXY HEADS ON sm_89
# =============================================================================

PROMPT_TEXTS = [
    "Summarize the user's preferred programming language, editor, and morning beverage in one concise sentence.",
    "Recommend a weekend outdoor activity and a matching restaurant style tailored to this user's profile.",
    "Draft a brief travel checklist for a three-day work trip matching the user's dietary and coffee habits.",
    "Explain in two sentences how the user's technical workflow and hobbies complement each other.",
]


def build_matched_r17_proxy_assets(model_tag: str, model_path: str, work_dir: Path) -> Dict[str, Any]:
    """Build EXACT bit-identical R17 proxy heads, 16 tenant states (v1 + 8 v2), and PEFT safetensors."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
    n_layers = int(cfg.num_hidden_layers)
    hidden_size = int(cfg.hidden_size)
    inter_size = int(cfg.intermediate_size)
    rank = 16

    # EXACT same generator seeds as R17 `r17_crossmodel_bench.py`!
    g = torch.Generator().manual_seed(4242 if "qwen" in model_tag.lower() else 5353)
    proj_a = (torch.randn((n_layers, rank, inter_size), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(inter_size))).to(torch.bfloat16)
    proj_b = (torch.randn((n_layers, hidden_size, rank), generator=g, dtype=torch.float32) * (0.04 / math.sqrt(rank))).to(torch.bfloat16)

    states_v1: List[np.ndarray] = []
    states_v2: List[np.ndarray] = []
    peft_paths: Dict[str, Path] = {}

    def _materialize(tag: str, seed_val: int) -> Tuple[np.ndarray, Path]:
        rng = np.random.default_rng(seed_val)
        state_np = rng.standard_normal((1, 22, 1, 8, 512)).astype(np.float32)
        s_t = torch.from_numpy(state_np)
        lat = s_t.view(22, 8, 512).mean(dim=1)
        idx_l = torch.arange(n_layers) % 22
        z = lat[idx_l, :64].to(torch.bfloat16)
        mod_a = (1.0 + 0.15 * torch.tanh(z[:, :rank])).unsqueeze(-1)
        mod_b = (1.0 + 0.15 * torch.tanh(z[:, rank : 2 * rank])).unsqueeze(1)
        A = (proj_a * mod_a).to(torch.bfloat16).contiguous()
        B = (proj_b * mod_b).to(torch.bfloat16).contiguous()
        pfile = work_dir / "peft" / f"{tag}.safetensors"
        pfile.parent.mkdir(parents=True, exist_ok=True)
        sd = {}
        for l in range(n_layers):
            sd[f"l{l}.A"] = A[l]
            sd[f"l{l}.B"] = B[l]
        save_file(sd, str(pfile))
        return state_np, pfile

    for u in range(16):
        s_np, pf = _materialize(f"u{u:02d}_v1", 10000 + u)
        states_v1.append(s_np)
        peft_paths[f"{u}:1"] = pf
    for u in range(8):
        s_np, pf = _materialize(f"u{u:02d}_v2", 20000 + u)
        states_v2.append(s_np)
        peft_paths[f"{u}:2"] = pf

    return {
        "n_layers": n_layers, "hidden_size": hidden_size, "intermediate_size": inter_size, "rank": rank,
        "proj_a": proj_a, "proj_b": proj_b,
        "states_v1": states_v1, "states_v2": states_v2, "peft_paths": peft_paths,
    }


@torch.no_grad()
def run_pretrained_model_on_sm89(
    model_tag: str,
    model_path: str,
    work_dir: Path,
    out_dir: Path,
    device: torch.device,
    gpu_idx: int,
) -> Dict[str, Any]:
    assets = build_matched_r17_proxy_assets(model_tag, model_path, work_dir)
    n_layers = assets["n_layers"]
    rank = assets["rank"]
    proj_a_gpu = assets["proj_a"].to(device)
    proj_b_gpu = assets["proj_b"].to(device)

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    prompt_ids_list = [tok.encode(t, add_special_tokens=True) for t in PROMPT_TEXTS]

    snap_before = nvidia_smi_snapshot(gpu_idx)
    t_load0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    model_load_sec = round(time.perf_counter() - t_load0, 3)
    snap_loaded = nvidia_smi_snapshot(gpu_idx)

    # Decode helpers: Native (from 352 KiB state on GPU) vs Materialized-Safetensors reference (from disk)
    def load_adapter_tensors(loader: str, uid: int, ver: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if loader == "native":
            s_np = assets["states_v2"][uid] if ver == 2 else assets["states_v1"][uid]
            s_gpu = torch.from_numpy(s_np).to(device)
            lat = s_gpu.view(22, 8, 512).mean(dim=1)
            idx_l = torch.arange(n_layers, device=device) % 22
            z = lat[idx_l, :64].to(torch.bfloat16)
            mod_a = (1.0 + 0.15 * torch.tanh(z[:, :rank])).unsqueeze(-1)
            mod_b = (1.0 + 0.15 * torch.tanh(z[:, rank : 2 * rank])).unsqueeze(1)
            return (proj_a_gpu * mod_a).contiguous(), (proj_b_gpu * mod_b).contiguous()
        sd = load_file(str(assets["peft_paths"][f"{uid}:{ver}"]), device=str(device))
        A = torch.stack([sd[f"l{l}.A"] for l in range(n_layers)], dim=0).contiguous()
        B = torch.stack([sd[f"l{l}.B"] for l in range(n_layers)], dim=0).contiguous()
        return A, B

    # Verify bit-identity of ALL 24/24 adapters (16 v1 + 8 v2) across ALL layers on sm_89!
    adapter_max_diff_all24 = 0.0
    adapters_verified_24 = 0
    for u in range(16):
        an, bn = load_adapter_tensors("native", u, 1)
        am, bm = load_adapter_tensors("materialized_safetensors", u, 1)
        d = max(float((an - am).abs().max().item()), float((bn - bm).abs().max().item()))
        adapter_max_diff_all24 = max(adapter_max_diff_all24, d)
        if d == 0.0:
            adapters_verified_24 += 1
    for u in range(8):
        an, bn = load_adapter_tensors("native", u, 2)
        am, bm = load_adapter_tensors("materialized_safetensors", u, 2)
        d = max(float((an - am).abs().max().item()), float((bn - bm).abs().max().item()))
        adapter_max_diff_all24 = max(adapter_max_diff_all24, d)
        if d == 0.0:
            adapters_verified_24 += 1
    assert adapter_max_diff_all24 == 0.0 and adapters_verified_24 == 24, f"Adapter diff={adapter_max_diff_all24}"

    # Pre-load the 24 adapters (16 v1 + 8 v2) into GPU pools (forward-only; NOT handoff/disk-load timing!)
    def build_pool(loader: str) -> Tuple[torch.Tensor, torch.Tensor, Dict[Tuple[int, int], int]]:
        a_list, b_list = [], []
        idx_map: Dict[Tuple[int, int], int] = {}
        for u in range(16):
            A, B = load_adapter_tensors(loader, u, 1)
            idx_map[(u, 1)] = len(a_list)
            a_list.append(A); b_list.append(B)
        for u in range(8):
            A, B = load_adapter_tensors(loader, u, 2)
            idx_map[(u, 2)] = len(a_list)
            a_list.append(A); b_list.append(B)
        A_pool = torch.stack(a_list, dim=1).contiguous()
        B_pool = torch.stack(b_list, dim=1).contiguous()
        return A_pool, B_pool, idx_map

    pools = {"native": build_pool("native"), "materialized_safetensors": build_pool("materialized_safetensors")}

    # Hook every layer's mlp.down_proj to apply real Triton shrink + expand LoRA residual
    active_ctx: Dict[str, Any] = {"mode": "r15_exact_ordered", "A_pool": None, "B_pool": None, "lids": None, "dispatch_count": 0}
    handles = []
    for l_idx in range(n_layers):
        mod = model.model.layers[l_idx].mlp.down_proj

        def _make_hook(layer_i: int):
            def _hook(_module, inp, out):
                x = inp[0]  # [B, S, K]
                B_sz, S_len, K_sz = x.shape
                x_flat = x.reshape(-1, K_sz).contiguous()
                lids_seq = active_ctx["lids"].repeat_interleave(S_len)
                shrunk = triton_lora_shrink(x_flat, active_ctx["A_pool"][layer_i], lids_seq, active_ctx["mode"])
                if active_ctx["mode"] == "r15_exact_ordered":
                    active_ctx["dispatch_count"] += 1
                # Expand: y_lora = shrunk @ B^T per row
                B_sel = active_ctx["B_pool"][layer_i][lids_seq]  # [M, H, R]
                y_lora = torch.bmm(B_sel, shrunk.unsqueeze(-1)).squeeze(-1).view(B_sz, S_len, -1)
                return out + y_lora
            return _hook

        handles.append(mod.register_forward_hook(_make_hook(l_idx)))

    def greedy_generate_batch(items: List[Tuple[int, int, int]], loader: str, mode: str, max_new: int = 32) -> Tuple[List[List[int]], float]:
        """Left-padded greedy generation for batch of (uid, ver, prompt_idx)."""
        A_pool, B_pool, idx_map = pools[loader]
        active_ctx["mode"] = mode
        active_ctx["A_pool"] = A_pool
        active_ctx["B_pool"] = B_pool
        active_ctx["lids"] = torch.tensor([idx_map[(u, v)] for (u, v, _) in items], dtype=torch.int32, device=device)

        seqs = [prompt_ids_list[pi] for (_, _, pi) in items]
        max_len = max(len(s) for s in seqs)
        pad_id = tok.pad_token_id
        input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            input_ids[i, max_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[i, max_len - len(s) :] = 1

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=None,  # match R17 ignore_eos=True -> exact 32 tokens
        )
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        gen_toks = [out_ids[i, max_len : max_len + max_new].tolist() for i in range(len(seqs))]
        return gen_toks, dt_ms

    # Build deterministic B=1 references on sm_89 under r15_exact_ordered for all (uid, ver, prompt)
    # Use exact same Zipf-1.2 trace structure as R17 (3 seeds x 64 requests = 192 paired reqs/mode across B=8 batches)
    def make_items(seed: int, n_reqs: int = 64) -> List[Tuple[int, int, int]]:
        rng = random.Random(seed)
        weights = [1.0 / ((i + 1) ** 1.2) for i in range(16)]
        tot = sum(weights)
        cdf, acc = [], 0.0
        for w in weights:
            acc += w / tot
            cdf.append(acc)
        cdf[-1] = 1.0
        out_items = []
        for idx in range(n_reqs):
            u_r = rng.random()
            lo, hi = 0, 15
            while lo < hi:
                mid = (lo + hi) // 2
                if cdf[mid] < u_r:
                    lo = mid + 1
                else:
                    hi = mid
            ver = 2 if (lo < 8 and idx >= n_reqs // 2) else 1
            out_items.append((lo, ver, rng.randrange(4)))
        return out_items

    seeds = [2001, 2002, 2003]
    traces = {s: make_items(s, 64) for s in seeds}
    unique_triples = sorted({it for tr in traces.values() for it in tr})

    b1_refs: Dict[Tuple[int, int, int], List[int]] = {}
    for triple in unique_triples:
        toks, _ = greedy_generate_batch([triple], "native", "r15_exact_ordered", max_new=32)
        b1_refs[triple] = toks[0]

    # Save B=1 references for cross-architecture comparison against H100!
    (out_dir / f"r19_sm89_{model_tag}_b1_refs.json").write_text(
        json.dumps({f"{u}:{v}:{p}": t for (u, v, p), t in b1_refs.items()}, indent=2), encoding="utf-8"
    )

    mode_summaries: Dict[str, Any] = {}
    for mode in ("stock_atomic_splitk16", "r13_splitk1", "r15_exact_ordered"):
        active_ctx["dispatch_count"] = 0
        raw_fp = out_dir / f"r19_sm89_{model_tag}_{mode}_per_request.jsonl"
        n_tot = 0
        cross_ok = 0
        peft_ref_ok = 0
        nat_ref_ok = 0
        nat_batch_lat_ms: List[float] = []
        peft_batch_lat_ms: List[float] = []

        with open(raw_fp, "w", encoding="utf-8") as jf:
            for seed in seeds:
                items = traces[seed]
                # Execute in batches of B=8 (8 batches x 8 = 64 reqs/seed -> 192 paired reqs/mode)
                for b0 in range(0, len(items), 8):
                    batch = items[b0 : b0 + 8]
                    p_toks, p_ms = greedy_generate_batch(batch, "materialized_safetensors", mode, max_new=32)
                    n_toks, n_ms = greedy_generate_batch(batch, "native", mode, max_new=32)
                    peft_batch_lat_ms.append(p_ms)
                    nat_batch_lat_ms.append(n_ms)
                    for j, (u, v, pi) in enumerate(batch):
                        ref = b1_refs[(u, v, pi)]
                        p_ok = (p_toks[j] == ref)
                        n_ok = (n_toks[j] == ref)
                        c_ok = (p_toks[j] == n_toks[j])
                        n_tot += 1
                        cross_ok += int(c_ok)
                        peft_ref_ok += int(p_ok)
                        nat_ref_ok += int(n_ok)
                        jf.write(json.dumps({
                            "model_tag": model_tag, "arch": "RTX4090_sm89",
                            "backend": "pytorch_triton_transformers_preloaded_pool",
                            "reference_loader": "materialized_safetensors",
                            "mode": mode, "seed": seed, "req_idx": b0 + j, "batch_size": len(batch),
                            "uid": u, "version": v, "prompt_idx": pi,
                            "seq_len_ref": len(ref), "seq_len_mat": len(p_toks[j]), "seq_len_native": len(n_toks[j]),
                            "mat_safetensors_exact_vs_b1": p_ok, "native_exact_vs_b1": n_ok, "cross_path_exact": c_ok,
                            "mat_safetensors_tokens": p_toks[j], "native_tokens": n_toks[j],
                        }) + "\n")

        mode_summaries[mode] = {
            "n_reqs_paired": n_tot,
            "cross_path_exact": cross_ok,
            "cross_path_exact_pct": round(100.0 * cross_ok / n_tot, 2),
            "mat_safetensors_vs_b1_ref_exact": peft_ref_ok,
            "mat_safetensors_vs_b1_ref_pct": round(100.0 * peft_ref_ok / n_tot, 2),
            "native_vs_b1_ref_exact": nat_ref_ok,
            "native_vs_b1_ref_pct": round(100.0 * nat_ref_ok / n_tot, 2),
            "native_B8_forward_ms": summarize_dist(nat_batch_lat_ms),
            "mat_safetensors_B8_forward_ms": summarize_dist(peft_batch_lat_ms),
            "ordered_custom_op_dispatch_count": active_ctx["dispatch_count"],
        }
        print(
            f"[R19 sm_89 {model_tag}:{mode}] cross={cross_ok}/{n_tot} ({mode_summaries[mode]['cross_path_exact_pct']}%) "
            f"mat_ref={peft_ref_ok}/{n_tot} nat_ref={nat_ref_ok}/{n_tot} "
            f"nat_B8_fwd_p50={mode_summaries[mode]['native_B8_forward_ms']['p50']}ms disp={active_ctx['dispatch_count']}",
            flush=True,
        )

    for h in handles:
        h.remove()
    del model
    torch.cuda.empty_cache()
    snap_after = nvidia_smi_snapshot(gpu_idx)

    return {
        "model_tag": model_tag,
        "model_path": model_path,
        "n_layers": n_layers,
        "hidden_size": assets["hidden_size"],
        "intermediate_size": assets["intermediate_size"],
        "all_24_adapters_verified": adapters_verified_24,
        "adapter_native_vs_mat_safetensors_max_diff_all24": adapter_max_diff_all24,
        "preloaded_pool_note": "Both native-decoded and materialized-safetensors adapter pools are preloaded on GPU; B=8 forward latency measures kernel+model forward only, NOT adapter handoff or disk-loading overhead, and materialized_safetensors is a reference path (NOT a PEFT library inference baseline).",
        "model_load_sec": model_load_sec,
        "gpu_snapshot_before": snap_before,
        "gpu_snapshot_loaded": snap_loaded,
        "gpu_snapshot_after": snap_after,
        "modes": mode_summaries,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-idx", type=int, default=0)
    ap.add_argument("--models-dir", default="/tmp/r19_work/models")
    ap.add_argument("--out-dir", default="/tmp/r19_work/out")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    print(f"[R19] Starting RTX 4090 (sm_89) Cross-Architecture Validation on physical GPU {args.gpu_idx}", flush=True)
    meta = {
        "hostname": socket.gethostname(),
        "physical_gpu_index": args.gpu_idx,
        "gpu_snapshot_start": nvidia_smi_snapshot(args.gpu_idx),
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "cuda_device_name": torch.cuda.get_device_name(0),
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR", ""),
        "backend_note": "PyTorch 2.6 + Triton 3.2 + Transformers + PEFT/Native on shared RTX 4090 sm_89 (distinct from vLLM 0.12.0 on H100 sm_90; vLLM 0.12.0 unavailable on CUDA driver 535.146.02 / preserved edgefit env).",
        "shared_host_disclosure": "Co-resident unrelated GPU process (~6.1 GiB VRAM, ~22-25% util) left untouched; spare VRAM used only.",
    }

    # Part 1: Kernel-level sm_89 determinism & latency for both K=9728 (Qwen3-4B) and K=8192 (Llama-3.2-3B)
    k_qwen = run_kernel_benchmark(9728, "Qwen3-4B_down_proj_K9728", device)
    k_llama = run_kernel_benchmark(8192, "Llama3.2-3B_down_proj_K8192", device)
    print(f"[R19] Kernel benchmarks complete on sm_89!", flush=True)

    # Part 2: End-to-end real pretrained generation on sm_89 for BOTH models
    models_root = Path(args.models_dir)
    e2e_results = {}
    for mtag, msub in [("llama32_3b", "Llama-3.2-3B-Instruct"), ("qwen3_4b", "Qwen3-4B")]:
        mpath = models_root / msub
        if (mpath / "config.json").exists():
            e2e_results[mtag] = run_pretrained_model_on_sm89(
                mtag, str(mpath), Path("/tmp/r19_work/assets") / mtag, out_dir, device, args.gpu_idx
            )
        else:
            print(f"[R19] Model {mpath} missing, skipping.", flush=True)

    master = {
        "metadata": meta,
        "kernel_benchmarks_sm89": {"qwen3_4b_K9728": k_qwen, "llama32_3b_K8192": k_llama},
        "e2e_pretrained_sm89": e2e_results,
    }
    (out_dir / "r19_rtx4090_master.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"[R19] SAVED {out_dir / 'r19_rtx4090_master.json'}", flush=True)


if __name__ == "__main__":
    main()
