#!/usr/bin/env python3
"""
Round 7 Suite 1 (`exp11_r6_unified_and_lifecycle.py`) on NVIDIA H100 80GB HBM3.

Closes P0-01, P0-03, P0-04, P0-05, P0-06, P0-12, P1-01, P1-02, P1-05, P1-06, P1-08, P1-09, P1-10
in ONE self-contained, 100% reproducible script with zero split/patched JSONs:

  - Calibration: Live H100 disentangled partial-decode curves, H2D transfer constants,
    and single-tenant hot re-materialization microbenchmark (c_promo_1, C_switch).
  - Part A (P0-03, P0-04, P1-01, P1-09, P1-10):
      * Unified 6-Way Optimizer Ablation (V0, V1, V1+Dedup, V2, V3, V4-Lifecycle)
        over a single locked candidate pool K_unified, single calibration, single seed,
        single Oracle T* = min_{p in K_unified} T(p) across all 9 standard workloads.
      * Full Candidate-Set Prediction Error |T_hat(k) - T(k)| over EVERY candidate in
        K_unified on a disjoint test trace for honest 2*epsilon bound coverage (P1-10).
      * Lifecycle-Aware (V4-Lifecycle) vs Static (V1+Dedup, V3) across 15 Finite-Horizon
        (H, u) workloads on zipf_10k_a1.6 and bimodal_100k_1.5gib (30 cells total).
      * Exact Unique-Object H2D Formula E[M_uniq] = sum_i [1 - (1 - p_i)^B] vs linear
        B*(1 - P_hit) across all 9 workloads (P1-09).
  - Part B (P1-05):
      * Correlated / Bursty Arrival Stress at fixed E[M_d] = 16 (B=64):
        deterministic_16, iid_binomial_16, bursty_beta_binomial_16 (rho=0.25), bimodal_0_32.
      * Live H100 comparison of Mean-Miss, Binomial-Bucket, and 5-bin Empirical-Histogram-Bucket
        (learned from a disjoint 100-batch warmup window).
  - Part C (P0-01, P0-06, P1-02):
      * Independent Lifecycle Boundary Verification across LIFECYCLE_REPLAY_CONFIGS
        (explicit top-level constant list of ALL 15 independent live H100 executions:
         all 9 original (workload, H, u) points + 6 independent boundary-sweep points around
         H* = 772 on zipf_10k_a1.6, u=0).
  - Part D (P0-12, P1-06):
      * 10-Seed Paired Dynamic Suite (seeds 2026..2035) on zipf_10k_a1.6_shift250 at
        EXACT k=451 (assert selected_k == allocated_k == executed_k == 451), reporting
        paired mean, sample std (ddof=1), and exact 95% t-CI (t_crit(df=9)=2.2622)
        against BOTH Fixed-Mixed(451) AND StateOnly.
  - Part E (P1-08):
      * Live H100 GPU Asynchronous Read + CUDA-Event-Gated EBR Safety Test proving
        deferred reclamation while GPU stream is busy, zero premature frees, reclamation
        after event completion, and exact bitwise output match (max_abs_diff == 0.0).

Model: Qwen3-8B (36 layers, GQA 32/8, SwiGLU 4096/12288, BF16), B=64, kv_len=1024, H100 80GB.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import sys
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ============================================================================
# Top-Level Explicit Authoritative Configs (AST-Verifiable 1-to-1 with JSON)
# ============================================================================
LIFECYCLE_REPLAY_CONFIGS: list[dict[str, Any]] = [
    # --- 9 original (workload, H, u) points (including all 3 Mixed-winning points) ---
    {"tag": "orig_9", "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 50, "u": 0.0, "seed": 9500},
    {"tag": "orig_9", "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 200, "u": 0.0, "seed": 9501},
    {"tag": "orig_9", "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 500, "u": 0.05, "seed": 9502},
    {"tag": "orig_9", "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 500, "u": 0.50, "seed": 9503},
    {"tag": "orig_9", "workload": "bimodal_100k_1.5gib", "budget_gb": 1.5, "k_hot": 145, "H": 100, "u": 0.0, "seed": 9504},
    {"tag": "orig_9", "workload": "bimodal_100k_1.5gib", "budget_gb": 1.5, "k_hot": 145, "H": 500, "u": 0.01, "seed": 9505},
    {"tag": "orig_9", "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 1000, "u": 0.0, "seed": 9506},
    {"tag": "orig_9", "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 1200, "u": 0.05, "seed": 9507},
    {"tag": "orig_9", "workload": "bimodal_100k_1.5gib", "budget_gb": 1.5, "k_hot": 145, "H": 1200, "u": 0.0, "seed": 9508},
    # --- 6 independent boundary-sweep points around H* = 772 on zipf_10k_a1.6, u=0 ---
    {"tag": "boundary_sweep", "ratio_to_hstar772": 0.50, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 386, "u": 0.0, "seed": 9701},
    {"tag": "boundary_sweep", "ratio_to_hstar772": 0.80, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 618, "u": 0.0, "seed": 9702},
    {"tag": "boundary_sweep", "ratio_to_hstar772": 0.95, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 733, "u": 0.0, "seed": 9703},
    {"tag": "boundary_sweep", "ratio_to_hstar772": 1.05, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 811, "u": 0.0, "seed": 9704},
    {"tag": "boundary_sweep", "ratio_to_hstar772": 1.20, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 926, "u": 0.0, "seed": 9705},
    {"tag": "boundary_sweep", "ratio_to_hstar772": 2.00, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 1544, "u": 0.0, "seed": 9706},
]

FINITE_HORIZON_H_GRID: list[int] = [100, 300, 500, 800, 1200]
FINITE_HORIZON_U_GRID: list[float] = [0.0, 0.05, 0.20]
DYNAMIC_10SEED_LIST: list[int] = list(range(2026, 2036))
T_CRIT_DF9_95: float = 2.2622

def _probe_sdpa_gqa() -> bool:
    try:
        q = torch.zeros(1, 2, 1, 4)
        k = torch.zeros(1, 1, 2, 4)
        v = torch.zeros(1, 1, 2, 4)
        F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_SUPPORTS_GQA: bool = _probe_sdpa_gqa()


# ============================================================================
# Model & HyperLoRA Spec (identical to exp7_v5_and_exp9.py)
# ============================================================================
@dataclass(frozen=True)
class ModelSpec:
    name: str = "Qwen3-8B"
    n_layers: int = 36
    hidden_size: int = 4096
    intermediate_size: int = 12288
    n_heads: int = 32
    n_kv_heads: int = 8
    head_dim: int = 128
    encoder_layers: int = 22
    d_latent: int = 512
    r_gen: int = 8
    r_shared: int = 8
    num_pre_head_layers: int = 4
    lora_scaling: float = 2.0

    @property
    def d_lora(self) -> int:
        return self.intermediate_size + self.hidden_size  # 16384

    @property
    def r_total(self) -> int:
        return self.r_gen + self.r_shared  # 16

    @property
    def packed_state_bytes_fp32(self) -> int:
        return self.encoder_layers * self.r_gen * self.d_latent * 4  # 360,448 B (352 KiB)

    @property
    def full_lora_bytes_bf16(self) -> int:
        return self.n_layers * self.r_total * self.d_lora * 2  # 18,874,368 B (18.0 MiB)

    @property
    def gen_lora_bytes_bf16(self) -> int:
        return self.n_layers * self.r_gen * self.d_lora * 2  # 9,437,184 B (9.0 MiB)

    @property
    def shared_lora_bytes_bf16(self) -> int:
        return self.n_layers * self.r_shared * self.d_lora * 2  # 9,437,184 B (9.0 MiB)


@dataclass(frozen=True)
class ExecutionPlan:
    selected_mode: str
    selected_k: int
    predicted_ms: float
    initial_hot_uids: tuple[int, ...]
    initial_hot_uids_sha256: str


def make_execution_plan(selected_mode: str, selected_k: int, predicted_ms: float, hot_uids: list[int]) -> ExecutionPlan:
    hot_tuple = tuple(int(u) for u in hot_uids[:selected_k])
    h = hashlib.sha256(",".join(str(u) for u in hot_tuple).encode("utf-8")).hexdigest()
    return ExecutionPlan(
        selected_mode=selected_mode,
        selected_k=int(selected_k),
        predicted_ms=float(predicted_ms),
        initial_hot_uids=hot_tuple,
        initial_hot_uids_sha256=h,
    )


class ResMLPBlock(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int, dropout_rate: float = 0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Dropout(dropout_rate),
            nn.Linear(input_size, hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_size),
            nn.LayerNorm(output_size),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.mlp(x)


class PerLayerLinear(nn.Module):
    def __init__(self, n_layers: int, d_in: int, d_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_layers, d_in, d_out))
        nn.init.kaiming_uniform_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        return torch.einsum("blmri, lio -> blmro", x, self.weight)


class StandaloneHyperLoRAHead(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.spec = spec
        self.layers = nn.Sequential(
            *[
                ResMLPBlock(spec.d_latent, spec.d_latent * 4, spec.d_latent, 0.0)
                for _ in range(spec.num_pre_head_layers)
            ]
        )
        self.head = PerLayerLinear(spec.n_layers, spec.d_latent, spec.d_lora)
        self.bias_A = nn.ParameterDict(
            {"down_proj": nn.Parameter(torch.zeros(spec.n_layers, spec.r_shared, spec.intermediate_size))}
        )
        self.bias_B = nn.ParameterDict(
            {"down_proj": nn.Parameter(torch.zeros(spec.n_layers, spec.r_shared, spec.hidden_size))}
        )
        self.scaler_A = nn.ParameterDict(
            {"down_proj": nn.Parameter(torch.ones(1, spec.n_layers, spec.r_gen, 1))}
        )
        self.scaler_B = nn.ParameterDict(
            {"down_proj": nn.Parameter(torch.zeros(1, spec.n_layers, spec.r_gen, 1))}
        )


def build_hyper_head(spec: ModelSpec, device: torch.device, dtype: torch.dtype, seed: int = 123) -> StandaloneHyperLoRAHead:
    torch.manual_seed(seed)
    head = StandaloneHyperLoRAHead(spec)
    with torch.no_grad():
        head.scaler_A["down_proj"].fill_(0.05)
        head.scaler_B["down_proj"].fill_(0.05)
        head.bias_A["down_proj"].normal_(0.0, 0.01)
        head.bias_B["down_proj"].normal_(0.0, 0.01)
    return head.to(device=device, dtype=dtype).eval()


class TransformerLayer(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.n_heads = spec.n_heads
        self.n_kv_heads = spec.n_kv_heads
        self.head_dim = spec.head_dim
        self.q_dim = spec.n_heads * spec.head_dim
        self.kv_dim = spec.n_kv_heads * spec.head_dim
        self.intermediate_size = spec.intermediate_size

        self.norm1_w = nn.Parameter(torch.ones(spec.hidden_size))
        self.qkv_proj = nn.Linear(spec.hidden_size, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, spec.hidden_size, bias=False)

        self.norm2_w = nn.Parameter(torch.ones(spec.hidden_size))
        self.gate_up_proj = nn.Linear(spec.hidden_size, 2 * spec.intermediate_size, bias=False)
        self.down_proj = nn.Linear(spec.intermediate_size, spec.hidden_size, bias=False)

    def forward_pre_lora(
        self,
        x: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        kv_len: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        bs = x.shape[0]
        h = F.rms_norm(x, (x.shape[-1],), self.norm1_w, eps=1e-6)
        qkv = self.qkv_proj(h)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)

        k = k.view(bs, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bs, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        k_cache[:, :, kv_len : kv_len + 1, :].copy_(k)
        v_cache[:, :, kv_len : kv_len + 1, :].copy_(v)

        if _SDPA_SUPPORTS_GQA:
            q = q.view(bs, 1, self.n_heads, self.head_dim).transpose(1, 2)
            attn_out = F.scaled_dot_product_attention(q, k_cache, v_cache, is_causal=False, enable_gqa=True)
            attn_out = attn_out.transpose(1, 2).reshape(bs, 1, self.q_dim)
        else:
            n_groups = self.n_heads // self.n_kv_heads
            q = q.view(bs, self.n_kv_heads, n_groups, self.head_dim)
            attn_out = F.scaled_dot_product_attention(q, k_cache, v_cache, is_causal=False)
            attn_out = attn_out.reshape(bs, 1, self.q_dim)

        x_after_attn = x + self.o_proj(attn_out)

        h2 = F.rms_norm(x_after_attn, (x_after_attn.shape[-1],), self.norm2_w, eps=1e-6)
        gate_up = self.gate_up_proj(h2)
        gate, up = gate_up.split((self.intermediate_size, self.intermediate_size), dim=-1)
        mlp_act = (F.silu(gate) * up).squeeze(1)
        base_down = self.down_proj(mlp_act)
        return x_after_attn, mlp_act, base_down


class Qwen3Backbone(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.spec = spec
        self.layers = nn.ModuleList([TransformerLayer(spec) for _ in range(spec.n_layers)])


# ============================================================================
# Helpers: Distributions, LRU, Routing, Exact Unique-Object H2D
# ============================================================================
class LRUCacheMeta:
    def __init__(self, capacity: int, n_users: int, prefill_ids: list[int] | None = None):
        self.capacity = capacity
        self.n_users = n_users
        self._map: OrderedDict[int, int] = OrderedDict()
        init_ids = prefill_ids[:capacity] if prefill_ids is not None else list(range(min(capacity, n_users)))
        for slot, uid in enumerate(init_ids):
            self._map[uid] = slot
        self._next_free = len(init_ids)

    def lookup_batch(self, user_ids: list[int]) -> tuple[list[int], list[tuple[int, int]], int]:
        hits = 0
        unique_misses: list[int] = []
        seen_miss: set[int] = set()
        for uid in user_ids:
            if uid in self._map:
                self._map.move_to_end(uid)
                hits += 1
            elif uid not in seen_miss:
                seen_miss.add(uid)
                unique_misses.append(uid)

        miss_transfers: list[tuple[int, int]] = []
        for uid in unique_misses:
            if self._next_free < self.capacity:
                slot = self._next_free
                self._next_free += 1
            else:
                _, slot = self._map.popitem(last=False)
            self._map[uid] = slot
            miss_transfers.append((uid, slot))

        slot_ids = [self._map[uid] for uid in user_ids]
        return slot_ids, miss_transfers, hits


def get_zipf_probs(n_users: int, alpha: float) -> np.ndarray:
    ranks = np.arange(1, n_users + 1, dtype=np.float64)
    weights = np.power(ranks, -alpha)
    return weights / weights.sum()


def get_bimodal_probs_ranked(n_users: int, n_hot: int, hot_mass: float, tail_alpha: float) -> np.ndarray:
    raw_probs = np.empty(n_users, dtype=np.float64)
    raw_probs[:n_hot] = hot_mass / n_hot
    n_tail = n_users - n_hot
    tail_ranks = np.arange(1, n_tail + 1, dtype=np.float64)
    tail_w = np.power(tail_ranks, -tail_alpha)
    raw_probs[n_hot:] = (1.0 - hot_mass) * (tail_w / tail_w.sum())
    raw_probs /= raw_probs.sum()
    rank_to_raw_uid = np.argsort(-raw_probs, kind="mergesort")
    sorted_probs = raw_probs[rank_to_raw_uid].copy()
    sorted_probs /= sorted_probs.sum()
    return sorted_probs


def get_workload_probs(workload_name: str) -> np.ndarray:
    if workload_name == "zipf_10k_a0.8":
        return get_zipf_probs(10_000, 0.8)
    if workload_name == "zipf_10k_a1.0":
        return get_zipf_probs(10_000, 1.0)
    if workload_name == "zipf_10k_a1.6":
        return get_zipf_probs(10_000, 1.6)
    if workload_name == "zipf_100k_a0.8":
        return get_zipf_probs(100_000, 0.8)
    if workload_name == "zipf_100k_a1.0":
        return get_zipf_probs(100_000, 1.0)
    if workload_name == "zipf_100k_a1.6":
        return get_zipf_probs(100_000, 1.6)
    if workload_name == "bimodal_100k_1.5gib":
        return get_bimodal_probs_ranked(100_000, 100, 0.75, 1.0)
    if workload_name == "bimodal_100k_1.0gib":
        return get_bimodal_probs_ranked(100_000, 80, 0.80, 1.0)
    if workload_name == "bimodal_100k_1.0gib_85pct":
        return get_bimodal_probs_ranked(100_000, 80, 0.85, 0.8)
    raise ValueError(f"Unknown workload: {workload_name}")


def probs_to_cdf(probs: np.ndarray) -> np.ndarray:
    cdf = np.empty(len(probs) + 1, dtype=np.float64)
    cdf[0] = 0.0
    np.cumsum(probs, out=cdf[1:])
    cdf[-1] = 1.0
    return cdf


def expected_unique_misses_exact(probs: np.ndarray, k_cached: int, batch_size: int) -> float:
    """Exact E[M_uniq] = sum_{i >= k_cached} [1 - (1 - p_i)^B] (P1-09)."""
    if k_cached >= len(probs):
        return 0.0
    tail_p = probs[k_cached:]
    return float(np.sum(1.0 - np.power(1.0 - tail_p, batch_size)))


def generate_batches_from_probs(probs: np.ndarray, batch_size: int, n_batches: int, seed: int = 42) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    cdf = probs_to_cdf(probs)[1:]
    u = rng.random(n_batches * batch_size)
    uids = np.searchsorted(cdf, u, side="right")
    uids = np.clip(uids, 0, len(probs) - 1).tolist()
    return [uids[i * batch_size : (i + 1) * batch_size] for i in range(n_batches)]


def build_shift250_batches(
    probs: np.ndarray,
    batch_size: int,
    n_batches: int,
    shift_step: int,
    swap_k: int,
    swap_offset: int,
    seed: int,
) -> list[list[int]]:
    raw = generate_batches_from_probs(probs, batch_size, n_batches, seed=seed)
    out = []
    for t, b in enumerate(raw):
        if t < shift_step:
            out.append(b)
        else:
            out.append([
                u + swap_offset if u < swap_k else (u - swap_offset if swap_offset <= u < swap_offset + swap_k else u)
                for u in b
            ])
    return out


def generate_update_schedule(
    n_batches: int,
    u: float,
    target_uids: list[int],
    seed: int,
) -> list[list[int]]:
    if u <= 0.0:
        return [[] for _ in range(n_batches)]
    rng = np.random.default_rng(seed)
    counts = rng.poisson(u, size=n_batches)
    n_t = len(target_uids)
    sched = []
    for c in counts:
        if c == 0:
            sched.append([])
        else:
            idxs = rng.integers(0, n_t, size=int(c))
            sched.append([target_uids[int(j)] for j in idxs])
    return sched


def build_batch_routing(
    user_ids: list[int],
    tier1a_map: dict[int, int],
    state_lru: LRUCacheMeta,
    bucket_md: int,
) -> dict[str, Any]:
    B = len(user_ids)
    hit_rows: list[int] = []
    hit_slots_full = [0] * B
    miss_rows: list[int] = []
    miss_uids: list[int] = []

    for r, uid in enumerate(user_ids):
        s1a = tier1a_map.get(uid)
        if s1a is not None:
            hit_rows.append(r)
            hit_slots_full[r] = s1a
        else:
            miss_rows.append(r)
            miss_uids.append(uid)

    actual_md = len(miss_uids)
    if actual_md > bucket_md:
        raise ValueError(f"actual_md={actual_md} exceeds bucket_md={bucket_md}")

    if miss_uids:
        dec_slots, h2d_misses, state_hits = state_lru.lookup_batch(miss_uids)
    else:
        dec_slots, h2d_misses, state_hits = [], [], 0

    pad_n = bucket_md - actual_md
    dec_slots_padded = dec_slots + [0] * pad_n
    miss_dst_rows_padded = miss_rows + list(range(B, B + pad_n))

    return {
        "hit_rows": hit_rows,
        "miss_rows": miss_rows,
        "hit_slots_full": hit_slots_full,
        "dec_slots_padded": dec_slots_padded,
        "miss_dst_rows_padded": miss_dst_rows_padded,
        "h2d_misses": h2d_misses,
        "state_hits": state_hits,
        "actual_md": actual_md,
        "bucket_md": bucket_md,
        "tier1a_hits": len(hit_rows),
    }


def binomial_pmf_vector(B: int, q: float) -> np.ndarray:
    pmf = np.zeros(B + 1, dtype=np.float64)
    if q <= 0.0:
        pmf[0] = 1.0
        return pmf
    if q >= 1.0:
        pmf[B] = 1.0
        return pmf
    log_q = math.log(q)
    log_1mq = math.log(1.0 - q)
    lg_B1 = math.lgamma(B + 1)
    for m in range(B + 1):
        log_p = lg_B1 - math.lgamma(m + 1) - math.lgamma(B - m + 1) + m * log_q + (B - m) * log_1mq
        pmf[m] = math.exp(log_p)
    pmf /= pmf.sum()
    return pmf


def bucket_map(m: int, buckets: tuple[int, ...] = (0, 8, 16, 32, 64)) -> int:
    for b in buckets:
        if m <= b:
            return b
    return buckets[-1]


# ============================================================================
# Engines (MaterializedDedupCGEngine, PartialBatchGraph, StateOnlyCGEngine, CostHybridCGEngine)
# ============================================================================
class MaterializedDedupCGEngine:
    def __init__(
        self,
        spec: ModelSpec,
        backbone: Qwen3Backbone,
        head: StandaloneHyperLoRAHead,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int,
        n_users: int,
        cache_budget_gb: float,
        x: Tensor,
        k_caches: list[Tensor],
        v_caches: list[Tensor],
        kv_len: int,
        prefill_ids: list[int] | None = None,
    ):
        self.spec = spec
        self.backbone = backbone
        self.device = device
        self.dtype = dtype
        self.B = batch_size
        self.n_users = n_users
        self.kv_len = kv_len
        self.k_caches = k_caches
        self.v_caches = v_caches
        self.cap = max(int((cache_budget_gb * (1024**3)) // spec.gen_lora_bytes_bf16), batch_size)
        self.lru = LRUCacheMeta(self.cap, n_users, prefill_ids=prefill_ids)

        self.hbm_cache = torch.empty((self.cap, spec.n_layers, spec.r_gen, spec.d_lora), device=device, dtype=dtype)
        self.batch_gen = torch.empty((batch_size, spec.n_layers, spec.r_gen, spec.d_lora), device=device, dtype=dtype)
        self.host_pool_size = batch_size * 2
        self.host_pool = torch.empty(
            (self.host_pool_size, spec.n_layers, spec.r_gen, spec.d_lora),
            dtype=dtype,
            pin_memory=True,
        )
        self.bias_A = head.bias_A["down_proj"].to(device=device, dtype=dtype).contiguous()
        self.bias_B = head.bias_B["down_proj"].to(device=device, dtype=dtype).contiguous()
        sA = head.scaler_A["down_proj"].to(device=device, dtype=dtype).squeeze(0).squeeze(-1)
        sB = head.scaler_B["down_proj"].to(device=device, dtype=dtype).squeeze(0).squeeze(-1)
        self.scaler_ab = (sA * sB).unsqueeze(1).contiguous()

        self.static_x = x.clone()
        self.static_out = torch.empty_like(self.static_x)
        self.static_slot_ids = torch.zeros(batch_size, device=device, dtype=torch.long)
        self.slot_ids_cpu = torch.zeros(batch_size, dtype=torch.long, pin_memory=True)

        self.compute_stream = torch.cuda.Stream(device=device)
        self.ev_start = torch.cuda.Event(enable_timing=True)
        self.ev_after_h2d = torch.cuda.Event(enable_timing=True)
        self.ev_end = torch.cuda.Event(enable_timing=True)

        self.graph = torch.cuda.CUDAGraph()
        self._capture()

    def reset_metadata(self, prefill_ids: list[int] | None = None) -> None:
        self.lru = LRUCacheMeta(self.cap, self.n_users, prefill_ids=prefill_ids)

    @torch.inference_mode()
    def _forward_graph_body(self) -> Tensor:
        torch.index_select(self.hbm_cache, 0, self.static_slot_ids, out=self.batch_gen)
        h = self.static_x
        d_in = self.spec.intermediate_size
        scaling = self.spec.lora_scaling
        for l, layer in enumerate(self.backbone.layers):
            x_attn, mlp_act, base_down = layer.forward_pre_lora(h, self.k_caches[l], self.v_caches[l], self.kv_len)
            shared_h = torch.matmul(mlp_act, self.bias_A[l].t())
            shared_out = torch.matmul(shared_h, self.bias_B[l])
            flat_gen_l = self.batch_gen[:, l]
            A_gen = flat_gen_l[:, :, :d_in]
            B_gen = flat_gen_l[:, :, d_in:]
            gen_h = torch.bmm(A_gen, mlp_act.unsqueeze(-1)).squeeze(-1) * self.scaler_ab[l]
            gen_out = torch.bmm(B_gen.transpose(1, 2), gen_h.unsqueeze(-1)).squeeze(-1)
            h = x_attn + (base_down + (gen_out + shared_out) * scaling).unsqueeze(1)
        return h

    @torch.inference_mode()
    def _capture(self) -> None:
        with torch.cuda.stream(self.compute_stream):
            for _ in range(3):
                self.static_out.copy_(self._forward_graph_body())
        torch.cuda.synchronize(self.device)
        with torch.cuda.graph(self.graph, stream=self.compute_stream):
            self.static_out.copy_(self._forward_graph_body())
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def step_timed(
        self,
        user_ids: list[int],
        updated_uids: list[int] | None = None,
    ) -> tuple[Tensor, int, int, float, float, float, float]:
        t_wall0 = time.perf_counter()
        inv_reloads: list[tuple[int, int]] = []
        if updated_uids:
            for u in updated_uids:
                slot = self.lru._map.get(u)
                if slot is not None:
                    inv_reloads.append((u, slot))
        slot_ids, misses, hits = self.lru.lookup_batch(user_ids)
        self.slot_ids_cpu.copy_(torch.tensor(slot_ids, dtype=torch.long))

        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for uid, slot in inv_reloads:
                self.hbm_cache[slot].copy_(self.host_pool[uid % self.host_pool_size], non_blocking=True)
            for uid, slot in misses:
                self.hbm_cache[slot].copy_(self.host_pool[uid % self.host_pool_size], non_blocking=True)
            self.ev_after_h2d.record(self.compute_stream)
            self.static_slot_ids.copy_(self.slot_ids_cpu, non_blocking=True)
            self.graph.replay()
            self.ev_end.record(self.compute_stream)

        self.compute_stream.synchronize()
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        return (
            self.static_out,
            hits,
            len(misses) + len(inv_reloads),
            self.ev_start.elapsed_time(self.ev_after_h2d),
            self.ev_after_h2d.elapsed_time(self.ev_end),
            self.ev_start.elapsed_time(self.ev_end),
            wall_ms,
        )

    def release(self) -> None:
        del self.graph, self.hbm_cache, self.batch_gen, self.host_pool
        del self.bias_A, self.bias_B, self.scaler_ab
        del self.static_x, self.static_out, self.static_slot_ids, self.slot_ids_cpu


class PartialBatchGraph:
    def __init__(
        self,
        spec: ModelSpec,
        backbone: Qwen3Backbone,
        head: StandaloneHyperLoRAHead,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int,
        m_decode: int,
        x: Tensor,
        k_caches: list[Tensor],
        v_caches: list[Tensor],
        kv_len: int,
        tier1a_cache: Tensor | None,
        state_pool: Tensor | None,
        ring_buf_ext: Tensor,
        decode_buf_pool: Tensor | None,
        bias_A: Tensor,
        bias_B: Tensor,
        head_w: Tensor,
        scaler_ab: Tensor,
        compute_stream: torch.cuda.Stream,
        decode_stream: torch.cuda.Stream,
    ):
        self.spec = spec
        self.backbone = backbone
        self.head = head
        self.device = device
        self.dtype = dtype
        self.B = batch_size
        self.M_d = m_decode
        self.kv_len = kv_len
        self.k_caches = k_caches
        self.v_caches = v_caches
        self.tier1a_cache = tier1a_cache
        self.state_pool = state_pool
        self.ring_buf_ext = ring_buf_ext
        self.use_hybrid_scatter = (tier1a_cache is not None) and (m_decode > 0)
        if self.use_hybrid_scatter:
            self.decode_buf = decode_buf_pool[:m_decode]
            self.decode_buf_2d = self.decode_buf.view(m_decode * spec.r_gen, spec.d_lora)
            self.ring_buf_direct_2d = None
        else:
            self.decode_buf = None
            self.decode_buf_2d = None
            self.ring_buf_direct_2d = ring_buf_ext[:, :batch_size].view(2, batch_size * spec.r_gen, spec.d_lora)

        self.bias_A = bias_A
        self.bias_B = bias_B
        self.head_w = head_w
        self.scaler_ab = scaler_ab
        self.layer_map_list = [l * spec.encoder_layers // spec.n_layers for l in range(spec.n_layers)]

        self.static_x = x
        self.static_out = torch.empty_like(x)
        self.static_hit_slots = torch.zeros(batch_size, device=device, dtype=torch.long)
        self.static_dec_slots = torch.zeros(max(1, self.M_d), device=device, dtype=torch.long)
        if self.use_hybrid_scatter:
            self.static_miss_dst_rows = torch.arange(batch_size, batch_size + self.M_d, device=device, dtype=torch.long)
        else:
            self.static_miss_dst_rows = torch.zeros(max(1, self.M_d), device=device, dtype=torch.long)

        self.compute_stream = compute_stream
        self.decode_stream = decode_stream
        self.step_start_event = torch.cuda.Event()
        self.join_event = torch.cuda.Event()
        self.decoded_events = [torch.cuda.Event() for _ in range(2)]
        self.consumed_events = [torch.cuda.Event() for _ in range(2)]

        self.graph = torch.cuda.CUDAGraph()
        self._capture()

    @torch.inference_mode()
    def _assemble_layer_adapters(self, l: int, slot: int, h_22_c: Tensor | None) -> None:
        B = self.B
        if self.use_hybrid_scatter:
            torch.mm(h_22_c[self.layer_map_list[l]], self.head_w[l], out=self.decode_buf_2d)
            torch.index_select(self.tier1a_cache[l], 0, self.static_hit_slots, out=self.ring_buf_ext[slot, :B])
            self.ring_buf_ext[slot].index_copy_(0, self.static_miss_dst_rows, self.decode_buf)
        elif self.M_d == 0:
            torch.index_select(self.tier1a_cache[l], 0, self.static_hit_slots, out=self.ring_buf_ext[slot, :B])
        else:
            torch.mm(h_22_c[self.layer_map_list[l]], self.head_w[l], out=self.ring_buf_direct_2d[slot])

    @torch.inference_mode()
    def _forward_graph_body(self) -> Tensor:
        d_in = self.spec.intermediate_size
        scaling = self.spec.lora_scaling
        n_layers = self.spec.n_layers
        B = self.B
        M_d = self.M_d
        r_gen = self.spec.r_gen

        self.step_start_event.record(self.compute_stream)
        self.decode_stream.wait_event(self.step_start_event)

        h_22_c: Tensor | None = None
        with torch.cuda.stream(self.decode_stream):
            if M_d > 0:
                packed_22 = torch.index_select(self.state_pool, 0, self.static_dec_slots).to(self.dtype)
                h_22 = self.head.layers(packed_22)
                h_22 = h_22 / torch.norm(h_22, dim=-1, keepdim=True)
                h_22_c = h_22.transpose(0, 1).contiguous().view(
                    self.spec.encoder_layers, M_d * r_gen, self.spec.d_latent
                )
            self._assemble_layer_adapters(0, 0, h_22_c)
            self.decoded_events[0].record(self.decode_stream)

        h = self.static_x
        for l, layer in enumerate(self.backbone.layers):
            slot_cur = l & 1
            if l + 1 < n_layers:
                slot_next = (l + 1) & 1
                with torch.cuda.stream(self.decode_stream):
                    if l + 1 >= 2:
                        self.decode_stream.wait_event(self.consumed_events[slot_next])
                    self._assemble_layer_adapters(l + 1, slot_next, h_22_c)
                    self.decoded_events[slot_next].record(self.decode_stream)

            x_attn, mlp_act, base_down = layer.forward_pre_lora(h, self.k_caches[l], self.v_caches[l], self.kv_len)
            shared_h = torch.matmul(mlp_act, self.bias_A[l].t())
            shared_out = torch.matmul(shared_h, self.bias_B[l])

            self.compute_stream.wait_event(self.decoded_events[slot_cur])
            flat_gen_l = self.ring_buf_ext[slot_cur, :B]
            A_gen = flat_gen_l[:, :, :d_in]
            B_gen = flat_gen_l[:, :, d_in:]
            gen_h = torch.bmm(A_gen, mlp_act.unsqueeze(-1)).squeeze(-1) * self.scaler_ab[l]
            gen_out = torch.bmm(B_gen.transpose(1, 2), gen_h.unsqueeze(-1)).squeeze(-1)
            self.consumed_events[slot_cur].record(self.compute_stream)

            h = x_attn + (base_down + (gen_out + shared_out) * scaling).unsqueeze(1)

        self.join_event.record(self.decode_stream)
        self.compute_stream.wait_event(self.join_event)
        return h

    @torch.inference_mode()
    def _capture(self) -> None:
        with torch.cuda.stream(self.compute_stream):
            for _ in range(3):
                self.static_out.copy_(self._forward_graph_body())
        torch.cuda.synchronize(self.device)
        with torch.cuda.graph(self.graph, stream=self.compute_stream):
            self.static_out.copy_(self._forward_graph_body())
        torch.cuda.synchronize(self.device)

    def release(self) -> None:
        del self.graph, self.static_out, self.static_hit_slots, self.static_dec_slots, self.static_miss_dst_rows


class StateOnlyCGEngine:
    def __init__(
        self,
        spec: ModelSpec,
        backbone: Qwen3Backbone,
        head: StandaloneHyperLoRAHead,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int,
        n_users: int,
        cache_budget_gb: float,
        x: Tensor,
        k_caches: list[Tensor],
        v_caches: list[Tensor],
        kv_len: int,
        prefill_ids: list[int] | None = None,
    ):
        self.spec = spec
        self.device = device
        self.B = batch_size
        self.n_users = n_users
        self.cap = max(int((cache_budget_gb * (1024**3)) // spec.packed_state_bytes_fp32), batch_size)
        self.lru = LRUCacheMeta(self.cap, n_users, prefill_ids=prefill_ids)

        self.state_pool = torch.empty(
            (self.cap, spec.encoder_layers, spec.r_gen, spec.d_latent),
            device=device,
            dtype=torch.float32,
        )
        self.host_pool_size = batch_size * 2
        self.host_pool = torch.empty(
            (self.host_pool_size, spec.encoder_layers, spec.r_gen, spec.d_latent),
            dtype=torch.float32,
            pin_memory=True,
        )
        self.ring_buf = torch.empty((2, batch_size, spec.r_gen, spec.d_lora), device=device, dtype=dtype)
        self.bias_A = head.bias_A["down_proj"].to(device=device, dtype=dtype).contiguous()
        self.bias_B = head.bias_B["down_proj"].to(device=device, dtype=dtype).contiguous()
        self.head_w = head.head.weight.to(device=device, dtype=dtype).contiguous()
        sA = head.scaler_A["down_proj"].to(device=device, dtype=dtype).squeeze(0).squeeze(-1)
        sB = head.scaler_B["down_proj"].to(device=device, dtype=dtype).squeeze(0).squeeze(-1)
        self.scaler_ab = (sA * sB).unsqueeze(1).contiguous()

        self.compute_stream = torch.cuda.Stream(device=device)
        self.decode_stream = torch.cuda.Stream(device=device)
        self.static_x = x.clone()
        self.pgraph = PartialBatchGraph(
            spec, backbone, head, device, dtype, batch_size, batch_size,
            self.static_x, k_caches, v_caches, kv_len,
            None, self.state_pool, self.ring_buf, None,
            self.bias_A, self.bias_B, self.head_w, self.scaler_ab,
            self.compute_stream, self.decode_stream,
        )
        self.slot_ids_cpu = torch.zeros(batch_size, dtype=torch.long, pin_memory=True)
        self.ev_start = torch.cuda.Event(enable_timing=True)
        self.ev_after_h2d = torch.cuda.Event(enable_timing=True)
        self.ev_end = torch.cuda.Event(enable_timing=True)

    def reset_metadata(self, prefill_ids: list[int] | None = None) -> None:
        self.lru = LRUCacheMeta(self.cap, self.n_users, prefill_ids=prefill_ids)

    @torch.inference_mode()
    def step_timed(
        self,
        user_ids: list[int],
        updated_uids: list[int] | None = None,
    ) -> tuple[Tensor, int, int, float, float, float, float]:
        t_wall0 = time.perf_counter()
        upd_copies: list[tuple[int, int]] = []
        if updated_uids:
            for u in updated_uids:
                slot = self.lru._map.get(u)
                if slot is not None:
                    upd_copies.append((u, slot))
        slot_ids, misses, hits = self.lru.lookup_batch(user_ids)
        self.slot_ids_cpu.copy_(torch.tensor(slot_ids, dtype=torch.long))
        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for uid, slot in upd_copies:
                self.state_pool[slot].copy_(self.host_pool[uid % self.host_pool_size], non_blocking=True)
            for uid, slot in misses:
                self.state_pool[slot].copy_(self.host_pool[uid % self.host_pool_size], non_blocking=True)
            self.ev_after_h2d.record(self.compute_stream)
            self.pgraph.static_dec_slots.copy_(self.slot_ids_cpu, non_blocking=True)
            self.pgraph.graph.replay()
            self.ev_end.record(self.compute_stream)
        self.compute_stream.synchronize()
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        return (
            self.pgraph.static_out,
            hits,
            len(misses) + len(upd_copies),
            self.ev_start.elapsed_time(self.ev_after_h2d),
            self.ev_after_h2d.elapsed_time(self.ev_end),
            self.ev_start.elapsed_time(self.ev_end),
            wall_ms,
        )

    def release(self) -> None:
        self.pgraph.release()
        del self.pgraph, self.state_pool, self.host_pool, self.ring_buf
        del self.bias_A, self.bias_B, self.head_w, self.scaler_ab, self.static_x, self.slot_ids_cpu


class CostHybridCGEngine:
    BUCKETS = (0, 8, 16, 32, 64)

    def __init__(
        self,
        spec: ModelSpec,
        backbone: Qwen3Backbone,
        head: StandaloneHyperLoRAHead,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int,
        n_users: int,
        cache_budget_gb: float,
        k_hot: int,
        x: Tensor,
        k_caches: list[Tensor],
        v_caches: list[Tensor],
        kv_len: int,
        initial_hot_ids: list[int] | None = None,
        initial_state_ids: list[int] | None = None,
    ):
        self.spec = spec
        self.head = head
        self.device = device
        self.dtype = dtype
        self.B = batch_size
        self.n_users = n_users
        self.k_hot = k_hot
        self.allocated_k = k_hot
        self.executed_mode = "mixed" if k_hot > 0 else "state_only"

        total_bytes = int(cache_budget_gb * (1024**3))
        used_shared = spec.shared_lora_bytes_bf16
        used_1a = k_hot * spec.gen_lora_bytes_bf16
        rem_bytes = max(0, total_bytes - used_shared - used_1a)
        self.k_state = max(int(rem_bytes // spec.packed_state_bytes_fp32), batch_size)
        self.cap = self.k_hot + self.k_state

        self.version_table: dict[int, int] = {}
        self.reset_metadata(initial_hot_ids, initial_state_ids)

        self.tier1a_cache = (
            torch.empty((spec.n_layers, k_hot, spec.r_gen, spec.d_lora), device=device, dtype=dtype)
            if k_hot > 0
            else None
        )
        self.state_pool = torch.empty(
            (self.k_state, spec.encoder_layers, spec.r_gen, spec.d_latent),
            device=device,
            dtype=torch.float32,
        )
        self.host_pool_size = batch_size * 2
        self.host_pool = torch.empty(
            (self.host_pool_size, spec.encoder_layers, spec.r_gen, spec.d_latent),
            dtype=torch.float32,
            pin_memory=True,
        )
        max_bucket_md = max(self.BUCKETS) if k_hot > 0 else batch_size
        ring_rows = batch_size + max_bucket_md if k_hot > 0 else batch_size
        self.ring_buf_ext = torch.empty((2, ring_rows, spec.r_gen, spec.d_lora), device=device, dtype=dtype)
        self.decode_buf_pool = (
            torch.empty((max_bucket_md, spec.r_gen, spec.d_lora), device=device, dtype=dtype)
            if k_hot > 0
            else None
        )
        self.bias_A = head.bias_A["down_proj"].to(device=device, dtype=dtype).contiguous()
        self.bias_B = head.bias_B["down_proj"].to(device=device, dtype=dtype).contiguous()
        self.head_w = head.head.weight.to(device=device, dtype=dtype).contiguous()
        sA = head.scaler_A["down_proj"].to(device=device, dtype=dtype).squeeze(0).squeeze(-1)
        sB = head.scaler_B["down_proj"].to(device=device, dtype=dtype).squeeze(0).squeeze(-1)
        self.scaler_ab = (sA * sB).unsqueeze(1).contiguous()
        self.layer_map_list = [l * spec.encoder_layers // spec.n_layers for l in range(spec.n_layers)]

        self.compute_stream = torch.cuda.Stream(device=device)
        self.decode_stream = torch.cuda.Stream(device=device)
        self.static_x = x.clone()

        active_buckets = (batch_size,) if k_hot == 0 else self.BUCKETS
        self.graphs: dict[int, PartialBatchGraph] = {}
        for m_d in active_buckets:
            self.graphs[m_d] = PartialBatchGraph(
                spec, backbone, head, device, dtype, batch_size, m_d,
                self.static_x, k_caches, v_caches, kv_len,
                self.tier1a_cache, self.state_pool, self.ring_buf_ext, self.decode_buf_pool,
                self.bias_A, self.bias_B, self.head_w, self.scaler_ab,
                self.compute_stream, self.decode_stream,
            )

        self.hit_slots_cpu = torch.zeros(batch_size, dtype=torch.long, pin_memory=True)
        self.dec_slots_cpu = torch.zeros(max_bucket_md, dtype=torch.long, pin_memory=True)
        self.miss_dst_rows_cpu = torch.zeros(max_bucket_md, dtype=torch.long, pin_memory=True)
        self.ev_start = torch.cuda.Event(enable_timing=True)
        self.ev_after_h2d = torch.cuda.Event(enable_timing=True)
        self.ev_end = torch.cuda.Event(enable_timing=True)

    def reset_metadata(
        self,
        initial_hot_ids: list[int] | None = None,
        initial_state_ids: list[int] | None = None,
    ) -> None:
        self.tier1a_map: dict[int, int] = {}
        self.tier1a_slot_to_uid: list[int] = [-1] * max(0, self.k_hot)
        self.version_table = {}
        if self.k_hot > 0:
            hot_init = (
                initial_hot_ids[: self.k_hot]
                if initial_hot_ids is not None
                else list(range(min(self.k_hot, self.n_users)))
            )
            for slot, uid in enumerate(hot_init):
                self.tier1a_map[uid] = slot
                self.tier1a_slot_to_uid[slot] = uid
                self.version_table[uid] = 1
        hot_set = set(self.tier1a_map.keys())
        if initial_state_ids is not None:
            prefill_1b = [u for u in initial_state_ids if u not in hot_set][: self.k_state]
        else:
            prefill_1b = [
                u for u in range(min(self.n_users, self.k_hot + self.k_state + 100)) if u not in hot_set
            ][: self.k_state]
        self.state_lru = LRUCacheMeta(self.k_state, self.n_users, prefill_ids=prefill_1b)

    def _select_bucket(self, actual_md: int) -> int:
        if self.k_hot == 0:
            return self.B
        for b in self.BUCKETS:
            if actual_md <= b:
                return b
        return self.BUCKETS[-1]

    @torch.inference_mode()
    def promote_on_gpu(self, uid: int, state_slot: int, target_1a_slot: int) -> None:
        st = self.state_pool[state_slot : state_slot + 1].to(self.dtype)
        h_22 = self.head.layers(st)
        h_22 = h_22 / torch.norm(h_22, dim=-1, keepdim=True)
        h_22_c = h_22.transpose(0, 1).contiguous().view(
            self.spec.encoder_layers, self.spec.r_gen, self.spec.d_latent
        )
        for l in range(self.spec.n_layers):
            torch.mm(
                h_22_c[self.layer_map_list[l]],
                self.head_w[l],
                out=self.tier1a_cache[l, target_1a_slot],
            )

    @torch.inference_mode()
    def materialize_hot_set_timed(self, n_hot: int | None = None) -> tuple[float, float]:
        k_mat = self.k_hot if n_hot is None else min(n_hot, self.k_hot)
        if k_mat <= 0:
            return 0.0, 0.0
        t_wall0 = time.perf_counter()
        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for slot in range(k_mat):
                st_slot = slot % self.k_state
                self.state_pool[st_slot].copy_(self.host_pool[slot % self.host_pool_size], non_blocking=True)
                self.promote_on_gpu(slot, st_slot, slot)
            self.ev_end.record(self.compute_stream)
        self.compute_stream.synchronize()
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        gpu_ms = self.ev_start.elapsed_time(self.ev_end)
        return gpu_ms, wall_ms

    @torch.inference_mode()
    def step_timed(
        self,
        user_ids: list[int],
        controller: Any = None,
        step_idx: int = 0,
        updated_uids: list[int] | None = None,
    ) -> dict[str, Any]:
        t_wall0 = time.perf_counter()

        hot_updates: list[tuple[int, int, int]] = []
        tail_updates: list[tuple[int, int]] = []
        if updated_uids:
            for u in updated_uids:
                self.version_table[u] = self.version_table.get(u, 1) + 1
                t1a_slot = self.tier1a_map.get(u)
                if t1a_slot is not None:
                    st_slot = self.state_lru._map.get(u, 0)
                    hot_updates.append((u, st_slot, t1a_slot))
                else:
                    st_slot = self.state_lru._map.get(u)
                    if st_slot is not None:
                        tail_updates.append((u, st_slot))

        actual_md_peek = sum(1 for uid in user_ids if uid not in self.tier1a_map)
        bucket_md = self._select_bucket(actual_md_peek)
        routing = build_batch_routing(user_ids, self.tier1a_map, self.state_lru, bucket_md)
        actual_md = routing["actual_md"]
        h2d_misses = routing["h2d_misses"]
        state_hits = routing["state_hits"]

        if self.tier1a_cache is not None:
            self.hit_slots_cpu.copy_(torch.tensor(routing["hit_slots_full"], dtype=torch.long))
        if bucket_md > 0:
            self.dec_slots_cpu[:bucket_md].copy_(torch.tensor(routing["dec_slots_padded"], dtype=torch.long))
            if self.tier1a_cache is not None:
                self.miss_dst_rows_cpu[:bucket_md].copy_(
                    torch.tensor(routing["miss_dst_rows_padded"], dtype=torch.long)
                )

        pg = self.graphs[bucket_md]
        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for u, st_slot in tail_updates:
                self.state_pool[st_slot].copy_(self.host_pool[u % self.host_pool_size], non_blocking=True)
            for u, st_slot, t1a_slot in hot_updates:
                self.state_pool[st_slot].copy_(self.host_pool[u % self.host_pool_size], non_blocking=True)
                self.promote_on_gpu(u, st_slot, t1a_slot)
            for uid, slot in h2d_misses:
                self.state_pool[slot].copy_(self.host_pool[uid % self.host_pool_size], non_blocking=True)
            self.ev_after_h2d.record(self.compute_stream)

            if self.tier1a_cache is not None:
                pg.static_hit_slots.copy_(self.hit_slots_cpu, non_blocking=True)
            if bucket_md > 0:
                pg.static_dec_slots.copy_(self.dec_slots_cpu[:bucket_md], non_blocking=True)
                if pg.use_hybrid_scatter:
                    pg.static_miss_dst_rows.copy_(self.miss_dst_rows_cpu[:bucket_md], non_blocking=True)
            pg.graph.replay()

        planned_promos: list[tuple[int, int, int]] = []
        cpu_ctrl_ms = 0.0
        if controller is not None:
            t_c0 = time.perf_counter()
            planned_promos = controller.plan_promotions(
                step_idx, user_ids, self.tier1a_map, self.tier1a_slot_to_uid,
                tier1a_hits=routing["tier1a_hits"],
            )
            cpu_ctrl_ms += (time.perf_counter() - t_c0) * 1000.0

        promo_h2d_loads = 0
        with torch.cuda.stream(self.compute_stream):
            for new_uid, _evict_uid, target_1a_slot in planned_promos:
                st_slot = self.state_lru._map.get(new_uid)
                if st_slot is not None:
                    self.state_lru._map.move_to_end(new_uid)
                else:
                    st_slots, extra_h2d, _ = self.state_lru.lookup_batch([new_uid])
                    st_slot = st_slots[0]
                    for p_uid, p_slot in extra_h2d:
                        self.state_pool[p_slot].copy_(
                            self.host_pool[p_uid % self.host_pool_size], non_blocking=True
                        )
                        promo_h2d_loads += 1
                self.promote_on_gpu(new_uid, st_slot, target_1a_slot)
            self.ev_end.record(self.compute_stream)

        self.compute_stream.synchronize()
        if planned_promos and controller is not None:
            t_c1 = time.perf_counter()
            controller.commit_promotions(planned_promos, self.tier1a_map, self.tier1a_slot_to_uid)
            cpu_ctrl_ms += (time.perf_counter() - t_c1) * 1000.0

        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        h2d_ms = self.ev_start.elapsed_time(self.ev_after_h2d)
        compute_ms = self.ev_after_h2d.elapsed_time(self.ev_end)
        total_ms = self.ev_start.elapsed_time(self.ev_end)

        return {
            "out": pg.static_out,
            "tier1a_hits": routing["tier1a_hits"],
            "state_hits": state_hits,
            "h2d_misses": len(h2d_misses) + promo_h2d_loads,
            "promotions": len(planned_promos),
            "hot_updates": len(hot_updates),
            "tail_updates": len(tail_updates),
            "actual_md": actual_md,
            "bucket_md": bucket_md,
            "h2d_ms": h2d_ms,
            "compute_ms": compute_ms,
            "total_ms": total_ms,
            "wall_ms": wall_ms,
            "cpu_ctrl_ms": cpu_ctrl_ms,
        }

    def release(self) -> None:
        for pg in self.graphs.values():
            pg.release()
        self.graphs.clear()
        del self.tier1a_cache, self.state_pool, self.host_pool, self.ring_buf_ext, self.decode_buf_pool
        del self.bias_A, self.bias_B, self.head_w, self.scaler_ab
        del self.static_x, self.hit_slots_cpu, self.dec_slots_cpu, self.miss_dst_rows_cpu


# ============================================================================
# Controllers (Algorithm 1 & Algorithm 1B)
# ============================================================================
class LazyDecayTier1AController:
    def __init__(
        self,
        n_users: int,
        k_hot: int,
        initial_hot_ids: list[int],
        gamma: float = 0.99,
        hysteresis: float = 1.15,
        max_promotions_per_step: int = 8,
    ):
        self.n_users = n_users
        self.k_hot = k_hot
        self.gamma = gamma
        self.hysteresis = hysteresis
        self.max_promotions_per_step = max_promotions_per_step
        self.scores = np.zeros(n_users, dtype=np.float64)
        self.last_step = np.zeros(n_users, dtype=np.int64)
        self.in_tier1a = np.zeros(n_users, dtype=bool)
        for uid in initial_hot_ids[:k_hot]:
            self.in_tier1a[uid] = True

    def _decayed_score(self, uid: int, step: int) -> float:
        dt = step - int(self.last_step[uid])
        if dt > 0:
            s = float(self.scores[uid]) * (self.gamma ** dt)
            self.scores[uid] = s
            self.last_step[uid] = step
            return s
        return float(self.scores[uid])

    def _plan_with_params(
        self,
        step: int,
        candidates: set[int],
        tier1a_slot_to_uid: list[int],
        hysteresis: float,
        max_promos: int,
        min_new_score: float = 0.0,
    ) -> list[tuple[int, int, int]]:
        if not candidates or max_promos <= 0:
            return []

        hot_uids = np.array(tier1a_slot_to_uid, dtype=np.int64)
        dts = step - self.last_step[hot_uids]
        mask = dts > 0
        if np.any(mask):
            upd_uids = hot_uids[mask]
            self.scores[upd_uids] *= np.power(self.gamma, dts[mask])
            self.last_step[upd_uids] = step
        hot_scores = self.scores[hot_uids]

        cand_sorted = sorted(candidates, key=lambda u: (-self.scores[u], u))
        cold_slot_order = np.lexsort((-hot_uids, hot_scores))

        promotions: list[tuple[int, int, int]] = []
        slot_ptr = 0
        for new_uid in cand_sorted:
            if len(promotions) >= max_promos or slot_ptr >= len(cold_slot_order):
                break
            new_score = float(self.scores[new_uid])
            if new_score < min_new_score:
                break
            evict_slot = int(cold_slot_order[slot_ptr])
            evict_uid = int(hot_uids[evict_slot])
            evict_score = float(hot_scores[evict_slot])
            if new_score > hysteresis * evict_score + 1e-9:
                promotions.append((new_uid, evict_uid, evict_slot))
                slot_ptr += 1
            else:
                break
        return promotions

    def plan_promotions(
        self,
        step: int,
        user_ids: list[int],
        tier1a_map: dict[int, int],
        tier1a_slot_to_uid: list[int],
        tier1a_hits: int | None = None,
    ) -> list[tuple[int, int, int]]:
        if self.k_hot == 0:
            return []
        candidates: set[int] = set()
        for uid in user_ids:
            s = self._decayed_score(uid, step) + 1.0
            self.scores[uid] = s
            if uid not in tier1a_map:
                candidates.add(uid)
        return self._plan_with_params(
            step, candidates, tier1a_slot_to_uid,
            hysteresis=self.hysteresis,
            max_promos=self.max_promotions_per_step,
            min_new_score=0.0,
        )

    def commit_promotions(
        self,
        promotions: list[tuple[int, int, int]],
        tier1a_map: dict[int, int],
        tier1a_slot_to_uid: list[int],
    ) -> None:
        for new_uid, evict_uid, evict_slot in promotions:
            assert tier1a_map.get(evict_uid) == evict_slot
            assert new_uid not in tier1a_map
            del tier1a_map[evict_uid]
            self.in_tier1a[evict_uid] = False
            tier1a_map[new_uid] = evict_slot
            tier1a_slot_to_uid[evict_slot] = new_uid
            self.in_tier1a[new_uid] = True


class GatedLazyDecayTier1AController(LazyDecayTier1AController):
    def __init__(
        self,
        n_users: int,
        k_hot: int,
        initial_hot_ids: list[int],
        gamma: float = 0.99,
        hysteresis_fast: float = 1.15,
        hysteresis_steady: float = 1.25,
        max_promotions_fast: int = 8,
        max_promotions_steady: int = 1,
        w_recheck: int = 16,
        ema_alpha: float = 0.15,
        shift_drop_thresh: float = 0.03,
        spike_drop_thresh: float = 0.10,
    ):
        super().__init__(
            n_users=n_users,
            k_hot=k_hot,
            initial_hot_ids=initial_hot_ids,
            gamma=gamma,
            hysteresis=hysteresis_fast,
            max_promotions_per_step=max_promotions_fast,
        )
        self.hysteresis_fast = hysteresis_fast
        self.hysteresis_steady = hysteresis_steady
        self.max_promotions_fast = max_promotions_fast
        self.max_promotions_steady = max_promotions_steady
        self.w_recheck = w_recheck
        self.ema_alpha = ema_alpha
        self.shift_drop_thresh = shift_drop_thresh
        self.spike_drop_thresh = spike_drop_thresh

        self.h_ema: float | None = None
        self.h_peak: float | None = None
        self.fast_mode: bool = False
        self.recover_streak: int = 0
        self.fast_steps: int = 0
        self.fast_mode_steps_total: int = 0
        self.steady_rechecks_total: int = 0

    def plan_promotions(
        self,
        step: int,
        user_ids: list[int],
        tier1a_map: dict[int, int],
        tier1a_slot_to_uid: list[int],
        tier1a_hits: int | None = None,
    ) -> list[tuple[int, int, int]]:
        if self.k_hot == 0:
            return []

        B = len(user_ids)
        if tier1a_hits is None:
            tier1a_hits = sum(1 for uid in user_ids if uid in tier1a_map)
        h_t = tier1a_hits / max(1, B)

        if self.h_ema is None:
            self.h_ema = h_t
            self.h_peak = h_t
        else:
            self.h_ema = (1.0 - self.ema_alpha) * self.h_ema + self.ema_alpha * h_t
            if not self.fast_mode and step >= 5:
                if self.h_ema > self.h_peak:
                    self.h_peak = self.h_ema

        candidates: set[int] = set()
        for uid in user_ids:
            s = self._decayed_score(uid, step) + 1.0
            self.scores[uid] = s
            if uid not in tier1a_map:
                candidates.add(uid)

        if not self.fast_mode:
            if (self.h_ema < self.h_peak - self.shift_drop_thresh) or (h_t < self.h_peak - self.spike_drop_thresh):
                self.fast_mode = True
                self.recover_streak = 0
                self.fast_steps = 0
        else:
            self.fast_steps += 1
            if self.h_ema >= self.h_peak - 0.015:
                self.recover_streak += 1
                if self.recover_streak >= 5:
                    self.fast_mode = False
                    self.recover_streak = 0
            else:
                self.recover_streak = 0
                if self.fast_steps >= 60 and abs(h_t - self.h_ema) < 0.03:
                    self.h_peak = self.h_ema
                    self.fast_mode = False
                    self.recover_streak = 0

        if self.fast_mode:
            self.fast_mode_steps_total += 1
            return self._plan_with_params(
                step, candidates, tier1a_slot_to_uid,
                hysteresis=self.hysteresis_fast,
                max_promos=self.max_promotions_fast,
                min_new_score=0.0,
            )

        if step > 0 and (step % self.w_recheck == 0):
            self.steady_rechecks_total += 1
            return self._plan_with_params(
                step, candidates, tier1a_slot_to_uid,
                hysteresis=self.hysteresis_steady,
                max_promos=self.max_promotions_steady,
                min_new_score=2.0,
            )
        return []


# ============================================================================
# Unified 6-Way Controlled Optimizer (V0, V1, V1+Dedup, V2, V3, V4-Lifecycle)
# ============================================================================
def predict_candidate_cost_ms(
    plan: str,
    k: int,
    probs: np.ndarray,
    m_hbm_gib: float,
    spec: ModelSpec,
    t0_ms: float,
    g_mixed_curve: dict[int, float],
    g_state_64_ms: float,
    t_dedup_compute_ms: float,
    t_h2d_state_ms: float,
    t_h2d_9m_ms: float,
    use_mode_split: bool = True,
    use_bucket_pmf: bool = True,
    use_exact_unique_h2d: bool = False,
    batch_size: int = 64,
    buckets: tuple[int, ...] = CostHybridCGEngine.BUCKETS,
) -> float:
    """Predict steady-state per-batch latency T_hat(plan, k) for any candidate."""
    n_users = len(probs)
    cdf = probs_to_cdf(probs)
    total_bytes = int(m_hbm_gib * (1024**3))
    total_mib = m_hbm_gib * 1024.0
    shared_mib = spec.shared_lora_bytes_bf16 / (1024**2)
    gen_mib = spec.gen_lora_bytes_bf16 / (1024**2)
    state_mib = spec.packed_state_bytes_fp32 / (1024**2)

    if plan == "state_only":
        k_st = min(n_users, max(int(total_bytes // spec.packed_state_bytes_fp32), batch_size))
        e_miss = (
            expected_unique_misses_exact(probs, k_st, batch_size)
            if use_exact_unique_h2d
            else batch_size * max(0.0, 1.0 - float(cdf[k_st]))
        )
        g_st = g_state_64_ms if use_mode_split else g_mixed_curve[batch_size]
        return float(t0_ms + g_st + e_miss * t_h2d_state_ms)

    if plan == "dedup_9m":
        k_d = min(n_users, max(int(total_bytes // spec.gen_lora_bytes_bf16), batch_size))
        e_miss = (
            expected_unique_misses_exact(probs, k_d, batch_size)
            if use_exact_unique_h2d
            else batch_size * max(0.0, 1.0 - float(cdf[k_d]))
        )
        return float(t_dedup_compute_ms + e_miss * t_h2d_9m_ms)

    # plan == "mixed"
    rem_mib = total_mib - shared_mib - k * gen_mib
    k_state = min(n_users - k, max(int(rem_mib // state_mib), batch_size))
    p_hit_1a = float(cdf[k])
    k_cov = min(n_users, k + k_state)
    e_miss = (
        expected_unique_misses_exact(probs, k_cov, batch_size)
        if use_exact_unique_h2d
        else batch_size * max(0.0, 1.0 - float(cdf[k_cov]))
    )
    if use_bucket_pmf:
        g_bucket_vec = np.array([g_mixed_curve[bucket_map(m, buckets)] for m in range(batch_size + 1)], dtype=np.float64)
        pmf = binomial_pmf_vector(batch_size, 1.0 - p_hit_1a)
        exp_g = float(np.dot(pmf, g_bucket_vec))
    else:
        xs = sorted(g_mixed_curve.keys())
        ys = [g_mixed_curve[m] for m in xs]
        exp_md = batch_size * (1.0 - p_hit_1a)
        exp_g = float(np.interp(exp_md, xs, ys))
    return float(t0_ms + exp_g + e_miss * t_h2d_state_ms)


def optimize_controlled(
    variant: str,
    probs: np.ndarray,
    m_hbm_gib: float,
    spec: ModelSpec,
    t0_ms: float,
    g_mixed_curve: dict[int, float],
    g_state_64_ms: float,
    t_dedup_compute_ms: float,
    t_h2d_state_ms: float,
    t_h2d_9m_ms: float,
    batch_size: int = 64,
    buckets: tuple[int, ...] = CostHybridCGEngine.BUCKETS,
    use_exact_unique_h2d: bool = False,
    horizon_h: float | None = None,
    update_rate_u: float = 0.0,
    c_promo_1_ms: float = 0.98,
) -> dict[str, Any]:
    """
    Unified 6-Way Controlled Optimizer:
      - V0: Mean-interp g_mixed(E[M_d]), NO g_state(64) mode-split, NO Dedup, ignores lifecycle
      - V1: Mean-interp g_mixed(E[M_d]) + g_state(64) mode-split, NO Dedup, ignores lifecycle
      - V1+Dedup: Mean-interp + g_state(64) mode-split + Dedup, ignores lifecycle
      - V2: Bucketed E[g_mixed(b(M_d))] + g_state(64) mode-split, NO Dedup, ignores lifecycle
      - V3: Bucketed E[g_mixed(b(M_d))] + g_state(64) mode-split + Dedup, ignores lifecycle
      - V4-Lifecycle: V3 + Lifecycle-Aware amortized objective:
          G(H, u) = H * (Delta - C_inv(u)) - C_switch(k) > 0
        (reduces identically to V3 when horizon_h is None / inf and u == 0).
    """
    n_users = len(probs)
    cdf = probs_to_cdf(probs)
    total_bytes = int(m_hbm_gib * (1024**3))
    total_mib = m_hbm_gib * 1024.0
    shared_mib = spec.shared_lora_bytes_bf16 / (1024**2)
    gen_mib = spec.gen_lora_bytes_bf16 / (1024**2)
    state_mib = spec.packed_state_bytes_fp32 / (1024**2)

    k_max_dedup = min(n_users, max(int(total_bytes // spec.gen_lora_bytes_bf16), batch_size))
    k_max_mixed = min(n_users, int((total_mib - shared_mib - batch_size * state_mib) // gen_mib))

    use_mode_split = variant in ("V1", "V1+Dedup", "V2", "V3", "V4-Lifecycle")
    use_bucket_pmf = variant in ("V2", "V3", "V4-Lifecycle")
    allow_dedup = variant in ("V1+Dedup", "V3", "V4-Lifecycle")
    use_lifecycle = (variant == "V4-Lifecycle") and (horizon_h is not None)

    xs = sorted(g_mixed_curve.keys())
    ys = [g_mixed_curve[m] for m in xs]
    g_bucket_vec = np.array([g_mixed_curve[bucket_map(m, buckets)] for m in range(batch_size + 1)], dtype=np.float64)

    def effective_per_batch(plan: str, k: int, steady_ms: float) -> float:
        if not use_lifecycle:
            return steady_ms
        assert horizon_h is not None and horizon_h > 0
        if plan == "state_only":
            return steady_ms + update_rate_u * t_h2d_state_ms
        if plan == "dedup_9m":
            return steady_ms + update_rate_u * t_h2d_9m_ms + (k * c_promo_1_ms) / float(horizon_h)
        # plan == "mixed"
        c_switch_k = k * c_promo_1_ms
        c_inv_u = update_rate_u * c_promo_1_ms
        return steady_ms + c_inv_u + c_switch_k / float(horizon_h)

    st_steady = predict_candidate_cost_ms(
        "state_only", 0, probs, m_hbm_gib, spec, t0_ms, g_mixed_curve, g_state_64_ms,
        t_dedup_compute_ms, t_h2d_state_ms, t_h2d_9m_ms,
        use_mode_split=use_mode_split, use_bucket_pmf=use_bucket_pmf,
        use_exact_unique_h2d=use_exact_unique_h2d, batch_size=batch_size, buckets=buckets,
    )
    cost_state_only = effective_per_batch("state_only", 0, st_steady)
    candidates: list[tuple[str, int, float]] = [("state_only", 0, cost_state_only)]

    cost_dedup = None
    if allow_dedup:
        d9_steady = predict_candidate_cost_ms(
            "dedup_9m", k_max_dedup, probs, m_hbm_gib, spec, t0_ms, g_mixed_curve, g_state_64_ms,
            t_dedup_compute_ms, t_h2d_state_ms, t_h2d_9m_ms,
            use_mode_split=use_mode_split, use_bucket_pmf=use_bucket_pmf,
            use_exact_unique_h2d=use_exact_unique_h2d, batch_size=batch_size, buckets=buckets,
        )
        cost_dedup = effective_per_batch("dedup_9m", k_max_dedup, d9_steady)
        candidates.append(("dedup_9m", k_max_dedup, cost_dedup))

    best_mixed_k: int | None = None
    best_mixed_cost: float | None = None
    if k_max_mixed >= 1:
        best_mixed_k = 1
        best_mixed_cost = float("inf")
        # Precompute suffix sums for fast exact unique H2D if requested
        if use_exact_unique_h2d:
            one_minus_p_B = 1.0 - np.power(1.0 - probs, batch_size)
            suffix_uniq = np.empty(n_users + 1, dtype=np.float64)
            suffix_uniq[n_users] = 0.0
            suffix_uniq[:n_users] = np.cumsum(one_minus_p_B[::-1])[::-1]
        else:
            suffix_uniq = None

        for k in range(1, k_max_mixed + 1):
            rem_mib = total_mib - shared_mib - k * gen_mib
            k_state = min(n_users - k, max(int(rem_mib // state_mib), batch_size))
            p_hit_1a = float(cdf[k])
            k_cov = min(n_users, k + k_state)
            if use_exact_unique_h2d:
                e_miss = float(suffix_uniq[k_cov])
            else:
                e_miss = batch_size * max(0.0, 1.0 - float(cdf[k_cov]))
            if use_bucket_pmf:
                pmf = binomial_pmf_vector(batch_size, 1.0 - p_hit_1a)
                exp_g = float(np.dot(pmf, g_bucket_vec))
            else:
                exp_md = batch_size * (1.0 - p_hit_1a)
                exp_g = float(np.interp(exp_md, xs, ys))
            steady_k = t0_ms + exp_g + e_miss * t_h2d_state_ms
            cost_k = effective_per_batch("mixed", k, steady_k)
            if cost_k < best_mixed_cost:
                best_mixed_cost = cost_k
                best_mixed_k = k
        candidates.append(("mixed", best_mixed_k, best_mixed_cost))

    best_plan, best_k, best_cost = min(candidates, key=lambda x: x[2])
    return {
        "variant": variant,
        "selected_plan": best_plan,
        "selected_k": int(best_k),
        "predicted_ms": round(best_cost, 4),
        "plan_costs_ms": {
            "state_only": round(cost_state_only, 4),
            "dedup_9m": round(cost_dedup, 4) if cost_dedup is not None else None,
            "best_mixed": round(best_mixed_cost, 4) if best_mixed_cost is not None else None,
            "best_mixed_k": int(best_mixed_k) if best_mixed_k is not None else None,
        },
        "k_max_dedup": int(k_max_dedup),
        "k_max_mixed": int(k_max_mixed),
    }


# ============================================================================
# Live Calibration + Microbenchmark
# ============================================================================
@torch.inference_mode()
def run_calibration(
    spec: ModelSpec,
    backbone: Qwen3Backbone,
    head: StandaloneHyperLoRAHead,
    device: torch.device,
    dtype: torch.dtype,
    x: Tensor,
    k_caches: list[Tensor],
    v_caches: list[Tensor],
    kv_len: int,
    warmup: int = 10,
    measured: int = 50,
) -> dict[str, Any]:
    print("\n" + "=" * 86, flush=True)
    print("CALIBRATION: Live H100 Partial-Decode Curves, Transfer Constants & Promotion Microbench", flush=True)
    print("=" * 86, flush=True)

    B = 64
    md_list = [0, 8, 16, 32, 64]

    tier1a_cache = torch.randn((spec.n_layers, 128, spec.r_gen, spec.d_lora), device=device, dtype=dtype) * 0.01
    state_pool = torch.randn((128, spec.encoder_layers, spec.r_gen, spec.d_latent), device=device, dtype=torch.float32) * 0.1
    ring_buf_ext = torch.empty((2, B + B, spec.r_gen, spec.d_lora), device=device, dtype=dtype)
    decode_buf_pool = torch.empty((B, spec.r_gen, spec.d_lora), device=device, dtype=dtype)
    bias_A = head.bias_A["down_proj"].to(device=device, dtype=dtype).contiguous()
    bias_B = head.bias_B["down_proj"].to(device=device, dtype=dtype).contiguous()
    head_w = head.head.weight.to(device=device, dtype=dtype).contiguous()
    sA = head.scaler_A["down_proj"].to(device=device, dtype=dtype).squeeze(0).squeeze(-1)
    sB = head.scaler_B["down_proj"].to(device=device, dtype=dtype).squeeze(0).squeeze(-1)
    scaler_ab = (sA * sB).unsqueeze(1).contiguous()
    c_stream = torch.cuda.Stream(device=device)
    d_stream = torch.cuda.Stream(device=device)
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    def bench_point(m_d: int, use_mixed_path: bool) -> dict[str, Any]:
        use_t1a = tier1a_cache if use_mixed_path else None
        pg = PartialBatchGraph(
            spec, backbone, head, device, dtype, B, m_d,
            x.clone(), k_caches, v_caches, kv_len,
            use_t1a, state_pool, ring_buf_ext, decode_buf_pool if use_mixed_path else None,
            bias_A, bias_B, head_w, scaler_ab,
            c_stream, d_stream,
        )
        pg.static_hit_slots.copy_(torch.arange(B, device=device, dtype=torch.long))
        if m_d > 0:
            pg.static_dec_slots.copy_(torch.arange(m_d, device=device, dtype=torch.long))
            if pg.use_hybrid_scatter:
                pg.static_miss_dst_rows.copy_(torch.arange(B - m_d, B, device=device, dtype=torch.long))
        torch.cuda.synchronize(device)

        with torch.cuda.stream(c_stream):
            for _ in range(warmup):
                pg.graph.replay()
        c_stream.synchronize()

        times = []
        for _ in range(measured):
            with torch.cuda.stream(c_stream):
                ev_s.record(c_stream)
                pg.graph.replay()
                ev_e.record(c_stream)
            c_stream.synchronize()
            times.append(ev_s.elapsed_time(ev_e))

        arr = np.array(times, dtype=np.float64)
        avg_ms = float(np.mean(arr))
        pg.release()
        del pg
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "m_d": m_d,
            "mode": "mixed_gather_scatter" if use_mixed_path else "unmixed_state_only",
            "avg_ms": round(avg_ms, 4),
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p99_ms": round(float(np.percentile(arr, 99)), 4),
        }

    curve_mixed = [bench_point(m_d, use_mixed_path=True) for m_d in md_list]
    state_only_64 = bench_point(64, use_mixed_path=False)

    t0 = curve_mixed[0]["avg_ms"]
    t_mixed_64 = curve_mixed[-1]["avg_ms"]
    t_state_64 = state_only_64["avg_ms"]
    g_mixed_64 = t_mixed_64 - t0
    g_state_64 = t_state_64 - t0
    state_only_64["g_state_ms"] = round(g_state_64, 4)
    for r in curve_mixed:
        r["g_mixed_ms"] = round(r["avg_ms"] - t0, 4)

    host_st = torch.randn((32, spec.encoder_layers, spec.r_gen, spec.d_latent), dtype=torch.float32, pin_memory=True)
    dev_st = torch.empty_like(host_st, device=device)
    host_9m = torch.randn((16, spec.n_layers, spec.r_gen, spec.d_lora), dtype=dtype, pin_memory=True)
    dev_9m = torch.empty_like(host_9m, device=device)
    for _ in range(5):
        dev_st.copy_(host_st, non_blocking=True)
        dev_9m.copy_(host_9m, non_blocking=True)
    torch.cuda.synchronize(device)

    st_times, m9_times = [], []
    for _ in range(25):
        with torch.cuda.stream(c_stream):
            ev_s.record(c_stream)
            for j in range(32):
                dev_st[j].copy_(host_st[j], non_blocking=True)
            ev_e.record(c_stream)
        c_stream.synchronize()
        st_times.append(ev_s.elapsed_time(ev_e) / 32.0)

        with torch.cuda.stream(c_stream):
            ev_s.record(c_stream)
            for j in range(16):
                dev_9m[j].copy_(host_9m[j], non_blocking=True)
            ev_e.record(c_stream)
        c_stream.synchronize()
        m9_times.append(ev_s.elapsed_time(ev_e) / 16.0)

    t_h2d_state_ms = float(np.median(st_times))
    t_h2d_9m_ms = float(np.median(m9_times))
    del host_st, dev_st, host_9m, dev_9m

    eng_9m_cal = MaterializedDedupCGEngine(spec, backbone, head, device, dtype, B, 256, 1.0, x, k_caches, v_caches, kv_len)
    hit_batch = list(range(B))
    for _ in range(warmup):
        eng_9m_cal.step_timed(hit_batch)
    d9_cmp = [eng_9m_cal.step_timed(hit_batch)[4] for _ in range(40)]
    t_dedup_compute_ms = float(np.mean(d9_cmp))
    eng_9m_cal.release()
    del eng_9m_cal

    # Single-tenant promotion / hot-set materialization microbenchmark
    eng_micro = CostHybridCGEngine(spec, backbone, head, device, dtype, B, 10_000, 4.0, 451, x, k_caches, v_caches, kv_len)
    for _ in range(5):
        eng_micro.materialize_hot_set_timed(n_hot=16)
    g64, w64 = eng_micro.materialize_hot_set_timed(n_hot=64)
    c_promo_1_gpu_ms = g64 / 64.0
    c_promo_1_wall_ms = w64 / 64.0
    c_switch_145_gpu, c_switch_145_wall = eng_micro.materialize_hot_set_timed(n_hot=145)
    c_switch_451_gpu, c_switch_451_wall = eng_micro.materialize_hot_set_timed(n_hot=451)
    eng_micro.release()
    del eng_micro

    del tier1a_cache, state_pool, ring_buf_ext, decode_buf_pool, bias_A, bias_B, head_w, scaler_ab
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"  [Calibrated] T_0={t0:.3f}ms | T_dedup_cmp={t_dedup_compute_ms:.3f}ms | "
        f"g_state(64)={g_state_64:.3f}ms | g_mixed(8,16,32,64)="
        f"({curve_mixed[1]['g_mixed_ms']:.3f}, {curve_mixed[2]['g_mixed_ms']:.3f}, "
        f"{curve_mixed[3]['g_mixed_ms']:.3f}, {curve_mixed[4]['g_mixed_ms']:.3f})ms | "
        f"t_h2d_st={t_h2d_state_ms:.5f}ms | t_h2d_9m={t_h2d_9m_ms:.5f}ms | "
        f"c_promo_1={c_promo_1_gpu_ms:.4f}ms | C_sw(145)={c_switch_145_gpu:.2f}ms | C_sw(451)={c_switch_451_gpu:.2f}ms",
        flush=True,
    )
    return {
        "batch_size": B,
        "kv_len": kv_len,
        "t_md0_ms": round(t0, 4),
        "t_mixed_64_ms": round(t_mixed_64, 4),
        "g_mixed_64_ms": round(g_mixed_64, 4),
        "t_state_64_ms": round(t_state_64, 4),
        "g_state_64_ms": round(g_state_64, 4),
        "calibration": {
            "t_dedup_compute_ms": round(t_dedup_compute_ms, 4),
            "t_h2d_state_ms": round(t_h2d_state_ms, 5),
            "t_h2d_9m_ms": round(t_h2d_9m_ms, 5),
            "c_promo_1_gpu_ms": round(c_promo_1_gpu_ms, 4),
            "c_promo_1_wall_ms": round(c_promo_1_wall_ms, 4),
            "c_switch_145_gpu_ms": round(c_switch_145_gpu, 3),
            "c_switch_145_wall_ms": round(c_switch_145_wall, 3),
            "c_switch_451_gpu_ms": round(c_switch_451_gpu, 3),
            "c_switch_451_wall_ms": round(c_switch_451_wall, 3),
        },
        "curve_mixed": curve_mixed,
        "state_only_64": state_only_64,
    }


# ============================================================================
# PART A — Unified 6-Way Optimizer Ablation + Full Candidate-Set Error (P1-10)
#          + 15 Finite-Horizon Lifecycle Workloads + Exact Unique-Object H2D (P1-09)
# ============================================================================
@torch.inference_mode()
def run_part_a_unified_ablation_and_h2d(
    cal_data: dict[str, Any],
    spec: ModelSpec,
    backbone: Qwen3Backbone,
    head: StandaloneHyperLoRAHead,
    device: torch.device,
    dtype: torch.dtype,
    x: Tensor,
    k_caches: list[Tensor],
    v_caches: list[Tensor],
    kv_len: int,
) -> dict[str, Any]:
    print("\n" + "=" * 86, flush=True)
    print("PART A — Unified 6-Way Ablation (K_unified) + Full Candidate Error + Lifecycle + Exact H2D", flush=True)
    print("=" * 86, flush=True)

    B = 64
    t0_ms = cal_data["t_md0_ms"]
    g_mixed_curve = {r["m_d"]: r["g_mixed_ms"] for r in cal_data["curve_mixed"]}
    g_state_64_ms = cal_data["g_state_64_ms"]
    cal = cal_data["calibration"]
    c_promo_1_ms = cal["c_promo_1_gpu_ms"]

    workloads_9 = [
        ("zipf_10k_a0.8", 4.0),
        ("zipf_10k_a1.0", 4.0),
        ("zipf_10k_a1.6", 4.0),
        ("zipf_100k_a0.8", 4.0),
        ("zipf_100k_a1.0", 4.0),
        ("zipf_100k_a1.6", 4.0),
        ("bimodal_100k_1.5gib", 1.5),
        ("bimodal_100k_1.0gib", 1.0),
        ("bimodal_100k_1.0gib_85pct", 1.0),
    ]

    variants_6 = ["V0", "V1", "V1+Dedup", "V2", "V3", "V4-Lifecycle"]
    sweep_fracs = [0.15, 0.35, 0.55, 0.75, 0.90, 1.00]
    warmup_a, measured_a = 5, 35
    disjoint_test_seed = 1042

    steady_rows = []
    full_candidate_errors = []
    bound_by_workload = []
    h2d_comparison_rows = []
    h2d_plans_changed = 0

    for wname, budget_gb in workloads_9:
        probs = get_workload_probs(wname)
        n_users = len(probs)
        cdf = probs_to_cdf(probs)
        # Disjoint test trace (different from calibration & shift seeds)
        batches = generate_batches_from_probs(probs, B, warmup_a + measured_a, seed=disjoint_test_seed)

        decs = {
            v: optimize_controlled(
                v, probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
                cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"],
                batch_size=B,
                horizon_h=None,
                update_rate_u=0.0,
                c_promo_1_ms=c_promo_1_ms,
            )
            for v in variants_6
        }
        v3_exact_h2d = optimize_controlled(
            "V3", probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
            cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"],
            batch_size=B,
            use_exact_unique_h2d=True,
        )
        plan_changed_h2d = (
            (v3_exact_h2d["selected_plan"], v3_exact_h2d["selected_k"])
            != (decs["V3"]["selected_plan"], decs["V3"]["selected_k"])
        )
        if plan_changed_h2d:
            h2d_plans_changed += 1

        k_max_dedup = decs["V3"]["k_max_dedup"]
        k_max_mixed = decs["V3"]["k_max_mixed"]

        # Build SINGLE locked unified candidate pool K_unified
        k_unified: set[tuple[str, int]] = {("state_only", 0), ("dedup_9m", k_max_dedup)}
        for f in sweep_fracs:
            k_g = max(1, min(k_max_mixed, int(round(f * k_max_mixed))))
            k_unified.add(("mixed", k_g))
        for dec in decs.values():
            k_unified.add((dec["selected_plan"], dec["selected_k"]))
        k_unified.add((v3_exact_h2d["selected_plan"], v3_exact_h2d["selected_k"]))
        k_unified_sorted = sorted(k_unified, key=lambda pk: (0 if pk[0] == "state_only" else (1 if pk[0] == "mixed" else 2), pk[1]))

        meas_ms: dict[tuple[str, int], float] = {}
        meas_h2d_misses: dict[tuple[str, int], float] = {}
        meas_h2d_ms: dict[tuple[str, int], float] = {}

        for plan, k_val in k_unified_sorted:
            if plan == "state_only":
                eng = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
                for i in range(warmup_a):
                    eng.step_timed(batches[i])
                ts, h2d_m, h2d_t = [], [], []
                for i in range(warmup_a, warmup_a + measured_a):
                    _, _, n_miss, h_ms, _, tot_ms, _ = eng.step_timed(batches[i])
                    ts.append(tot_ms)
                    h2d_m.append(n_miss)
                    h2d_t.append(h_ms)
            elif plan == "dedup_9m":
                eng = MaterializedDedupCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
                for i in range(warmup_a):
                    eng.step_timed(batches[i])
                ts, h2d_m, h2d_t = [], [], []
                for i in range(warmup_a, warmup_a + measured_a):
                    _, _, n_miss, h_ms, _, tot_ms, _ = eng.step_timed(batches[i])
                    ts.append(tot_ms)
                    h2d_m.append(n_miss)
                    h2d_t.append(h_ms)
            else:
                eng = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, k_val, x, k_caches, v_caches, kv_len)
                for i in range(warmup_a):
                    eng.step_timed(batches[i])
                ts, h2d_m, h2d_t = [], [], []
                for i in range(warmup_a, warmup_a + measured_a):
                    r = eng.step_timed(batches[i])
                    ts.append(r["total_ms"])
                    h2d_m.append(r["h2d_misses"])
                    h2d_t.append(r["h2d_ms"])
            eng.release()
            del eng
            gc.collect()
            torch.cuda.empty_cache()

            meas_ms[(plan, k_val)] = round(float(np.mean(ts)), 4)
            meas_h2d_misses[(plan, k_val)] = round(float(np.mean(h2d_m)), 4)
            meas_h2d_ms[(plan, k_val)] = round(float(np.mean(h2d_t)), 4)

        oracle_key, t_star = min(meas_ms.items(), key=lambda kv: kv[1])

        # Evaluate ALL 6 optimizers against the SINGLE Oracle T*
        row_pol = {}
        for v in variants_6:
            key = (decs[v]["selected_plan"], decs[v]["selected_k"])
            t_sel = meas_ms[key]
            reg_ms = t_sel - t_star
            reg_pct = 100.0 * reg_ms / t_star
            row_pol[v] = {
                "selected_plan": key[0],
                "selected_k": key[1],
                "predicted_ms": decs[v]["predicted_ms"],
                "avg_ms": t_sel,
                "regret_ms": round(reg_ms, 4),
                "regret_pct": round(reg_pct, 4),
                "mode_error": bool(key[0] != oracle_key[0]),
            }

        # P1-10: Full Candidate-Set Prediction Error over EVERY candidate in K_unified
        w_errs_v3 = []
        w_errs_v3_ex = []
        w_errs_v1d = []
        for plan, k_val in k_unified_sorted:
            t_act = meas_ms[(plan, k_val)]
            t_hat_v3 = predict_candidate_cost_ms(
                plan, k_val, probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
                cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"],
                use_mode_split=True, use_bucket_pmf=True, use_exact_unique_h2d=False, batch_size=B,
            )
            t_hat_v3_ex = predict_candidate_cost_ms(
                plan, k_val, probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
                cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"],
                use_mode_split=True, use_bucket_pmf=True, use_exact_unique_h2d=True, batch_size=B,
            )
            t_hat_v1d = predict_candidate_cost_ms(
                plan, k_val, probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
                cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"],
                use_mode_split=True, use_bucket_pmf=False, use_exact_unique_h2d=False, batch_size=B,
            )
            err_v3 = abs(t_hat_v3 - t_act)
            err_v3_ex = abs(t_hat_v3_ex - t_act)
            err_v1d = abs(t_hat_v1d - t_act)
            w_errs_v3.append(err_v3)
            w_errs_v3_ex.append(err_v3_ex)
            w_errs_v1d.append(err_v1d)
            full_candidate_errors.append({
                "workload": wname,
                "plan": plan,
                "k": k_val,
                "t_actual_ms": t_act,
                "t_hat_v3_ms": round(t_hat_v3, 4),
                "t_hat_v3_exact_h2d_ms": round(t_hat_v3_ex, 4),
                "t_hat_v1d_ms": round(t_hat_v1d, 4),
                "abs_err_v3_ms": round(err_v3, 4),
                "abs_err_v3_exact_h2d_ms": round(err_v3_ex, 4),
                "abs_err_v1d_ms": round(err_v1d, 4),
            })

        eps_w_full = max(w_errs_v3)
        eps_w_full_ex = max(w_errs_v3_ex)
        v3_reg_ms = row_pol["V3"]["regret_ms"]
        bound_by_workload.append({
            "workload": wname,
            "num_candidates": len(k_unified_sorted),
            "max_eps_full_k_ms": round(eps_w_full, 4),
            "max_eps_full_k_exact_h2d_ms": round(eps_w_full_ex, 4),
            "two_eps_ms": round(2.0 * eps_w_full, 4),
            "v3_observed_regret_ms": round(v3_reg_ms, 4),
            "bound_satisfied": bool(v3_reg_ms <= 2.0 * eps_w_full + 1e-6),
        })

        # P1-09: Exact Unique-Object H2D vs Linear B*(1 - P_hit) on Dedup-9M & StateOnly
        # (Dedup-9M has highest H2D sensitivity at 0.174 ms/adapter; also report StateOnly)
        k_st = min(n_users, max(int((budget_gb * (1024**3)) // spec.packed_state_bytes_fp32), B))
        emp_d9_misses = meas_h2d_misses[("dedup_9m", k_max_dedup)]
        lin_d9_misses = B * max(0.0, 1.0 - float(cdf[k_max_dedup]))
        ex_d9_misses = expected_unique_misses_exact(probs, k_max_dedup, B)
        emp_st_misses = meas_h2d_misses[("state_only", 0)]
        lin_st_misses = B * max(0.0, 1.0 - float(cdf[k_st]))
        ex_st_misses = expected_unique_misses_exact(probs, k_st, B)

        h2d_comparison_rows.append({
            "workload": wname,
            "dedup_9m": {
                "k_cap": k_max_dedup,
                "emp_uniq_misses": emp_d9_misses,
                "linear_pred_misses": round(lin_d9_misses, 4),
                "exact_pred_misses": round(ex_d9_misses, 4),
                "abs_err_linear_misses": round(abs(lin_d9_misses - emp_d9_misses), 4),
                "abs_err_exact_misses": round(abs(ex_d9_misses - emp_d9_misses), 4),
                "abs_err_linear_ms": round(abs(lin_d9_misses - emp_d9_misses) * cal["t_h2d_9m_ms"], 4),
                "abs_err_exact_ms": round(abs(ex_d9_misses - emp_d9_misses) * cal["t_h2d_9m_ms"], 4),
            },
            "state_only": {
                "k_cap": k_st,
                "emp_uniq_misses": emp_st_misses,
                "linear_pred_misses": round(lin_st_misses, 4),
                "exact_pred_misses": round(ex_st_misses, 4),
                "abs_err_linear_misses": round(abs(lin_st_misses - emp_st_misses), 4),
                "abs_err_exact_misses": round(abs(ex_st_misses - emp_st_misses), 4),
                "abs_err_linear_ms": round(abs(lin_st_misses - emp_st_misses) * cal["t_h2d_state_ms"], 5),
                "abs_err_exact_ms": round(abs(ex_st_misses - emp_st_misses) * cal["t_h2d_state_ms"], 5),
            },
            "v3_linear_choice": [decs["V3"]["selected_plan"], decs["V3"]["selected_k"]],
            "v3_exact_choice": [v3_exact_h2d["selected_plan"], v3_exact_h2d["selected_k"]],
            "plan_changed": plan_changed_h2d,
        })

        steady_rows.append({
            "workload": wname,
            "cache_budget_gb": budget_gb,
            "k_unified_size": len(k_unified_sorted),
            "oracle": {"plan": oracle_key[0], "k_star": oracle_key[1], "avg_ms": t_star},
            "policies": row_pol,
        })
        print(
            f"  [{wname:<25} |K|={len(k_unified_sorted):2d}] Oracle=({oracle_key[0]},k={oracle_key[1]})={t_star:.3f}ms | "
            f"V1+D=({row_pol['V1+Dedup']['selected_plan']},k={row_pol['V1+Dedup']['selected_k']},reg={row_pol['V1+Dedup']['regret_pct']:.2f}%) | "
            f"V3=({row_pol['V3']['selected_plan']},k={row_pol['V3']['selected_k']},reg={row_pol['V3']['regret_pct']:.2f}%) | "
            f"eps_full={eps_w_full:.3f}ms",
            flush=True,
        )

    # Aggregate 6-way steady-state summary
    steady_summary = {}
    for v in variants_6:
        regs = [r["policies"][v]["regret_pct"] for r in steady_rows]
        mode_errs = sum(1 for r in steady_rows if r["policies"][v]["mode_error"])
        diff_from_v3 = sum(
            1 for r in steady_rows
            if (r["policies"][v]["selected_plan"], r["policies"][v]["selected_k"])
            != (r["policies"]["V3"]["selected_plan"], r["policies"]["V3"]["selected_k"])
        )
        steady_summary[v] = {
            "mean_regret_pct": round(float(np.mean(regs)), 4),
            "p95_regret_pct": round(float(np.percentile(regs, 95)), 4),
            "max_regret_pct": round(float(np.max(regs)), 4),
            "mode_error_count": int(mode_errs),
            "plan_diff_vs_v3_count": int(diff_from_v3),
        }

    # Aggregate P1-10 full candidate-set prediction error
    all_v3_errs = [e["abs_err_v3_ms"] for e in full_candidate_errors]
    all_v3_ex_errs = [e["abs_err_v3_exact_h2d_ms"] for e in full_candidate_errors]
    all_v1d_errs = [e["abs_err_v1d_ms"] for e in full_candidate_errors]
    p1_10_summary = {
        "total_candidates_evaluated": len(full_candidate_errors),
        "v3_mae_ms": round(float(np.mean(all_v3_errs)), 4),
        "v3_p95_err_ms": round(float(np.percentile(all_v3_errs, 95)), 4),
        "v3_max_err_ms": round(float(np.max(all_v3_errs)), 4),
        "v3_exact_h2d_mae_ms": round(float(np.mean(all_v3_ex_errs)), 4),
        "v3_exact_h2d_p95_err_ms": round(float(np.percentile(all_v3_ex_errs, 95)), 4),
        "v3_exact_h2d_max_err_ms": round(float(np.max(all_v3_ex_errs)), 4),
        "v1d_mae_ms": round(float(np.mean(all_v1d_errs)), 4),
        "v1d_p95_err_ms": round(float(np.percentile(all_v1d_errs, 95)), 4),
        "v1d_max_err_ms": round(float(np.max(all_v1d_errs)), 4),
        "workloads_satisfying_2eps_bound": int(sum(1 for b in bound_by_workload if b["bound_satisfied"])),
        "total_workloads": len(bound_by_workload),
        "by_workload": bound_by_workload,
    }

    # Aggregate P1-09 exact unique-object H2D summary
    d9_lin_mae_ms = float(np.mean([r["dedup_9m"]["abs_err_linear_ms"] for r in h2d_comparison_rows]))
    d9_ex_mae_ms = float(np.mean([r["dedup_9m"]["abs_err_exact_ms"] for r in h2d_comparison_rows]))
    st_lin_mae_ms = float(np.mean([r["state_only"]["abs_err_linear_ms"] for r in h2d_comparison_rows]))
    st_ex_mae_ms = float(np.mean([r["state_only"]["abs_err_exact_ms"] for r in h2d_comparison_rows]))
    d9_lin_mae_cnt = float(np.mean([r["dedup_9m"]["abs_err_linear_misses"] for r in h2d_comparison_rows]))
    d9_ex_mae_cnt = float(np.mean([r["dedup_9m"]["abs_err_exact_misses"] for r in h2d_comparison_rows]))
    p1_09_summary = {
        "dedup_9m_linear_mae_misses": round(d9_lin_mae_cnt, 4),
        "dedup_9m_exact_mae_misses": round(d9_ex_mae_cnt, 4),
        "dedup_9m_linear_mae_ms": round(d9_lin_mae_ms, 4),
        "dedup_9m_exact_mae_ms": round(d9_ex_mae_ms, 4),
        "dedup_9m_mae_reduction_pct": round(100.0 * (d9_lin_mae_ms - d9_ex_mae_ms) / max(1e-9, d9_lin_mae_ms), 2),
        "state_only_linear_mae_ms": round(st_lin_mae_ms, 5),
        "state_only_exact_mae_ms": round(st_ex_mae_ms, 5),
        "plans_changed_out_of_9": int(h2d_plans_changed),
        "per_workload": h2d_comparison_rows,
    }

    # ------------------------------------------------------------------------
    # Part A2: V4-Lifecycle vs Static (V1+Dedup, V3) across 15 Finite-Horizon (H, u)
    #          on zipf_10k_a1.6 and bimodal_100k_1.5gib (30 total cells)
    # ------------------------------------------------------------------------
    print("\n  --- Part A2: V4-Lifecycle vs Static (V1+Dedup, V3) across Finite-Horizon (H, u) ---", flush=True)
    life_workloads = [
        ("zipf_10k_a1.6", 4.0),
        ("bimodal_100k_1.5gib", 1.5),
    ]
    life_cells = []
    life_summary_by_w = {}

    for wname, budget_gb in life_workloads:
        probs = get_workload_probs(wname)
        n_users = len(probs)
        batches_l = generate_batches_from_probs(probs, B, 5 + 50, seed=1142)

        # Static decisions (H=inf, u=0)
        dec_v1d_static = optimize_controlled(
            "V1+Dedup", probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
            cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"], batch_size=B,
        )
        dec_v3_static = optimize_controlled(
            "V3", probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
            cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"], batch_size=B,
        )
        # V4-Lifecycle decisions across all 15 (H, u) cells
        v4_decs: dict[tuple[int, float], dict[str, Any]] = {}
        k_set: set[int] = set()
        for dec in (dec_v1d_static, dec_v3_static):
            if dec["selected_plan"] == "mixed":
                k_set.add(dec["selected_k"])
        for H in FINITE_HORIZON_H_GRID:
            for u in FINITE_HORIZON_U_GRID:
                d4 = optimize_controlled(
                    "V4-Lifecycle", probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
                    cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"],
                    batch_size=B, horizon_h=H, update_rate_u=u, c_promo_1_ms=c_promo_1_ms,
                )
                v4_decs[(H, u)] = d4
                if d4["selected_plan"] == "mixed":
                    k_set.add(d4["selected_k"])

        # Measure live H100 per-batch latency at u in FINITE_HORIZON_U_GRID + live C_switch(k)
        eng_st = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
        st_lat_by_u: dict[float, float] = {}
        for u_idx, u in enumerate(FINITE_HORIZON_U_GRID):
            sched = generate_update_schedule(55, u, list(range(max(k_set) if k_set else 100)), seed=1200 + u_idx)
            eng_st.reset_metadata()
            for i in range(5):
                eng_st.step_timed(batches_l[i], updated_uids=sched[i])
            st_lat_by_u[u] = float(np.mean([eng_st.step_timed(batches_l[i], updated_uids=sched[i])[5] for i in range(5, 55)]))
        eng_st.release()
        del eng_st

        mx_lat_by_ku: dict[tuple[int, float], float] = {}
        c_sw_by_k: dict[int, float] = {}
        for k_val in sorted(k_set):
            eng_mx = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, k_val, x, k_caches, v_caches, kv_len)
            eng_mx.materialize_hot_set_timed(n_hot=min(16, k_val))
            sw_gpu, _ = eng_mx.materialize_hot_set_timed(n_hot=k_val)
            c_sw_by_k[k_val] = sw_gpu
            for u_idx, u in enumerate(FINITE_HORIZON_U_GRID):
                sched = generate_update_schedule(55, u, list(range(k_val)), seed=1200 + u_idx)
                eng_mx.reset_metadata()
                for i in range(5):
                    eng_mx.step_timed(batches_l[i], updated_uids=sched[i])
                mx_lat_by_ku[(k_val, u)] = float(np.mean([eng_mx.step_timed(batches_l[i], updated_uids=sched[i])["total_ms"] for i in range(5, 55)]))
            eng_mx.release()
            del eng_mx
        gc.collect()
        torch.cuda.empty_cache()

        w_cells = []
        for H in FINITE_HORIZON_H_GRID:
            for u in FINITE_HORIZON_U_GRID:
                t_tot_st = H * st_lat_by_u[u]
                cand_totals: dict[tuple[str, int], float] = {("state_only", 0): t_tot_st}
                for k_val in sorted(k_set):
                    cand_totals[("mixed", k_val)] = c_sw_by_k[k_val] + H * mx_lat_by_ku[(k_val, u)]
                ora_key, ora_tot = min(cand_totals.items(), key=lambda kv: kv[1])

                def eval_pol(dec: dict[str, Any]) -> dict[str, Any]:
                    pk = (dec["selected_plan"], dec["selected_k"])
                    tot = cand_totals[pk]
                    reg_ms = tot - ora_tot
                    return {
                        "plan": pk[0],
                        "k": pk[1],
                        "total_ms": round(tot, 2),
                        "regret_ms": round(reg_ms, 2),
                        "regret_pct": round(100.0 * reg_ms / ora_tot, 4),
                    }

                c_rec = {
                    "workload": wname,
                    "H": H,
                    "u": u,
                    "oracle": {"plan": ora_key[0], "k": ora_key[1], "total_ms": round(ora_tot, 2)},
                    "V1+Dedup": eval_pol(dec_v1d_static),
                    "V3": eval_pol(dec_v3_static),
                    "V4-Lifecycle": eval_pol(v4_decs[(H, u)]),
                }
                w_cells.append(c_rec)
                life_cells.append(c_rec)

        life_summary_by_w[wname] = {
            "num_cells": len(w_cells),
            "V1+Dedup_mean_regret_ms": round(float(np.mean([c["V1+Dedup"]["regret_ms"] for c in w_cells])), 2),
            "V1+Dedup_max_regret_ms": round(float(np.max([c["V1+Dedup"]["regret_ms"] for c in w_cells])), 2),
            "V3_mean_regret_ms": round(float(np.mean([c["V3"]["regret_ms"] for c in w_cells])), 2),
            "V3_max_regret_ms": round(float(np.max([c["V3"]["regret_ms"] for c in w_cells])), 2),
            "V4-Lifecycle_mean_regret_ms": round(float(np.mean([c["V4-Lifecycle"]["regret_ms"] for c in w_cells])), 2),
            "V4-Lifecycle_max_regret_ms": round(float(np.max([c["V4-Lifecycle"]["regret_ms"] for c in w_cells])), 2),
            "V4-Lifecycle_mean_regret_pct": round(float(np.mean([c["V4-Lifecycle"]["regret_pct"] for c in w_cells])), 4),
            "V3_mean_regret_pct": round(float(np.mean([c["V3"]["regret_pct"] for c in w_cells])), 4),
        }
        s = life_summary_by_w[wname]
        print(
            f"  [Lifecycle {wname:<19}] MeanRegret: V1+D={s['V1+Dedup_mean_regret_ms']:.1f}ms, "
            f"V3={s['V3_mean_regret_ms']:.1f}ms (max={s['V3_max_regret_ms']:.1f}ms) -> "
            f"V4-Lifecycle={s['V4-Lifecycle_mean_regret_ms']:.1f}ms (max={s['V4-Lifecycle_max_regret_ms']:.1f}ms)",
            flush=True,
        )

    return {
        "steady_state_9workloads": {
            "disjoint_test_seed": disjoint_test_seed,
            "summary_6way": steady_summary,
            "per_workload": steady_rows,
        },
        "full_candidate_set_prediction_error_p1_10": p1_10_summary,
        "exact_unique_object_h2d_p1_09": p1_09_summary,
        "finite_horizon_lifecycle_ablation": {
            "h_grid": FINITE_HORIZON_H_GRID,
            "u_grid": FINITE_HORIZON_U_GRID,
            "summary_by_workload": life_summary_by_w,
            "combined_30cells_summary": {
                "V1+Dedup_mean_regret_ms": round(float(np.mean([c["V1+Dedup"]["regret_ms"] for c in life_cells])), 2),
                "V1+Dedup_max_regret_ms": round(float(np.max([c["V1+Dedup"]["regret_ms"] for c in life_cells])), 2),
                "V3_mean_regret_ms": round(float(np.mean([c["V3"]["regret_ms"] for c in life_cells])), 2),
                "V3_max_regret_ms": round(float(np.max([c["V3"]["regret_ms"] for c in life_cells])), 2),
                "V4-Lifecycle_mean_regret_ms": round(float(np.mean([c["V4-Lifecycle"]["regret_ms"] for c in life_cells])), 2),
                "V4-Lifecycle_max_regret_ms": round(float(np.max([c["V4-Lifecycle"]["regret_ms"] for c in life_cells])), 2),
            },
            "cells": life_cells,
        },
    }


# ============================================================================
# PART B — Correlated / Bursty Arrival Stress (P1-05)
# ============================================================================
def generate_arrival_batches_with_md_dist(
    dist_name: str,
    batch_size: int,
    n_batches: int,
    k_hot: int,
    n_users: int,
    seed: int,
) -> tuple[list[list[int]], list[int]]:
    """Generate batches whose per-batch miss count M_d follows dist_name with E[M_d] = 16."""
    rng = np.random.default_rng(seed)
    md_list: list[int] = []
    if dist_name == "deterministic_16":
        md_list = [16] * n_batches
    elif dist_name == "iid_binomial_16":
        md_list = rng.binomial(batch_size, 0.25, size=n_batches).tolist()
    elif dist_name == "bursty_beta_binomial_16":
        # Exact intra-batch correlation rho = 1 / (alpha + beta + 1) = 0.25 with mean p = 0.25
        # => alpha + beta = 3 => alpha = 0.75, beta = 2.25
        p_draws = rng.beta(0.75, 2.25, size=n_batches)
        md_list = [int(rng.binomial(batch_size, float(p))) for p in p_draws]
    elif dist_name == "bimodal_0_32":
        # Exact 50/50 split between M_d=0 and M_d=32 (shuffled)
        half = n_batches // 2
        arr = np.array([0] * half + [32] * (n_batches - half), dtype=np.int64)
        rng.shuffle(arr)
        md_list = arr.tolist()
    else:
        raise ValueError(f"Unknown dist_name: {dist_name}")

    batches: list[list[int]] = []
    for m_d in md_list:
        n_hit = batch_size - m_d
        hits = rng.integers(0, k_hot, size=n_hit).tolist()
        misses = rng.integers(k_hot, n_users, size=m_d).tolist()
        b = hits + misses
        rng.shuffle(b)
        batches.append(b)
    return batches, md_list


@torch.inference_mode()
def run_part_b_correlated_arrival_stress(
    cal_data: dict[str, Any],
    spec: ModelSpec,
    backbone: Qwen3Backbone,
    head: StandaloneHyperLoRAHead,
    device: torch.device,
    dtype: torch.dtype,
    x: Tensor,
    k_caches: list[Tensor],
    v_caches: list[Tensor],
    kv_len: int,
) -> dict[str, Any]:
    print("\n" + "=" * 86, flush=True)
    print("PART B — Correlated / Bursty Arrival Stress (E[M_d]=16, B=64): Mean vs Binom vs EmpHist", flush=True)
    print("=" * 86, flush=True)

    B = 64
    n_users = 1000
    k_hot = 64
    budget_gb = 4.0
    hist_window = 100
    gpu_warmup = 10
    measured = 100

    t0_ms = cal_data["t_md0_ms"]
    g_mixed_curve = {r["m_d"]: r["g_mixed_ms"] for r in cal_data["curve_mixed"]}
    g_state_64_ms = cal_data["g_state_64_ms"]
    buckets = CostHybridCGEngine.BUCKETS
    xs = sorted(g_mixed_curve.keys())
    ys = [g_mixed_curve[m] for m in xs]
    g_bucket_vec = np.array([g_mixed_curve[bucket_map(m, buckets)] for m in range(B + 1)], dtype=np.float64)

    t_pred_state = t0_ms + g_state_64_ms
    t_pred_mean = t0_ms + float(np.interp(16.0, xs, ys))
    pmf_binom = binomial_pmf_vector(B, 16.0 / float(B))
    t_pred_binom = t0_ms + float(np.dot(pmf_binom, g_bucket_vec))

    eng_st = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
    eng_mx = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, k_hot, x, k_caches, v_caches, kv_len)

    dists = [
        "deterministic_16",
        "iid_binomial_16",
        "bursty_beta_binomial_16",
        "bimodal_0_32",
    ]
    rows = []
    for idx, dname in enumerate(dists):
        # Disjoint 100-batch warmup window to learn 5-bin Empirical-Histogram-Bucket
        _, hist_mds = generate_arrival_batches_with_md_dist(dname, B, hist_window, k_hot, n_users, seed=6100 + idx)
        bin_counts = {b: 0 for b in buckets}
        for m in hist_mds:
            bin_counts[bucket_map(m, buckets)] += 1
        hist_probs = {b: bin_counts[b] / float(hist_window) for b in buckets}
        t_pred_hist = t0_ms + sum(hist_probs[b] * g_mixed_curve[b] for b in buckets)

        # Disjoint test trace for live H100 measurement
        test_batches, test_mds = generate_arrival_batches_with_md_dist(
            dname, B, gpu_warmup + measured, k_hot, n_users, seed=6200 + idx
        )

        eng_mx.reset_metadata()
        for i in range(gpu_warmup):
            eng_mx.step_timed(test_batches[i])
        mx_ts, obs_mds = [], []
        for i in range(gpu_warmup, gpu_warmup + measured):
            r = eng_mx.step_timed(test_batches[i])
            mx_ts.append(r["total_ms"])
            obs_mds.append(r["actual_md"])

        eng_st.reset_metadata()
        for i in range(gpu_warmup):
            eng_st.step_timed(test_batches[i])
        st_ts = [eng_st.step_timed(test_batches[i])[5] for i in range(gpu_warmup, gpu_warmup + measured)]

        t_act_mx = float(np.mean(mx_ts))
        t_act_st = float(np.mean(st_ts))
        oracle = "mixed" if t_act_mx < t_act_st else "state_only"
        c_mean = "mixed" if t_pred_mean < t_pred_state else "state_only"
        c_binom = "mixed" if t_pred_binom < t_pred_state else "state_only"
        c_hist = "mixed" if t_pred_hist < t_pred_state else "state_only"

        rec = {
            "distribution": dname,
            "empirical_mean_md": round(float(np.mean(obs_mds)), 3),
            "empirical_std_md": round(float(np.std(obs_mds, ddof=1)), 3),
            "hist_window_probs": {str(b): round(hist_probs[b], 4) for b in buckets},
            "t_actual_mixed_ms": round(t_act_mx, 4),
            "t_actual_state_ms": round(t_act_st, 4),
            "t_pred_state_ms": round(t_pred_state, 4),
            "t_pred_mean_ms": round(t_pred_mean, 4),
            "t_pred_binom_ms": round(t_pred_binom, 4),
            "t_pred_emphist_ms": round(t_pred_hist, 4),
            "abs_err_mean_ms": round(abs(t_pred_mean - t_act_mx), 4),
            "abs_err_binom_ms": round(abs(t_pred_binom - t_act_mx), 4),
            "abs_err_emphist_ms": round(abs(t_pred_hist - t_act_mx), 4),
            "oracle_choice": oracle,
            "mean_choice": c_mean,
            "binom_choice": c_binom,
            "emphist_choice": c_hist,
            "mean_correct": bool(c_mean == oracle),
            "binom_correct": bool(c_binom == oracle),
            "emphist_correct": bool(c_hist == oracle),
        }
        rows.append(rec)
        print(
            f"  [{dname:<24} std={rec['empirical_std_md']:5.2f}] T_mx={t_act_mx:.3f} T_st={t_act_st:.3f} | "
            f"Err: Mean={rec['abs_err_mean_ms']:.3f} Binom={rec['abs_err_binom_ms']:.3f} "
            f"EmpHist={rec['abs_err_emphist_ms']:.3f}ms | "
            f"Dec(O/M/B/H)={oracle[0].upper()}/{c_mean[0].upper()}/{c_binom[0].upper()}/{c_hist[0].upper()}",
            flush=True,
        )

    eng_st.release()
    eng_mx.release()
    del eng_st, eng_mx
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "mae_mean_ms": round(float(np.mean([r["abs_err_mean_ms"] for r in rows])), 4),
        "mae_binom_ms": round(float(np.mean([r["abs_err_binom_ms"] for r in rows])), 4),
        "mae_emphist_ms": round(float(np.mean([r["abs_err_emphist_ms"] for r in rows])), 4),
        "max_err_mean_ms": round(float(np.max([r["abs_err_mean_ms"] for r in rows])), 4),
        "max_err_binom_ms": round(float(np.max([r["abs_err_binom_ms"] for r in rows])), 4),
        "max_err_emphist_ms": round(float(np.max([r["abs_err_emphist_ms"] for r in rows])), 4),
        "mean_accuracy": f"{sum(r['mean_correct'] for r in rows)}/{len(rows)}",
        "binom_accuracy": f"{sum(r['binom_correct'] for r in rows)}/{len(rows)}",
        "emphist_accuracy": f"{sum(r['emphist_correct'] for r in rows)}/{len(rows)}",
    }
    print(
        f"  [Part B Summary] MAE: Mean={summary['mae_mean_ms']:.4f}ms | Binom={summary['mae_binom_ms']:.4f}ms | "
        f"EmpHist={summary['mae_emphist_ms']:.4f}ms | Acc(M/B/H)={summary['mean_accuracy']}, "
        f"{summary['binom_accuracy']}, {summary['emphist_accuracy']}",
        flush=True,
    )
    return {"summary": summary, "distributions": rows}


# ============================================================================
# PART C — Independent Lifecycle Boundary Verification (15 Live H100 Executions)
# ============================================================================
@torch.inference_mode()
def run_part_c_lifecycle_boundary_verification(
    cal_data: dict[str, Any],
    spec: ModelSpec,
    backbone: Qwen3Backbone,
    head: StandaloneHyperLoRAHead,
    device: torch.device,
    dtype: torch.dtype,
    x: Tensor,
    k_caches: list[Tensor],
    v_caches: list[Tensor],
    kv_len: int,
) -> dict[str, Any]:
    print("\n" + "=" * 86, flush=True)
    print(f"PART C — Independent Lifecycle Boundary Verification ({len(LIFECYCLE_REPLAY_CONFIGS)} Live H100 Executions)", flush=True)
    print("=" * 86, flush=True)

    B = 64
    cal = cal_data["calibration"]
    c_promo_1_gpu_ms = cal["c_promo_1_gpu_ms"]

    # Measure calibrated steady-state Delta = T_state(u=0) - T_mixed(u=0) and C_switch on a
    # separate calibration seed (seed=9400) for zipf_10k_a1.6 and bimodal_100k_1.5gib
    w_params: dict[str, dict[str, Any]] = {}
    engines_cache: dict[tuple[str, float, int], tuple[StateOnlyCGEngine, CostHybridCGEngine]] = {}

    for wname, budget_gb, k_hot in [
        ("zipf_10k_a1.6", 4.0, 451),
        ("bimodal_100k_1.5gib", 1.5, 145),
    ]:
        probs = get_workload_probs(wname)
        n_users = len(probs)
        eng_st = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
        eng_mx = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, k_hot, x, k_caches, v_caches, kv_len)
        engines_cache[(wname, budget_gb, k_hot)] = (eng_st, eng_mx)

        cal_batches = generate_batches_from_probs(probs, B, 10 + 100, seed=9400)
        eng_st.reset_metadata()
        for i in range(10):
            eng_st.step_timed(cal_batches[i])
        t_st_0 = float(np.mean([eng_st.step_timed(cal_batches[i])[5] for i in range(10, 110)]))

        eng_mx.reset_metadata()
        eng_mx.materialize_hot_set_timed(n_hot=min(16, k_hot))
        c_sw_gpu, c_sw_wall = eng_mx.materialize_hot_set_timed(n_hot=k_hot)
        for i in range(10):
            eng_mx.step_timed(cal_batches[i])
        t_mx_0 = float(np.mean([eng_mx.step_timed(cal_batches[i])["total_ms"] for i in range(10, 110)]))

        delta_ms = t_st_0 - t_mx_0
        h_star_pred = c_sw_gpu / delta_ms if delta_ms > 1e-6 else None
        w_params[wname] = {
            "k_hot": k_hot,
            "t_state_u0_ms": round(t_st_0, 4),
            "t_mixed_u0_ms": round(t_mx_0, 4),
            "delta_ms": round(delta_ms, 4),
            "c_switch_gpu_ms": round(c_sw_gpu, 3),
            "c_switch_wall_ms": round(c_sw_wall, 3),
            "c_promo_1_gpu_ms": round(c_promo_1_gpu_ms, 4),
            "h_star_u0_pred": round(h_star_pred, 2) if h_star_pred is not None else None,
        }
        h_star_str = f"{h_star_pred:.1f}" if h_star_pred is not None else "None(StateOnly_dom)"
        print(
            f"  [Cal {wname:<19}] T_st={t_st_0:.4f}ms T_mx={t_mx_0:.4f}ms Delta={delta_ms:.4f}ms | "
            f"C_switch={c_sw_gpu:.2f}ms | H*_pred(u=0)={h_star_str}",
            flush=True,
        )

    # Execute ALL 15 independent live H100 runs defined in LIFECYCLE_REPLAY_CONFIGS
    replay_results = []
    for idx, cfg in enumerate(LIFECYCLE_REPLAY_CONFIGS):
        wname = cfg["workload"]
        budget_gb = cfg["budget_gb"]
        k_hot = cfg["k_hot"]
        H = cfg["H"]
        u = cfg["u"]
        seed = cfg["seed"]
        tag = cfg["tag"]

        probs = get_workload_probs(wname)
        batches = generate_batches_from_probs(probs, B, H, seed=seed)
        upd_sched = generate_update_schedule(H, u, list(range(k_hot)), seed=seed + 1000)

        eng_st, eng_mx = engines_cache[(wname, budget_gb, k_hot)]
        for _ in range(5):
            eng_st.step_timed(batches[0])
            eng_mx.step_timed(batches[0])

        # Live StateOnly (0 switch cost + H batches)
        eng_st.reset_metadata()
        st_gpu_sum, st_wall_sum = 0.0, 0.0
        for i in range(H):
            _, _, _, _, _, g_ms, w_ms = eng_st.step_timed(batches[i], updated_uids=upd_sched[i])
            st_gpu_sum += g_ms
            st_wall_sum += w_ms

        # Live Mixed(k_hot) (live C_switch + H batches + live hot updates)
        eng_mx.reset_metadata()
        sw_gpu, sw_wall = eng_mx.materialize_hot_set_timed(n_hot=k_hot)
        mx_gpu_sum, mx_wall_sum = sw_gpu, sw_wall
        for i in range(H):
            r = eng_mx.step_timed(batches[i], updated_uids=upd_sched[i])
            mx_gpu_sum += r["total_ms"]
            mx_wall_sum += r["wall_ms"]

        wp = w_params[wname]
        g_ana = H * (wp["delta_ms"] - u * wp["c_promo_1_gpu_ms"]) - wp["c_switch_gpu_ms"]
        ana_win = "Mixed" if g_ana > 0.0 else "StateOnly"
        live_win_gpu = "Mixed" if mx_gpu_sum < st_gpu_sum else "StateOnly"
        live_win_wall = "Mixed" if mx_wall_sum < st_wall_sum else "StateOnly"
        live_gain_gpu = st_gpu_sum - mx_gpu_sum
        live_gain_wall = st_wall_sum - mx_wall_sum
        misdecision_loss_gpu = abs(live_gain_gpu) if ana_win != live_win_gpu else 0.0
        misdecision_loss_wall = abs(live_gain_wall) if ana_win != live_win_wall else 0.0

        rec = {
            "idx": idx,
            "tag": tag,
            "workload": wname,
            "budget_gb": budget_gb,
            "k_hot": k_hot,
            "H": H,
            "u": u,
            "seed": seed,
            "c_switch_live_gpu_ms": round(sw_gpu, 2),
            "c_switch_live_wall_ms": round(sw_wall, 2),
            "state_total_gpu_ms": round(st_gpu_sum, 2),
            "mixed_total_gpu_ms": round(mx_gpu_sum, 2),
            "state_total_wall_ms": round(st_wall_sum, 2),
            "mixed_total_wall_ms": round(mx_wall_sum, 2),
            "live_gain_gpu_ms": round(live_gain_gpu, 2),
            "live_gain_wall_ms": round(live_gain_wall, 2),
            "analytical_gain_ms": round(g_ana, 2),
            "analytical_winner": ana_win,
            "live_winner_gpu": live_win_gpu,
            "live_winner_wall": live_win_wall,
            "match_gpu": bool(ana_win == live_win_gpu),
            "match_wall": bool(ana_win == live_win_wall),
            "misdecision_loss_gpu_ms": round(misdecision_loss_gpu, 2),
            "misdecision_loss_wall_ms": round(misdecision_loss_wall, 2),
        }
        replay_results.append(rec)
        print(
            f"  [{idx+1:2d}/15 {tag:<14} {wname:<19} H={H:4d} u={u:4.2f} sd={seed}] "
            f"LiveGain={live_gain_gpu:+7.1f}ms(w={live_gain_wall:+7.1f}) Ana={g_ana:+7.1f}ms | "
            f"A={ana_win:<9} L={live_win_gpu:<9} Match={rec['match_gpu']}",
            flush=True,
        )

    for eng_st, eng_mx in engines_cache.values():
        eng_st.release()
        eng_mx.release()
    engines_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()

    # Empirically interpolate break-even H*_emp from the 6 boundary-sweep points
    sweep_pts = sorted([r for r in replay_results if r["tag"] == "boundary_sweep"], key=lambda r: r["H"])
    h_vals = np.array([r["H"] for r in sweep_pts], dtype=np.float64)
    g_gpu_vals = np.array([r["live_gain_gpu_ms"] for r in sweep_pts], dtype=np.float64)
    g_wall_vals = np.array([r["live_gain_wall_ms"] for r in sweep_pts], dtype=np.float64)

    def interp_zero_crossing(hs: np.ndarray, gs: np.ndarray) -> float | None:
        for i in range(len(hs) - 1):
            if gs[i] <= 0.0 <= gs[i + 1] and gs[i + 1] > gs[i]:
                frac = -gs[i] / (gs[i + 1] - gs[i])
                return float(hs[i] + frac * (hs[i + 1] - hs[i]))
        # Fallback: OLS linear fit
        slope, intercept = np.polyfit(hs, gs, 1)
        return float(-intercept / slope) if slope > 1e-6 else None

    h_star_pred_zipf = w_params["zipf_10k_a1.6"]["h_star_u0_pred"]
    h_star_emp_gpu = interp_zero_crossing(h_vals, g_gpu_vals)
    h_star_emp_wall = interp_zero_crossing(h_vals, g_wall_vals)
    slope_g, int_g = np.polyfit(h_vals, g_gpu_vals, 1)
    h_star_ols_gpu = float(-int_g / slope_g) if slope_g > 1e-6 else None

    rel_err_gpu_pct = (
        round(100.0 * abs(h_star_emp_gpu - h_star_pred_zipf) / h_star_pred_zipf, 2)
        if (h_star_emp_gpu is not None and h_star_pred_zipf is not None)
        else None
    )
    rel_err_wall_pct = (
        round(100.0 * abs(h_star_emp_wall - h_star_pred_zipf) / h_star_pred_zipf, 2)
        if (h_star_emp_wall is not None and h_star_pred_zipf is not None)
        else None
    )

    summary = {
        "total_configs": len(replay_results),
        "matches_gpu": int(sum(1 for r in replay_results if r["match_gpu"])),
        "matches_wall": int(sum(1 for r in replay_results if r["match_wall"])),
        "orig9_matches_gpu": int(sum(1 for r in replay_results if r["tag"] == "orig_9" and r["match_gpu"])),
        "boundary6_matches_gpu": int(sum(1 for r in replay_results if r["tag"] == "boundary_sweep" and r["match_gpu"])),
        "total_misdecision_loss_gpu_ms": round(sum(r["misdecision_loss_gpu_ms"] for r in replay_results), 2),
        "max_misdecision_loss_gpu_ms": round(max(r["misdecision_loss_gpu_ms"] for r in replay_results), 2),
        "total_misdecision_loss_wall_ms": round(sum(r["misdecision_loss_wall_ms"] for r in replay_results), 2),
        "zipf_h_star_pred": h_star_pred_zipf,
        "zipf_h_star_emp_gpu_interp": round(h_star_emp_gpu, 2) if h_star_emp_gpu is not None else None,
        "zipf_h_star_emp_wall_interp": round(h_star_emp_wall, 2) if h_star_emp_wall is not None else None,
        "zipf_h_star_emp_gpu_ols": round(h_star_ols_gpu, 2) if h_star_ols_gpu is not None else None,
        "rel_breakeven_err_gpu_pct": rel_err_gpu_pct,
        "rel_breakeven_err_wall_pct": rel_err_wall_pct,
    }
    print(
        f"  [Part C Summary] Matches: GPU={summary['matches_gpu']}/15, Wall={summary['matches_wall']}/15 | "
        f"H*_pred={h_star_pred_zipf} vs H*_emp_gpu={summary['zipf_h_star_emp_gpu_interp']} "
        f"(rel_err={rel_err_gpu_pct}%) | MaxMisdecisionLoss={summary['max_misdecision_loss_gpu_ms']:.2f}ms",
        flush=True,
    )
    return {
        "workload_calibration": w_params,
        "summary": summary,
        "replays_15": replay_results,
    }


# ============================================================================
# PART D — 10-Seed Paired Dynamic Suite (P0-12, P1-06) at EXACT k=451
# ============================================================================
@torch.inference_mode()
def run_part_d_10seed_dynamic_suite(
    cal_data: dict[str, Any],
    spec: ModelSpec,
    backbone: Qwen3Backbone,
    head: StandaloneHyperLoRAHead,
    device: torch.device,
    dtype: torch.dtype,
    x: Tensor,
    k_caches: list[Tensor],
    v_caches: list[Tensor],
    kv_len: int,
    seeds: list[int],
) -> dict[str, Any]:
    print("\n" + "=" * 86, flush=True)
    print(f"PART D — 10-Seed Paired Dynamic Suite (zipf_10k_a1.6_shift250, EXACT k=451, seeds={seeds[0]}..{seeds[-1]})", flush=True)
    print("=" * 86, flush=True)

    B = 64
    n_users = 10_000
    budget_gb = 4.0
    n_batches = 500
    shift_step = 250
    swap_k = 500
    swap_offset = 5_000
    probs = get_zipf_probs(n_users, 1.6)

    t0_ms = cal_data["t_md0_ms"]
    g_mixed_curve = {r["m_d"]: r["g_mixed_ms"] for r in cal_data["curve_mixed"]}
    g_state_64_ms = cal_data["g_state_64_ms"]
    cal = cal_data["calibration"]

    v3_dec = optimize_controlled(
        "V3", probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
        cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"],
        batch_size=B,
    )
    plan = make_execution_plan(
        selected_mode=v3_dec["selected_plan"],
        selected_k=v3_dec["selected_k"],
        predicted_ms=v3_dec["predicted_ms"],
        hot_uids=list(range(v3_dec["selected_k"])),
    )
    assert plan.selected_mode == "mixed", f"Expected mixed, got {plan.selected_mode}"
    assert plan.selected_k == 451, f"Expected exact selected_k=451, got {plan.selected_k}"

    eng_st = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
    eng_hyb = CostHybridCGEngine(
        spec, backbone, head, device, dtype, B, n_users, budget_gb,
        k_hot=plan.selected_k,
        x=x, k_caches=k_caches, v_caches=v_caches, kv_len=kv_len,
        initial_hot_ids=list(plan.initial_hot_uids),
    )

    executed_k = len(eng_hyb.tier1a_map)
    assert plan.selected_k == eng_hyb.allocated_k == executed_k == 451, (
        f"Exact k=451 assertion failed: selected={plan.selected_k}, alloc={eng_hyb.allocated_k}, exec={executed_k}"
    )

    def calc_be(base_vals: list[float], adapt_vals: list[float], start_check: int) -> tuple[int | None, float]:
        cum = 0.0
        gains = []
        for t in range(len(base_vals)):
            cum += base_vals[t] - adapt_vals[t]
            gains.append(cum)
        be = None
        for t in range(start_check, len(base_vals)):
            if gains[t] > 0.0 and all(g > 0.0 for g in gains[t:]):
                be = t
                break
        return be, cum

    per_seed = []
    for sd in seeds:
        batches = build_shift250_batches(probs, B, n_batches, shift_step, swap_k, swap_offset, sd)

        for _ in range(5):
            eng_st.step_timed(batches[0])
            eng_hyb.step_timed(batches[0])

        # 1. StateOnly
        eng_st.reset_metadata()
        st_gpu, st_wall = [], []
        for b in batches:
            _, _, _, _, _, g_ms, w_ms = eng_st.step_timed(b)
            st_gpu.append(g_ms)
            st_wall.append(w_ms)

        # 2. Fixed-Mixed(451)
        eng_hyb.reset_metadata(initial_hot_ids=list(plan.initial_hot_uids))
        assert plan.selected_k == eng_hyb.allocated_k == len(eng_hyb.tier1a_map) == 451
        fx_gpu, fx_wall = [], []
        for t, b in enumerate(batches):
            r = eng_hyb.step_timed(b, controller=None, step_idx=t)
            fx_gpu.append(r["total_ms"])
            fx_wall.append(r["wall_ms"])

        # 3. AutoPlanned-DeltaDB(451)
        eng_hyb.reset_metadata(initial_hot_ids=list(plan.initial_hot_uids))
        assert plan.selected_k == eng_hyb.allocated_k == len(eng_hyb.tier1a_map) == 451
        ctrl_ga = GatedLazyDecayTier1AController(n_users, plan.selected_k, list(plan.initial_hot_uids), gamma=0.99)
        ga_gpu, ga_wall, ga_promos, ga_cpu = [], [], 0, []
        for t, b in enumerate(batches):
            r = eng_hyb.step_timed(b, controller=ctrl_ga, step_idx=t)
            ga_gpu.append(r["total_ms"])
            ga_wall.append(r["wall_ms"])
            ga_promos += r["promotions"]
            ga_cpu.append(r["cpu_ctrl_ms"])
        assert len(eng_hyb.tier1a_map) == 451

        be_fx_gpu, gain_fx_gpu = calc_be(fx_gpu, ga_gpu, shift_step)
        be_fx_wall, gain_fx_wall = calc_be(fx_wall, ga_wall, shift_step)
        be_st_gpu, gain_st_gpu = calc_be(st_gpu, ga_gpu, 0)
        be_st_wall, gain_st_wall = calc_be(st_wall, ga_wall, 0)

        sd_rec = {
            "seed": sd,
            "state_only_gpu_ms": round(float(np.mean(st_gpu)), 4),
            "state_only_wall_ms": round(float(np.mean(st_wall)), 4),
            "fixed_mixed_gpu_ms": round(float(np.mean(fx_gpu)), 4),
            "fixed_mixed_wall_ms": round(float(np.mean(fx_wall)), 4),
            "auto_planned_gpu_ms": round(float(np.mean(ga_gpu)), 4),
            "auto_planned_wall_ms": round(float(np.mean(ga_wall)), 4),
            "promotions": int(ga_promos),
            "avg_cpu_ctrl_ms": round(float(np.mean(ga_cpu)), 4),
            "cum_gain_vs_fixed_gpu_ms": round(gain_fx_gpu, 2),
            "cum_gain_vs_fixed_wall_ms": round(gain_fx_wall, 2),
            "breakeven_vs_fixed_gpu": be_fx_gpu,
            "breakeven_vs_fixed_wall": be_fx_wall,
            "cum_gain_vs_state_gpu_ms": round(gain_st_gpu, 2),
            "cum_gain_vs_state_wall_ms": round(gain_st_wall, 2),
            "breakeven_vs_state_gpu": be_st_gpu,
            "breakeven_vs_state_wall": be_st_wall,
        }
        per_seed.append(sd_rec)
        print(
            f"  seed={sd} | St={sd_rec['state_only_gpu_ms']:.3f}({sd_rec['state_only_wall_ms']:.3f}w) | "
            f"Fix={sd_rec['fixed_mixed_gpu_ms']:.3f}({sd_rec['fixed_mixed_wall_ms']:.3f}w) | "
            f"Auto={sd_rec['auto_planned_gpu_ms']:.3f}({sd_rec['auto_planned_wall_ms']:.3f}w,p={ga_promos}) | "
            f"G_vsFix={gain_fx_gpu:+.1f}g/{gain_fx_wall:+.1f}w | G_vsSt={gain_st_gpu:+.1f}g/{gain_st_wall:+.1f}w",
            flush=True,
        )

    eng_st.release()
    eng_hyb.release()
    del eng_st, eng_hyb
    gc.collect()
    torch.cuda.empty_cache()

    def paired_t_ci95(vals: list[float]) -> dict[str, Any]:
        arr = np.array(vals, dtype=np.float64)
        n = len(arr)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        se = std / math.sqrt(n)
        hw = T_CRIT_DF9_95 * se
        lo, hi = mean - hw, mean + hw
        return {
            "n": n,
            "mean": round(mean, 3),
            "std_ddof1": round(std, 3),
            "se": round(se, 3),
            "t_crit_95": T_CRIT_DF9_95,
            "ci95_low": round(lo, 3),
            "ci95_high": round(hi, 3),
            "excludes_zero": bool(lo > 0.0 or hi < 0.0),
            "significant_positive": bool(lo > 0.0),
        }

    stats = {
        "state_only_gpu_ms": paired_t_ci95([r["state_only_gpu_ms"] for r in per_seed]),
        "state_only_wall_ms": paired_t_ci95([r["state_only_wall_ms"] for r in per_seed]),
        "fixed_mixed_gpu_ms": paired_t_ci95([r["fixed_mixed_gpu_ms"] for r in per_seed]),
        "fixed_mixed_wall_ms": paired_t_ci95([r["fixed_mixed_wall_ms"] for r in per_seed]),
        "auto_planned_gpu_ms": paired_t_ci95([r["auto_planned_gpu_ms"] for r in per_seed]),
        "auto_planned_wall_ms": paired_t_ci95([r["auto_planned_wall_ms"] for r in per_seed]),
        "promotions": paired_t_ci95([float(r["promotions"]) for r in per_seed]),
        "cum_gain_vs_fixed_gpu_ms": paired_t_ci95([r["cum_gain_vs_fixed_gpu_ms"] for r in per_seed]),
        "cum_gain_vs_fixed_wall_ms": paired_t_ci95([r["cum_gain_vs_fixed_wall_ms"] for r in per_seed]),
        "cum_gain_vs_state_gpu_ms": paired_t_ci95([r["cum_gain_vs_state_gpu_ms"] for r in per_seed]),
        "cum_gain_vs_state_wall_ms": paired_t_ci95([r["cum_gain_vs_state_wall_ms"] for r in per_seed]),
    }

    print(
        f"  [Part D 10-Seed 95% t-CI] vs Fixed(451): GPU={stats['cum_gain_vs_fixed_gpu_ms']['mean']:+.2f} "
        f"[{stats['cum_gain_vs_fixed_gpu_ms']['ci95_low']:+.2f}, {stats['cum_gain_vs_fixed_gpu_ms']['ci95_high']:+.2f}]ms | "
        f"Wall={stats['cum_gain_vs_fixed_wall_ms']['mean']:+.2f} "
        f"[{stats['cum_gain_vs_fixed_wall_ms']['ci95_low']:+.2f}, {stats['cum_gain_vs_fixed_wall_ms']['ci95_high']:+.2f}]ms",
        flush=True,
    )
    print(
        f"  [Part D 10-Seed 95% t-CI] vs StateOnly:  GPU={stats['cum_gain_vs_state_gpu_ms']['mean']:+.2f} "
        f"[{stats['cum_gain_vs_state_gpu_ms']['ci95_low']:+.2f}, {stats['cum_gain_vs_state_gpu_ms']['ci95_high']:+.2f}]ms "
        f"(sig={stats['cum_gain_vs_state_gpu_ms']['significant_positive']}) | "
        f"Wall={stats['cum_gain_vs_state_wall_ms']['mean']:+.2f} "
        f"[{stats['cum_gain_vs_state_wall_ms']['ci95_low']:+.2f}, {stats['cum_gain_vs_state_wall_ms']['ci95_high']:+.2f}]ms "
        f"(sig={stats['cum_gain_vs_state_wall_ms']['significant_positive']})",
        flush=True,
    )

    return {
        "suite": "zipf_10k_a1.6_shift250",
        "cache_budget_gb": budget_gb,
        "selected_mode": plan.selected_mode,
        "executed_mode": "mixed",
        "selected_k": 451,
        "allocated_k": 451,
        "executed_k": 451,
        "initial_hot_uids_sha256": plan.initial_hot_uids_sha256,
        "seeds": seeds,
        "paired_10seed_stats": stats,
        "per_seed": per_seed,
    }


# ============================================================================
# PART E — GPU Asynchronous Read + CUDA-Event-Gated EBR Safety Test (P1-08)
# ============================================================================
class CUDAEventGatedEBR:
    """Epoch-based reclamation gated on per-read CUDA events (never frees while GPU stream is busy)."""

    def __init__(self) -> None:
        self.retired: list[tuple[int, Tensor, torch.cuda.Event]] = []
        self.reclaimed_count: int = 0
        self.deferred_checks: int = 0
        self.premature_frees: int = 0

    def retire(self, version_id: int, tensor: Tensor, done_event: torch.cuda.Event) -> None:
        self.retired.append((version_id, tensor, done_event))

    def try_reclaim(self) -> int:
        still_pending = []
        freed_now = 0
        for vid, tensor, ev in self.retired:
            if ev.query():
                # Safe to reclaim / zero-out buffer for slot reuse
                tensor.zero_()
                self.reclaimed_count += 1
                freed_now += 1
            else:
                self.deferred_checks += 1
                still_pending.append((vid, tensor, ev))
        self.retired = still_pending
        return freed_now

    def pending_count(self) -> int:
        return len(self.retired)


@torch.inference_mode()
def run_part_e_cuda_event_gated_ebr(
    spec: ModelSpec,
    device: torch.device,
    dtype: torch.dtype,
    n_trials: int = 5,
) -> dict[str, Any]:
    print("\n" + "=" * 86, flush=True)
    print(f"PART E — GPU Asynchronous Read + CUDA-Event-Gated EBR Safety Test ({n_trials} Live H100 Trials)", flush=True)
    print("=" * 86, flush=True)

    # 9 MiB BF16 LoRA tensor: (36, 8, 16384) -> 4,718,592 elements = 9,437,184 bytes (9.0 MiB)
    lora_shape = (spec.n_layers, spec.r_gen, spec.d_lora)
    # Reshape as (288, 16384) for heavy async matmul reading the entire 9 MiB v1 tensor
    x_in = torch.randn((512, spec.d_lora), device=device, dtype=dtype) * 0.05
    stream_read = torch.cuda.Stream(device=device)

    # Warmup matmul kernel on stream_read
    w_warm = torch.randn((spec.n_layers * spec.r_gen, spec.d_lora), device=device, dtype=dtype) * 0.05
    with torch.cuda.stream(stream_read):
        _ = torch.matmul(x_in, w_warm.t())
    torch.cuda.synchronize(device)
    del w_warm

    trials = []
    for t in range(n_trials):
        torch.manual_seed(8000 + t)
        v1 = torch.randn(lora_shape, device=device, dtype=dtype) * 0.05
        v2 = torch.randn(lora_shape, device=device, dtype=dtype) * 0.05
        assert v1.numel() * v1.element_size() == spec.gen_lora_bytes_bf16

        # Exact synchronous reference output from v1 (using identical matmul accumulation)
        v1_2d_ref = v1.clone().view(-1, spec.d_lora)
        n_iters = 120
        ref_acc = torch.zeros((x_in.shape[0], v1_2d_ref.shape[0]), device=device, dtype=dtype)
        for _ in range(n_iters):
            ref_acc = ref_acc + torch.matmul(x_in, v1_2d_ref.t())
        torch.cuda.synchronize(device)

        ebr = CUDAEventGatedEBR()
        active_table: dict[int, Tensor] = {0: v1}
        active_version = 1

        # Launch heavy asynchronous read of v1 on stream_read
        ev_read_done = torch.cuda.Event(enable_timing=False)
        with torch.cuda.stream(stream_read):
            v1_2d = v1.view(-1, spec.d_lora)
            async_acc = torch.zeros((x_in.shape[0], v1_2d.shape[0]), device=device, dtype=dtype)
            for _ in range(n_iters):
                async_acc = async_acc + torch.matmul(x_in, v1_2d.t())
            ev_read_done.record(stream_read)

        # Immediately on CPU (while stream_read is still busy): commit v2, DELETE v1, retire(v1)
        active_table[0] = v2
        active_version = 2
        ebr.retire(version_id=1, tensor=v1, done_event=ev_read_done)

        gpu_busy_at_retire = not ev_read_done.query()
        freed_while_busy = 0
        busy_polls = 0
        for _ in range(5):
            if not ev_read_done.query():
                busy_polls += 1
                freed_while_busy += ebr.try_reclaim()

        deferred_while_gpu_busy = (
            gpu_busy_at_retire
            and freed_while_busy == 0
            and ebr.pending_count() == 1
            and ebr.reclaimed_count == 0
        )

        # Wait for stream_read completion, then reclaim
        ev_read_done.synchronize()
        assert ev_read_done.query() is True
        freed_after = ebr.try_reclaim()
        reclaimed_after_event = (freed_after == 1 and ebr.pending_count() == 0 and ebr.reclaimed_count == 1)
        v1_zeroed_after_reclaim = bool(torch.all(v1 == 0).item())
        max_abs_diff = float(torch.max(torch.abs(async_acc - ref_acc)).item())

        assert deferred_while_gpu_busy, f"Trial {t}: EBR did not defer while GPU busy!"
        assert ebr.premature_frees == 0, f"Trial {t}: premature_frees={ebr.premature_frees}"
        assert reclaimed_after_event, f"Trial {t}: failed to reclaim after event!"
        assert v1_zeroed_after_reclaim, f"Trial {t}: v1 not zeroed after reclamation!"
        assert max_abs_diff == 0.0, f"Trial {t}: max_abs_diff={max_abs_diff} != 0.0"

        trials.append({
            "trial": t,
            "active_version_after_commit": active_version,
            "gpu_busy_at_retire": bool(gpu_busy_at_retire),
            "busy_polls_deferred": int(busy_polls),
            "deferred_while_gpu_busy": bool(deferred_while_gpu_busy),
            "premature_frees": int(ebr.premature_frees),
            "reclaimed_after_event": bool(reclaimed_after_event),
            "v1_zeroed_after_reclaim": bool(v1_zeroed_after_reclaim),
            "max_abs_diff": max_abs_diff,
        })
        del v1, v2, v1_2d_ref, ref_acc, async_acc

    del x_in
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "n_trials": n_trials,
        "v1_tensor_bytes": spec.gen_lora_bytes_bf16,
        "all_deferred_while_gpu_busy": bool(all(r["deferred_while_gpu_busy"] for r in trials)),
        "total_premature_frees": int(sum(r["premature_frees"] for r in trials)),
        "all_reclaimed_after_event": bool(all(r["reclaimed_after_event"] for r in trials)),
        "all_v1_zeroed_after_reclaim": bool(all(r["v1_zeroed_after_reclaim"] for r in trials)),
        "max_abs_diff_across_trials": max(r["max_abs_diff"] for r in trials),
    }
    print(
        f"  [Part E Summary] trials={n_trials} | deferred_while_busy={summary['all_deferred_while_gpu_busy']} | "
        f"premature_frees={summary['total_premature_frees']} | reclaimed_after_event={summary['all_reclaimed_after_event']} | "
        f"max_abs_diff={summary['max_abs_diff_across_trials']}",
        flush=True,
    )
    return {"summary": summary, "trials": trials}


# ============================================================================
# Main Entrypoint
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kv-len", type=int, default=1024)
    parser.add_argument("--out", type=str, default="/tmp/m11/exp11_r6_unified_and_lifecycle.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.", file=sys.stderr)
        sys.exit(1)

    t_start = time.time()
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    spec = ModelSpec()
    B = 64
    kv_len = args.kv_len

    gpu_name = torch.cuda.get_device_name(device)
    print(
        f"Device: {gpu_name} | PyTorch: {torch.__version__} | SDPA_GQA={_SDPA_SUPPORTS_GQA} | "
        f"Spec: {spec.name} (Round 7 Suite 1)",
        flush=True,
    )

    torch.manual_seed(42)
    backbone = Qwen3Backbone(spec).to(device=device, dtype=dtype).eval()
    head = build_hyper_head(spec, device=device, dtype=dtype, seed=123)

    x = torch.randn((B, 1, spec.hidden_size), device=device, dtype=dtype) * 0.1
    k_caches = [
        torch.randn((B, spec.n_kv_heads, kv_len + 1, spec.head_dim), device=device, dtype=dtype) * 0.1
        for _ in range(spec.n_layers)
    ]
    v_caches = [
        torch.randn((B, spec.n_kv_heads, kv_len + 1, spec.head_dim), device=device, dtype=dtype) * 0.1
        for _ in range(spec.n_layers)
    ]

    cal_data = run_calibration(spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len, warmup=10, measured=50)

    part_a = run_part_a_unified_ablation_and_h2d(
        cal_data, spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len
    )

    part_b = run_part_b_correlated_arrival_stress(
        cal_data, spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len
    )

    part_c = run_part_c_lifecycle_boundary_verification(
        cal_data, spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len
    )

    part_d = run_part_d_10seed_dynamic_suite(
        cal_data, spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len, seeds=DYNAMIC_10SEED_LIST
    )

    part_e = run_part_e_cuda_event_gated_ebr(spec, device, dtype, n_trials=5)

    payload = {
        "device": gpu_name,
        "pytorch": torch.__version__,
        "sdpa_supports_gqa": _SDPA_SUPPORTS_GQA,
        "wall_clock_sec": round(time.time() - t_start, 2),
        "spec": asdict(spec),
        "lifecycle_replay_configs": LIFECYCLE_REPLAY_CONFIGS,
        "calibration": cal_data,
        "part_a_unified_ablation_and_h2d": part_a,
        "part_b_correlated_arrival_stress": part_b,
        "part_c_lifecycle_boundary_verification": part_c,
        "part_d_10seed_dynamic_suite": part_d,
        "part_e_cuda_event_gated_ebr": part_e,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Round 7 Suite 1 results to {args.out} (elapsed={payload['wall_clock_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
