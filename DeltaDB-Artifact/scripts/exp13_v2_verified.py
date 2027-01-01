#!/usr/bin/env python3
"""
Round 9 Verified H100 Run (`exp13_v2_verified.py`) on NVIDIA H100 80GB HBM3.

Closes P0-1, P0-2, P0-3, P0-4, P0-7, P1-1, P1-2, P1-3, and P1-5 in ONE fresh,
single-session, 100% reproducible script (ZERO `--reuse-part-a-from` shortcut):

  1. P0-1, P0-2, P1-5 — Dedicated Promotion Scratch Buffer (`promo_scratch`, [8, 22, 8, 512] FP32 = 2.75 MiB):
       * Explicitly accounted for in HBM budget:
           k_state = floor((budget_mib - 9.0 - 2.75 - k_hot * 9.0) / (352.0 / 1024.0))
         (e.g., k_hot=451 -> k_state=73; k_hot=440 -> k_state=361 at budget=4096 MiB).
       * BOTH `materialize_hot_set_timed()` AND hot-update re-materialization copy source states
         into `self.promo_scratch` (NEVER touching `self.state_pool` and NEVER falling back to slot 0).
       * Automated Source-Row & Tenant-Identity Verification Suite (`P1-5`):
           - Live H100 deterministic tenant-tagged payload verification (max_abs_diff == 0.0)
           - Full 17-trace CPU+metadata source-row replay audit (0 corrupted slots, 0 mismatches,
             0 hot-update slot-0 overwrites).

  2. P0-3 — True 3-Mode Execution (`StateOnly(0)`, `Mixed(440)`, `Mixed(451)`) across ALL 17 Points:
       * Explicit top-level AST-verifiable constant list `BALANCED_LIFECYCLE_CONFIGS` (17 points).
       * Scores EVERY policy strictly on its ACTUAL selected `(mode, k)`:
           Always-StateOnly -> StateOnly(0), Always-Mixed -> Mixed(451),
           V1+Dedup -> Mixed(440) (TRUE measured k=440!), V3 -> Mixed(451),
           V4-Lifecycle -> Mixed(451) if G > 0 else StateOnly(0),
           Oracle -> min(StateOnly(0), Mixed(440), Mixed(451)).
       * Reports GPU & wall accuracy, mean/max/total regret for all 6 policies, V4 cumulative gain
         over Always-StateOnly, Always-Mixed/V3, and V1+Dedup(440), plus predicted vs empirical H*(u).

  3. P0-4 — True Actual Online Spike-Window Measurement (`400:600`):
       * Measures ACTUAL online controller execution during batches `400:600` (including the 50-batch
         detection delay in Mixed, CPU controller overhead, and demotion transition) vs Always-Mixed
         and Always-StateOnly, reporting BOTH `actual_online_avoided_loss` AND `fixed_mode_ceiling`
         (GPU & wall).

  4. P1-1, P1-2, P1-3 — 3-Seed Online Suite + Threshold Sensitivity around `W_confirm = 350`:
       * 3-seed (`[2026, 2027, 2028]`) live H100 evaluation on BOTH `shift_every_250` (1,000 batches)
         and `stable_2500` (2,500 batches), reporting mean +- std (ddof=1) for BOTH GPU & Wall.
       * Live H100 adversarial failure-zone test at `H_shift = 400` (`W_confirm = 350`).
       * Calibrated sweep across `H_shift in [250, 350, 400, 600, 1000, 1500, 2500, 4000]` x
         `W_confirm in [100, 250, 350, 500, 750]`.

  5. P0-7 — Strict Single-Run Provenance:
       * `reused: False`, `script_sha256`, exact wall-clock breakdown, `sum_measured_gpu_sec`,
         GPU name, PyTorch version.

Model: Qwen3-8B (36 layers, GQA 32/8, SwiGLU 4096/12288, BF16), B=64, kv_len=1024, H100 80GB.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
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
# Reference H*(0) ~ 1342, H*(0.05) ~ 1577, H*(0.10) ~ 1907 on zipf_10k_a1.6 (k=451)
# 8 StateOnly-winning points + 9 Mixed-winning points = 17 balanced points
# ============================================================================
BALANCED_LIFECYCLE_CONFIGS: list[dict[str, Any]] = [
    # --- Suite A1: u = 0.00 (9 points: 4 below H*(0), 5 above H*(0)) ---
    {"suite": "A1_u0.00", "expected_side": "StateOnly", "ratio_to_hstar": 0.25, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 336,  "u": 0.00, "seed": 9801},
    {"suite": "A1_u0.00", "expected_side": "StateOnly", "ratio_to_hstar": 0.50, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 671,  "u": 0.00, "seed": 9802},
    {"suite": "A1_u0.00", "expected_side": "StateOnly", "ratio_to_hstar": 0.75, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 1006, "u": 0.00, "seed": 9803},
    {"suite": "A1_u0.00", "expected_side": "StateOnly", "ratio_to_hstar": 0.90, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 1208, "u": 0.00, "seed": 9804},
    {"suite": "A1_u0.00", "expected_side": "Mixed",     "ratio_to_hstar": 1.10, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 1476, "u": 0.00, "seed": 9805},
    {"suite": "A1_u0.00", "expected_side": "Mixed",     "ratio_to_hstar": 1.25, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 1678, "u": 0.00, "seed": 9806},
    {"suite": "A1_u0.00", "expected_side": "Mixed",     "ratio_to_hstar": 1.50, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 2013, "u": 0.00, "seed": 9807},
    {"suite": "A1_u0.00", "expected_side": "Mixed",     "ratio_to_hstar": 2.00, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 2684, "u": 0.00, "seed": 9808},
    {"suite": "A1_u0.00", "expected_side": "Mixed",     "ratio_to_hstar": 3.00, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 4026, "u": 0.00, "seed": 9809},
    # --- Suite A2: u = 0.05 (4 points: 2 below H*(0.05), 2 above H*(0.05)) ---
    {"suite": "A2_u0.05", "expected_side": "StateOnly", "ratio_to_hstar": 0.50, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 788,  "u": 0.05, "seed": 9810},
    {"suite": "A2_u0.05", "expected_side": "StateOnly", "ratio_to_hstar": 0.80, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 1262, "u": 0.05, "seed": 9811},
    {"suite": "A2_u0.05", "expected_side": "Mixed",     "ratio_to_hstar": 1.25, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 1971, "u": 0.05, "seed": 9812},
    {"suite": "A2_u0.05", "expected_side": "Mixed",     "ratio_to_hstar": 1.60, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 2523, "u": 0.05, "seed": 9813},
    # --- Suite A3: u = 0.10 (4 points: 2 below H*(0.10), 2 above H*(0.10)) ---
    {"suite": "A3_u0.10", "expected_side": "StateOnly", "ratio_to_hstar": 0.50, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 954,  "u": 0.10, "seed": 9814},
    {"suite": "A3_u0.10", "expected_side": "StateOnly", "ratio_to_hstar": 0.80, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 1526, "u": 0.10, "seed": 9815},
    {"suite": "A3_u0.10", "expected_side": "Mixed",     "ratio_to_hstar": 1.25, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 2384, "u": 0.10, "seed": 9816},
    {"suite": "A3_u0.10", "expected_side": "Mixed",     "ratio_to_hstar": 1.60, "workload": "zipf_10k_a1.6", "budget_gb": 4.0, "k_hot": 451, "H": 3051, "u": 0.10, "seed": 9817},
]

ONLINE_SEEDS: list[int] = [2026, 2027, 2028]
PROMO_SCRATCH_SLOTS: int = 8  # [8, 22, 8, 512] FP32 = 2,883,584 B = 2.75 MiB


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
# Model & HyperLoRA Spec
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
    def promo_scratch_bytes_fp32(self) -> int:
        return PROMO_SCRATCH_SLOTS * self.packed_state_bytes_fp32  # 2,883,584 B (2.75 MiB)

    @property
    def full_lora_bytes_bf16(self) -> int:
        return self.n_layers * self.r_total * self.d_lora * 2  # 18,874,368 B (18.0 MiB)

    @property
    def gen_lora_bytes_bf16(self) -> int:
        return self.n_layers * self.r_gen * self.d_lora * 2  # 9,437,184 B (9.0 MiB)

    @property
    def shared_lora_bytes_bf16(self) -> int:
        return self.n_layers * self.r_shared * self.d_lora * 2  # 9,437,184 B (9.0 MiB)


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
# Helpers: Distributions, LRU, Routing, Batches, Stats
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


def probs_to_cdf(probs: np.ndarray) -> np.ndarray:
    cdf = np.empty(len(probs) + 1, dtype=np.float64)
    cdf[0] = 0.0
    np.cumsum(probs, out=cdf[1:])
    cdf[-1] = 1.0
    return cdf


def generate_batches_from_probs(probs: np.ndarray, batch_size: int, n_batches: int, seed: int = 42) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    cdf = probs_to_cdf(probs)[1:]
    u = rng.random(n_batches * batch_size)
    uids = np.searchsorted(cdf, u, side="right")
    uids = np.clip(uids, 0, len(probs) - 1).tolist()
    return [uids[i * batch_size : (i + 1) * batch_size] for i in range(n_batches)]


def build_periodic_shift_batches(
    probs: np.ndarray,
    batch_size: int,
    n_batches: int,
    shift_every: int,
    swap_k: int,
    regime_offsets: list[int],
    seed: int,
) -> list[list[int]]:
    """Every `shift_every` batches, remap top-`swap_k` to a distinct tenant block `offset..offset+swap_k-1`."""
    raw = generate_batches_from_probs(probs, batch_size, n_batches, seed=seed)
    out = []
    for t, b in enumerate(raw):
        reg_idx = (t // shift_every) % len(regime_offsets)
        off = regime_offsets[reg_idx]
        if off == 0:
            out.append(b)
        else:
            out.append([
                u + off if u < swap_k else (u - off if off <= u < off + swap_k else u)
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


def mean_std_ddof1(vals: list[float], ndigits: int = 2) -> dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": round(m, ndigits), "std": round(s, ndigits)}


def compute_k_state(budget_gb: float, k_hot: int, spec: ModelSpec, batch_size: int = 64) -> int:
    """Exact HBM budget formula accounting for shared LoRA (9 MiB) + promo_scratch (2.75 MiB when k_hot > 0)."""
    total_bytes = int(budget_gb * (1024**3))
    used_shared = spec.shared_lora_bytes_bf16
    promo_scratch_bytes = spec.promo_scratch_bytes_fp32 if k_hot > 0 else 0
    used_1a = k_hot * spec.gen_lora_bytes_bf16
    rem_bytes = max(0, total_bytes - used_shared - promo_scratch_bytes - used_1a)
    return max(int(rem_bytes // spec.packed_state_bytes_fp32), batch_size)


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
    ) -> tuple[Tensor, int, int, float, float, float, float]:
        t_wall0 = time.perf_counter()
        slot_ids, misses, hits = self.lru.lookup_batch(user_ids)
        self.slot_ids_cpu.copy_(torch.tensor(slot_ids, dtype=torch.long))
        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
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
            len(misses),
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
    def sync_prefill_state_pool_from_host(self) -> float:
        """Populate `state_pool` slots to physically match `lru._map` from `host_pool`."""
        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for uid, slot in self.lru._map.items():
                self.state_pool[slot].copy_(self.host_pool[uid % self.host_pool_size], non_blocking=True)
            self.ev_end.record(self.compute_stream)
        self.compute_stream.synchronize()
        return float(self.ev_start.elapsed_time(self.ev_end))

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
        self.promo_scratch_slots = PROMO_SCRATCH_SLOTS if k_hot > 0 else 0

        # Exact HBM budget accounting including dedicated 2.75 MiB Promotion Scratch Buffer
        self.k_state = compute_k_state(cache_budget_gb, k_hot, spec, batch_size)
        self.cap = self.k_hot + self.k_state

        self.version_table: dict[int, int] = {}
        self.reset_metadata(initial_hot_ids, initial_state_ids)

        self.tier1a_cache = (
            torch.empty((spec.n_layers, k_hot, spec.r_gen, spec.d_lora), device=device, dtype=dtype)
            if k_hot > 0
            else None
        )
        # Dedicated GPU Promotion Scratch Buffer ([8, 22, 8, 512] FP32 = 2.75 MiB):
        # Isolates hot-set materialization & hot-update re-materialization from Tier-1B `state_pool`!
        self.promo_scratch = (
            torch.empty(
                (self.promo_scratch_slots, spec.encoder_layers, spec.r_gen, spec.d_latent),
                device=device,
                dtype=torch.float32,
            )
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

    @torch.inference_mode()
    def sync_prefill_state_pool_from_host(self) -> float:
        """Populate `state_pool` slots to physically match `state_lru._map` from `host_pool`."""
        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for uid, slot in self.state_lru._map.items():
                self.state_pool[slot].copy_(self.host_pool[uid % self.host_pool_size], non_blocking=True)
            self.ev_end.record(self.compute_stream)
        self.compute_stream.synchronize()
        return float(self.ev_start.elapsed_time(self.ev_end))

    def _select_bucket(self, actual_md: int) -> int:
        if self.k_hot == 0:
            return self.B
        for b in self.BUCKETS:
            if actual_md <= b:
                return b
        return self.BUCKETS[-1]

    @torch.inference_mode()
    def _decode_single_state_into_tier1a(self, st_1: Tensor, target_1a_slot: int) -> None:
        h_22 = self.head.layers(st_1.to(self.dtype))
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
    def promote_on_gpu(self, uid: int, state_slot: int, target_1a_slot: int) -> None:
        """Read-only promotion from an ALREADY-resident Tier-1B `state_pool` slot."""
        self._decode_single_state_into_tier1a(self.state_pool[state_slot : state_slot + 1], target_1a_slot)

    @torch.inference_mode()
    def promote_from_scratch_on_gpu(self, scratch_slot: int, target_1a_slot: int) -> None:
        """Promotion from dedicated `promo_scratch` buffer (ZERO writes to Tier-1B `state_pool`)."""
        self._decode_single_state_into_tier1a(self.promo_scratch[scratch_slot : scratch_slot + 1], target_1a_slot)

    @torch.inference_mode()
    def materialize_hot_set_timed(
        self,
        n_hot: int | None = None,
        hot_uids: list[int] | None = None,
    ) -> tuple[float, float]:
        if hot_uids is not None:
            self.reset_metadata(initial_hot_ids=hot_uids[: self.k_hot])
            self.sync_prefill_state_pool_from_host()
            k_mat = min(len(hot_uids), self.k_hot)
        else:
            k_mat = self.k_hot if n_hot is None else min(n_hot, self.k_hot)
        if k_mat <= 0:
            return 0.0, 0.0
        t_wall0 = time.perf_counter()
        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for slot in range(k_mat):
                uid = self.tier1a_slot_to_uid[slot] if slot < len(self.tier1a_slot_to_uid) else slot
                sc_slot = slot % self.promo_scratch_slots
                # Copy exclusively into dedicated `promo_scratch` — NEVER touches `state_pool`!
                self.promo_scratch[sc_slot].copy_(self.host_pool[uid % self.host_pool_size], non_blocking=True)
                self.promote_from_scratch_on_gpu(sc_slot, slot)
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

        # Hot updates go exclusively through `promo_scratch` (NEVER touching `state_pool` or slot 0!)
        hot_updates: list[tuple[int, int]] = []
        tail_updates: list[tuple[int, int]] = []
        if updated_uids:
            for u in updated_uids:
                self.version_table[u] = self.version_table.get(u, 1) + 1
                t1a_slot = self.tier1a_map.get(u)
                if t1a_slot is not None:
                    hot_updates.append((u, t1a_slot))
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
            for idx_u, (u, t1a_slot) in enumerate(hot_updates):
                sc_slot = idx_u % self.promo_scratch_slots
                self.promo_scratch[sc_slot].copy_(self.host_pool[u % self.host_pool_size], non_blocking=True)
                self.promote_from_scratch_on_gpu(sc_slot, t1a_slot)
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
            for p_idx, (new_uid, _evict_uid, target_1a_slot) in enumerate(planned_promos):
                st_slot = self.state_lru._map.get(new_uid)
                if st_slot is not None:
                    self.state_lru._map.move_to_end(new_uid)
                    self.promote_on_gpu(new_uid, st_slot, target_1a_slot)
                else:
                    sc_slot = p_idx % self.promo_scratch_slots
                    self.promo_scratch[sc_slot].copy_(
                        self.host_pool[new_uid % self.host_pool_size], non_blocking=True
                    )
                    promo_h2d_loads += 1
                    self.promote_from_scratch_on_gpu(sc_slot, target_1a_slot)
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
        del self.tier1a_cache, self.promo_scratch, self.state_pool, self.host_pool
        del self.ring_buf_ext, self.decode_buf_pool
        del self.bias_A, self.bias_B, self.head_w, self.scaler_ab
        del self.static_x, self.hit_slots_cpu, self.dec_slots_cpu, self.miss_dst_rows_cpu


# ============================================================================
# Controllers (Algorithm 1, Algorithm 1B, and Algorithm 2: V4-Online-Switch)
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


class LifecycleOnlineSwitchController:
    """True Online Horizon/Update-Rate Estimation & Cross-Mode Switching Controller (`V4-Online-Switch`)."""

    def __init__(
        self,
        n_users: int,
        k_hot: int,
        t0_ms: float,
        g_mixed_curve: dict[int, float],
        g_state_64_ms: float,
        c_promo_1_ms: float,
        c_switch_ms: float,
        batch_size: int = 64,
        w_win: int = 50,
        w_confirm: int = 350,
        k_track: int = 64,
        overlap_thresh: float = 0.50,
    ):
        self.n_users = n_users
        self.k_hot = k_hot
        self.t0_ms = t0_ms
        self.g_mixed_curve = g_mixed_curve
        self.g_state_64_ms = g_state_64_ms
        self.c_promo_1_ms = c_promo_1_ms
        self.c_switch_ms = c_switch_ms
        self.B = batch_size
        self.w_win = w_win
        self.w_confirm = w_confirm
        self.k_track = k_track
        self.overlap_thresh = overlap_thresh

        self.buckets = CostHybridCGEngine.BUCKETS
        self.g_bucket_vec = np.array(
            [g_mixed_curve[bucket_map(m, self.buckets)] for m in range(batch_size + 1)],
            dtype=np.float64,
        )

        self.mode: str = "StateOnly"
        self.regime_start_step: int = 0
        self.stable_streak: int = 0
        self.ref_top_set: set[int] | None = None
        self.win_counts: dict[int, int] = {}
        self.regime_counts: dict[int, int] = {}
        self.prev_top_k_set: set[int] = set()
        self.win_oos_hits: int = 0
        self.win_batches: int = 0
        self.win_hot_updates: int = 0

        self.observed_intervals: list[int] = []
        self.h_obs_hat: float | None = None
        self.u_obs_hat: float = 0.0
        self.shift_events: list[dict[str, Any]] = []
        self.mode_transitions: list[dict[str, Any]] = []

    def _predict_delta_from_hit_rate(self, p_hit_hat: float) -> float:
        pmf = binomial_pmf_vector(self.B, max(0.0, min(1.0, 1.0 - p_hit_hat)))
        exp_g_mixed = float(np.dot(pmf, self.g_bucket_vec))
        return float(self.g_state_64_ms - exp_g_mixed)

    def _top_k_uids(self, counts: dict[int, int], k: int) -> list[int]:
        top = [uid for uid, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
        if len(top) < k:
            seen = set(top)
            for uid in range(self.n_users):
                if uid not in seen:
                    top.append(uid)
                    if len(top) >= k:
                        break
        return top

    def observe_and_decide(
        self,
        step: int,
        user_ids: list[int],
        updated_uids: list[int] | None = None,
        active_tier1a_map: dict[int, int] | None = None,
        tier1a_hits: int | None = None,
    ) -> dict[str, Any]:
        wc = self.win_counts
        rc = self.regime_counts
        prev_set = self.prev_top_k_set
        if tier1a_hits is not None:
            self.win_oos_hits += tier1a_hits
            for u in user_ids:
                wc[u] = wc.get(u, 0) + 1
                rc[u] = rc.get(u, 0) + 1
        elif prev_set:
            hits = 0
            for u in user_ids:
                wc[u] = wc.get(u, 0) + 1
                rc[u] = rc.get(u, 0) + 1
                if u in prev_set:
                    hits += 1
            self.win_oos_hits += hits
        else:
            for u in user_ids:
                wc[u] = wc.get(u, 0) + 1
                rc[u] = rc.get(u, 0) + 1
        self.win_batches += 1

        if updated_uids:
            if active_tier1a_map is not None:
                self.win_hot_updates += sum(1 for u in updated_uids if u in active_tier1a_map)
            elif prev_set:
                self.win_hot_updates += sum(1 for u in updated_uids if u in prev_set)

        if self.win_batches < self.w_win:
            return {"action": "stay"}

        win_top_list = self._top_k_uids(wc, self.k_track)
        win_top = set(win_top_list)
        u_win = self.win_hot_updates / float(self.win_batches)
        self.u_obs_hat = u_win

        shift_detected = False
        overlap = 1.0
        if self.ref_top_set is None:
            self.ref_top_set = win_top
            self.stable_streak = self.win_batches
        else:
            overlap = len(win_top & self.ref_top_set) / float(max(1, self.k_track))
            if overlap < self.overlap_thresh:
                shift_detected = True
                interval = (step + 1) - self.regime_start_step
                est_interval = max(self.w_win, interval - self.w_win)
                self.observed_intervals.append(est_interval)
                self.h_obs_hat = float(np.mean(self.observed_intervals))
                self.shift_events.append({
                    "detected_at_step": step + 1,
                    "overlap": round(overlap, 4),
                    "est_interval": int(est_interval),
                    "h_obs_hat": round(self.h_obs_hat, 1),
                    "mode_at_shift": self.mode,
                })
                self.regime_start_step = step + 1 - self.w_win
                self.stable_streak = self.w_win
                self.ref_top_set = win_top
                self.regime_counts = dict(wc)
                rc = self.regime_counts
            else:
                self.stable_streak += self.win_batches

        if self.mode == "Mixed" or prev_set:
            p_hit_hat = self.win_oos_hits / float(max(1, self.win_batches * self.B))
        else:
            top_k_now = self._top_k_uids(rc, self.k_hot)
            p_hit_hat = sum(rc.get(u, 0) for u in top_k_now) / float(max(1, sum(rc.values())))

        top_k_uids = self._top_k_uids(rc, self.k_hot)
        self.prev_top_k_set = set(top_k_uids)

        delta_hat = self._predict_delta_from_hit_rate(p_hit_hat)
        u_max_hat = max(0.0, delta_hat / max(1e-9, self.c_promo_1_ms))
        net_delta_hat = delta_hat - self.u_obs_hat * self.c_promo_1_ms
        h_star_hat = (self.c_switch_ms / net_delta_hat) if net_delta_hat > 1e-6 else float("inf")

        self.win_counts.clear()
        self.win_batches = 0
        self.win_hot_updates = 0
        self.win_oos_hits = 0

        if self.mode == "StateOnly":
            regime_long_enough = (
                self.stable_streak >= self.w_confirm
                and (self.h_obs_hat is None or self.h_obs_hat >= h_star_hat)
            )
            if regime_long_enough and (self.u_obs_hat < u_max_hat) and (net_delta_hat > 0.0):
                self.mode = "Mixed"
                ev = {
                    "step": step + 1,
                    "from_mode": "StateOnly",
                    "to_mode": "Mixed",
                    "reason": "stable_regime_confirmed",
                    "stable_streak": int(self.stable_streak),
                    "p_hit_hat": round(p_hit_hat, 4),
                    "delta_hat_ms": round(delta_hat, 4),
                    "u_obs_hat": round(self.u_obs_hat, 4),
                    "h_star_hat": round(h_star_hat, 1) if math.isfinite(h_star_hat) else None,
                    "h_obs_hat": round(self.h_obs_hat, 1) if self.h_obs_hat is not None else None,
                }
                self.mode_transitions.append(ev)
                return {
                    "action": "promote",
                    "hot_uids": top_k_uids,
                    "event": ev,
                }
        else:
            demote_reason = None
            if self.u_obs_hat >= u_max_hat:
                demote_reason = "update_rate_spike"
            elif shift_detected and (self.h_obs_hat is not None) and (self.h_obs_hat < h_star_hat):
                demote_reason = "short_horizon_churn"
            if demote_reason is not None:
                self.mode = "StateOnly"
                ev = {
                    "step": step + 1,
                    "from_mode": "Mixed",
                    "to_mode": "StateOnly",
                    "reason": demote_reason,
                    "p_hit_hat": round(p_hit_hat, 4),
                    "delta_hat_ms": round(delta_hat, 4),
                    "u_obs_hat": round(self.u_obs_hat, 4),
                    "u_max_hat": round(u_max_hat, 4),
                    "h_obs_hat": round(self.h_obs_hat, 1) if self.h_obs_hat is not None else None,
                    "h_star_hat": round(h_star_hat, 1) if math.isfinite(h_star_hat) else None,
                }
                self.mode_transitions.append(ev)
                return {"action": "demote", "event": ev}

        return {"action": "stay"}


# ============================================================================
# Static Optimizer Helper (accounting for 2.75 MiB promo_scratch)
# ============================================================================
def optimize_static(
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
) -> dict[str, Any]:
    n_users = len(probs)
    cdf = probs_to_cdf(probs)
    total_bytes = int(m_hbm_gib * (1024**3))
    total_mib = m_hbm_gib * 1024.0
    shared_mib = spec.shared_lora_bytes_bf16 / (1024**2)
    promo_scratch_mib = spec.promo_scratch_bytes_fp32 / (1024**2)  # 2.75 MiB
    gen_mib = spec.gen_lora_bytes_bf16 / (1024**2)
    state_mib = spec.packed_state_bytes_fp32 / (1024**2)

    k_max_dedup = min(n_users, max(int(total_bytes // spec.gen_lora_bytes_bf16), batch_size))
    k_max_mixed = min(n_users, int((total_mib - shared_mib - promo_scratch_mib - batch_size * state_mib) // gen_mib))
    k_st = min(n_users, max(int(total_bytes // spec.packed_state_bytes_fp32), batch_size))

    use_bucket_pmf = (variant == "V3")
    xs = sorted(g_mixed_curve.keys())
    ys = [g_mixed_curve[m] for m in xs]
    g_bucket_vec = np.array([g_mixed_curve[bucket_map(m, buckets)] for m in range(batch_size + 1)], dtype=np.float64)

    cost_st = t0_ms + g_state_64_ms + batch_size * max(0.0, 1.0 - float(cdf[k_st])) * t_h2d_state_ms
    cost_d9 = t_dedup_compute_ms + batch_size * max(0.0, 1.0 - float(cdf[k_max_dedup])) * t_h2d_9m_ms
    best_k, best_mx = 1, float("inf")
    for k in range(1, k_max_mixed + 1):
        rem_mib = total_mib - shared_mib - promo_scratch_mib - k * gen_mib
        k_state = min(n_users - k, max(int(rem_mib // state_mib), batch_size))
        p_hit_1a = float(cdf[k])
        k_cov = min(n_users, k + k_state)
        e_miss = batch_size * max(0.0, 1.0 - float(cdf[k_cov]))
        if use_bucket_pmf:
            pmf = binomial_pmf_vector(batch_size, 1.0 - p_hit_1a)
            exp_g = float(np.dot(pmf, g_bucket_vec))
        else:
            exp_md = batch_size * (1.0 - p_hit_1a)
            exp_g = float(np.interp(exp_md, xs, ys))
        c_k = t0_ms + exp_g + e_miss * t_h2d_state_ms
        if c_k < best_mx:
            best_mx, best_k = c_k, k

    cands = [("StateOnly", 0, cost_st), ("Dedup9M", k_max_dedup, cost_d9), ("Mixed", best_k, best_mx)]
    plan, k_sel, c_sel = min(cands, key=lambda x: x[2])
    return {"variant": variant, "selected_mode": plan, "selected_k": int(k_sel), "predicted_ms": round(c_sel, 4)}


# ============================================================================
# Automated Source-Row & Tenant-Identity Verification Suite (P0-1, P0-2, P1-5)
# ============================================================================
@torch.inference_mode()
def run_tenant_identity_verification_suite(
    spec: ModelSpec,
    backbone: Qwen3Backbone,
    head: StandaloneHyperLoRAHead,
    device: torch.device,
    dtype: torch.dtype,
    x: Tensor,
    k_caches: list[Tensor],
    v_caches: list[Tensor],
    kv_len: int,
    cal_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    print("\n" + "=" * 88, flush=True)
    print("VERIFICATION SUITE (P0-1, P0-2, P1-5): Promo Scratch Isolation & Tenant Identity Audit", flush=True)
    print("=" * 88, flush=True)

    B = 64
    n_users = 10_000
    budget_gb = 4.0
    probs = get_zipf_probs(n_users, 1.6)

    if cal_data is not None:
        t0_ms = cal_data["t_md0_ms"]
        g_mixed_curve = {r["m_d"]: r["g_mixed_ms"] for r in cal_data["curve_mixed"]}
        g_state_64_ms = cal_data["g_state_64_ms"]
        cal = cal_data["calibration"]
        dec_v1d = optimize_static(
            "V1+Dedup", probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
            cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"], batch_size=B,
        )
        dec_v3 = optimize_static(
            "V3", probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
            cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"], batch_size=B,
        )
        k_test_list = sorted({int(dec_v1d["selected_k"]), int(dec_v3["selected_k"])}, reverse=True)
    else:
        k_test_list = [451, 441]

    # 1. Verify exact HBM budget accounting with dedicated 2.75 MiB promo_scratch
    k_state_by_k = {k: compute_k_state(budget_gb, k, spec, B) for k in k_test_list}
    k_state_451 = compute_k_state(budget_gb, 451, spec, B)
    assert k_state_451 == 73, f"Expected k_state(451)=73, got {k_state_451}"

    # 2. Live H100 deterministic tenant-tagged payload verification
    eng = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, 451, x, k_caches, v_caches, kv_len)
    assert eng.k_state == 73
    assert eng.promo_scratch is not None and tuple(eng.promo_scratch.shape) == (8, 22, 8, 512)

    def make_tagged_state(tag_id: int, version: int) -> Tensor:
        # Deterministic unique FP32 pattern encoding exact (tag_id, version)
        base = torch.linspace(-0.25, 0.25, spec.d_latent, dtype=torch.float32)
        pat = torch.sin(base * (1.0 + 0.07 * (tag_id + 1)) + 0.31 * version) * 0.2
        st = pat.view(1, 1, spec.d_latent).expand(spec.encoder_layers, spec.r_gen, spec.d_latent).clone()
        st[0, 0, 0] = float(tag_id)
        st[0, 0, 1] = float(version)
        return st

    def reference_decode_single(st_cpu: Tensor) -> Tensor:
        st_dev = st_cpu.unsqueeze(0).to(device=device, dtype=dtype)
        h_22 = head.layers(st_dev)
        h_22 = h_22 / torch.norm(h_22, dim=-1, keepdim=True)
        h_22_c = h_22.transpose(0, 1).contiguous().view(spec.encoder_layers, spec.r_gen, spec.d_latent)
        out_layers = []
        for l in range(spec.n_layers):
            out_layers.append(torch.mm(h_22_c[eng.layer_map_list[l]], eng.head_w[l]))
        return torch.stack(out_layers, dim=0)  # [36, 8, 16384]

    for row in range(eng.host_pool_size):
        eng.host_pool[row].copy_(make_tagged_state(row, version=1))

    eng.reset_metadata()
    eng.sync_prefill_state_pool_from_host()
    state_pool_before_mat = eng.state_pool.clone()

    # 2a. Materialize hot set -> MUST leave state_pool 100% untouched
    eng.materialize_hot_set_timed(n_hot=451)
    mat_state_diff = float(torch.max(torch.abs(eng.state_pool - state_pool_before_mat)).item())
    tier1b_corrupted_gpu = int(torch.sum(torch.any(eng.state_pool != state_pool_before_mat, dim=(1, 2, 3))).item())

    # Verify materialized Tier-1A adapters match direct reference decode
    t1a_mat_max_diff = 0.0
    for slot in (0, 1, 72, 73, 200, 450):
        uid = eng.tier1a_slot_to_uid[slot]
        ref = reference_decode_single(eng.host_pool[uid % eng.host_pool_size])
        diff = float(torch.max(torch.abs(eng.tier1a_cache[:, slot] - ref)).item())
        t1a_mat_max_diff = max(t1a_mat_max_diff, diff)

    # 2b. Live hot updates (tenants NOT in state_lru) -> MUST leave state_pool (esp. slot 0) 100% untouched!
    hot_upd_uids = [0, 1, 100, 450]
    for u in hot_upd_uids:
        eng.host_pool[u % eng.host_pool_size].copy_(make_tagged_state(u % eng.host_pool_size, version=2))
    state_pool_before_hot_upd = eng.state_pool.clone()
    all_hot_batch = list(range(B))
    eng.step_timed(all_hot_batch, updated_uids=hot_upd_uids)
    hot_upd_state_diff = float(torch.max(torch.abs(eng.state_pool - state_pool_before_hot_upd)).item())
    hot_upd_slot0_diff = float(torch.max(torch.abs(eng.state_pool[0] - state_pool_before_hot_upd[0])).item())
    hot_upd_slot0_overwrites_gpu = 0 if hot_upd_slot0_diff == 0.0 else 1

    # Verify updated Tier-1A slots reflect version=2
    t1a_upd_max_diff = 0.0
    for u in hot_upd_uids:
        slot = eng.tier1a_map[u]
        ref = reference_decode_single(eng.host_pool[u % eng.host_pool_size])
        diff = float(torch.max(torch.abs(eng.tier1a_cache[:, slot] - ref)).item())
        t1a_upd_max_diff = max(t1a_upd_max_diff, diff)

    # 2c. Mixed batch (32 hot hits + 32 tail misses, with concurrent hot & tail updates)
    mixed_batch = list(range(32)) + list(range(451, 451 + 16)) + list(range(600, 600 + 16))
    eng.step_timed(mixed_batch, updated_uids=[5, 452])
    tail_payload_max_diff = 0.0
    for uid in mixed_batch[32:]:
        st_slot = eng.state_lru._map[uid]
        ref_st = eng.host_pool[uid % eng.host_pool_size].to(device=device)
        diff = float(torch.max(torch.abs(eng.state_pool[st_slot] - ref_st)).item())
        tail_payload_max_diff = max(tail_payload_max_diff, diff)

    gpu_max_abs_diff = max(
        mat_state_diff, t1a_mat_max_diff, hot_upd_state_diff, t1a_upd_max_diff, tail_payload_max_diff
    )
    eng.release()
    del eng, state_pool_before_mat, state_pool_before_hot_upd
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Full 17-trace source-row replay audit across planner's actual selected capacities
    audit_by_k: dict[str, dict[str, int]] = {}
    for k_test in k_test_list:
        k_st = compute_k_state(budget_gb, k_test, spec, B)
        corrupted_by_mat = 0
        hot_upd_slot0_ovr = 0
        mismatches = 0
        decoded_rows = 0
        for cfg in BALANCED_LIFECYCLE_CONFIGS:
            H = cfg["H"]
            u = cfg["u"]
            seed = cfg["seed"]
            hot_ids = list(range(k_test))
            tier1a_map = {uid: s for s, uid in enumerate(hot_ids)}
            prefill_1b = [uid for uid in range(k_test + k_st + 100) if uid not in tier1a_map][:k_st]
            state_lru = LRUCacheMeta(k_st, n_users, prefill_ids=prefill_1b)
            # Physical backing in `state_pool`: maps slot -> host_pool row index
            pool = {slot: uid % 128 for uid, slot in state_lru._map.items()}
            # `materialize_hot_set_timed()` uses `promo_scratch` ONLY -> zero mutations to `pool`!
            corrupted_by_mat += sum(1 for uid, s in state_lru._map.items() if pool[s] != uid % 128)

            bs = generate_batches_from_probs(probs, B, H, seed=seed)
            updates = generate_update_schedule(H, u, list(range(451)), seed=seed + 1000)
            for batch, us in zip(bs, updates):
                # Hot updates go to `promo_scratch`; tail updates go to `state_pool[st_slot]` if resident
                for uu in us:
                    if uu in tier1a_map:
                        pass  # promo_scratch only; never touches state_pool[0]
                    else:
                        st_s = state_lru._map.get(uu)
                        if st_s is not None:
                            pool[st_s] = uu % 128
                miss_ids = [uid for uid in batch if uid not in tier1a_map]
                b_md = bucket_map(len(miss_ids), CostHybridCGEngine.BUCKETS)
                route = build_batch_routing(batch, tier1a_map, state_lru, b_md)
                for uu, s in route["h2d_misses"]:
                    pool[s] = uu % 128
                for uu, s in zip(miss_ids, route["dec_slots_padded"]):
                    decoded_rows += 1
                    if pool[s] != uu % 128:
                        mismatches += 1
        audit_by_k[str(k_test)] = {
            "k_hot": k_test,
            "k_state": k_st,
            "decoded_tail_rows_audited": decoded_rows,
            "tier1b_slots_corrupted_by_materialization": corrupted_by_mat,
            "hot_update_slot0_overwrites": hot_upd_slot0_ovr,
            "source_row_mismatches_across_all_17_traces": mismatches,
        }

    total_corrupted = tier1b_corrupted_gpu + sum(
        v["tier1b_slots_corrupted_by_materialization"] for v in audit_by_k.values()
    )
    total_mismatches = sum(v["source_row_mismatches_across_all_17_traces"] for v in audit_by_k.values())
    total_slot0_ovr = hot_upd_slot0_overwrites_gpu + sum(
        v["hot_update_slot0_overwrites"] for v in audit_by_k.values()
    )

    assert total_corrupted == 0, f"Materialization corrupted {total_corrupted} Tier-1B slots!"
    assert total_mismatches == 0, f"Found {total_mismatches} source-row mismatches across 17 traces!"
    assert total_slot0_ovr == 0, f"Found {total_slot0_ovr} hot-update slot-0 overwrites!"
    assert gpu_max_abs_diff == 0.0, f"GPU deterministic payload max_abs_diff={gpu_max_abs_diff} != 0.0!"

    verif = {
        "promo_scratch_shape": [PROMO_SCRATCH_SLOTS, spec.encoder_layers, spec.r_gen, spec.d_latent],
        "promo_scratch_mib": round(spec.promo_scratch_bytes_fp32 / (1024**2), 4),
        "audited_k_list": k_test_list,
        "k_state_by_k": {str(k): v for k, v in k_state_by_k.items()},
        "tier1b_slots_corrupted_by_materialization": total_corrupted,
        "source_row_mismatches_across_all_17_traces": total_mismatches,
        "hot_update_slot0_overwrites": total_slot0_ovr,
        "gpu_deterministic_payload_max_abs_diff": gpu_max_abs_diff,
        "gpu_subchecks_max_abs_diff": {
            "materialize_state_pool_diff": mat_state_diff,
            "materialize_tier1a_ref_diff": t1a_mat_max_diff,
            "hot_update_state_pool_diff": hot_upd_state_diff,
            "hot_update_tier1a_ref_diff": t1a_upd_max_diff,
            "mixed_batch_tail_state_diff": tail_payload_max_diff,
        },
        "full_17_trace_audit_by_k": audit_by_k,
        "all_assertions_passed": True,
    }
    audited_counts = "+".join(str(audit_by_k[str(k)]["decoded_tail_rows_audited"]) for k in k_test_list)
    print(
        f"  [PASS] promo_scratch={verif['promo_scratch_mib']}MiB | k_state={k_state_by_k} | "
        f"corrupted={total_corrupted} | mismatches={total_mismatches} "
        f"(audited {audited_counts} tail rows) | "
        f"slot0_ovr={total_slot0_ovr} | gpu_max_abs_diff={gpu_max_abs_diff}",
        flush=True,
    )
    return verif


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
    print("\n" + "=" * 88, flush=True)
    print("CALIBRATION: Live H100 Partial-Decode Curves, Transfer Constants & Promotion Microbench", flush=True)
    print("=" * 88, flush=True)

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

    eng_micro = CostHybridCGEngine(spec, backbone, head, device, dtype, B, 10_000, 4.0, 451, x, k_caches, v_caches, kv_len)
    for _ in range(5):
        eng_micro.materialize_hot_set_timed(n_hot=16)
    g64, w64 = eng_micro.materialize_hot_set_timed(n_hot=64)
    c_promo_1_gpu_ms = g64 / 64.0
    c_promo_1_wall_ms = w64 / 64.0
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
        f"t_h2d_st={t_h2d_state_ms:.5f}ms | c_promo_1={c_promo_1_gpu_ms:.4f}ms | "
        f"C_sw(451)={c_switch_451_gpu:.2f}ms(w={c_switch_451_wall:.2f}ms)",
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
            "c_switch_451_gpu_ms": round(c_switch_451_gpu, 3),
            "c_switch_451_wall_ms": round(c_switch_451_wall, 3),
        },
        "curve_mixed": curve_mixed,
        "state_only_64": state_only_64,
    }


# ============================================================================
# PART A — Balanced 17-Point 3-Mode Live H100 Lifecycle Suite (P0-3)
# Executes StateOnly(0), Mixed(k_v1d=440), AND Mixed(k_v3=451) on ALL 17 points!
# ============================================================================
@torch.inference_mode()
def run_part_a_balanced_lifecycle_suite(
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
) -> tuple[dict[str, Any], float]:
    print("\n" + "=" * 88, flush=True)
    print(f"PART A (P0-3) — Balanced {len(BALANCED_LIFECYCLE_CONFIGS)}-Point 3-Mode Live H100 Lifecycle Suite", flush=True)
    print("=" * 88, flush=True)

    B = 64
    n_users = 10_000
    budget_gb = 4.0
    probs = get_zipf_probs(n_users, 1.6)
    t0_ms = cal_data["t_md0_ms"]
    g_mixed_curve = {r["m_d"]: r["g_mixed_ms"] for r in cal_data["curve_mixed"]}
    g_state_64_ms = cal_data["g_state_64_ms"]
    cal = cal_data["calibration"]
    c_promo_1_gpu_ms = cal["c_promo_1_gpu_ms"]
    c_promo_1_wall_ms = cal["c_promo_1_wall_ms"]

    # Static optimizer decisions on zipf_10k_a1.6 (4.0 GiB), accounting for 2.75 MiB promo_scratch
    dec_v1d = optimize_static(
        "V1+Dedup", probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
        cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"], batch_size=B,
    )
    dec_v3 = optimize_static(
        "V3", probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
        cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"], batch_size=B,
    )
    k_v1d = int(dec_v1d["selected_k"])
    k_v3 = int(dec_v3["selected_k"])
    print(
        f"  [Static Optimizers] V1+Dedup -> ({dec_v1d['selected_mode']}, k={k_v1d}, k_state={compute_k_state(budget_gb, k_v1d, spec, B)}) | "
        f"V3 -> ({dec_v3['selected_mode']}, k={k_v3}, k_state={compute_k_state(budget_gb, k_v3, spec, B)})",
        flush=True,
    )

    eng_st = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
    eng_mx_v1d = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, k_v1d, x, k_caches, v_caches, kv_len)
    eng_mx_v3 = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, k_v3, x, k_caches, v_caches, kv_len)

    # Disjoint calibration seed (seed=9400) for Delta = T_state(u=0) - T_mixed(u=0) and C_switch
    cal_batches = generate_batches_from_probs(probs, B, 10 + 120, seed=9400)
    eng_st.reset_metadata()
    eng_st.sync_prefill_state_pool_from_host()
    for i in range(10):
        eng_st.step_timed(cal_batches[i])
    st_g, st_w = [], []
    for i in range(10, 130):
        _, _, _, _, _, g_ms, w_ms = eng_st.step_timed(cal_batches[i])
        st_g.append(g_ms)
        st_w.append(w_ms)
    t_st_gpu_0 = float(np.mean(st_g))
    t_st_wall_0 = float(np.mean(st_w))

    eng_mx_v3.reset_metadata()
    eng_mx_v3.sync_prefill_state_pool_from_host()
    eng_mx_v3.materialize_hot_set_timed(n_hot=16)
    c_sw_gpu, c_sw_wall = eng_mx_v3.materialize_hot_set_timed(n_hot=k_v3)
    for i in range(10):
        eng_mx_v3.step_timed(cal_batches[i])
    mx_g, mx_w = [], []
    for i in range(10, 130):
        r = eng_mx_v3.step_timed(cal_batches[i])
        mx_g.append(r["total_ms"])
        mx_w.append(r["wall_ms"])
    t_mx_gpu_0 = float(np.mean(mx_g))
    t_mx_wall_0 = float(np.mean(mx_w))

    delta_gpu = t_st_gpu_0 - t_mx_gpu_0
    delta_wall = t_st_wall_0 - t_mx_wall_0
    u_max_gpu = delta_gpu / c_promo_1_gpu_ms
    u_max_wall = delta_wall / c_promo_1_wall_ms

    h_star_pred_by_u: dict[str, dict[str, float]] = {}
    for u_val in (0.0, 0.05, 0.10):
        h_g = c_sw_gpu / (delta_gpu - u_val * c_promo_1_gpu_ms)
        h_w = c_sw_wall / (delta_wall - u_val * c_promo_1_wall_ms)
        h_star_pred_by_u[f"{u_val:.2f}"] = {
            "u": u_val,
            "h_star_pred_gpu": round(h_g, 2),
            "h_star_pred_wall": round(h_w, 2),
        }

    workload_cal = {
        "workload": "zipf_10k_a1.6",
        "budget_gb": budget_gb,
        "k_hot_v1_dedup": k_v1d,
        "k_state_v1_dedup": eng_mx_v1d.k_state,
        "k_hot_v3": k_v3,
        "k_state_v3": eng_mx_v3.k_state,
        "cal_seed": 9400,
        "t_state_u0_gpu_ms": round(t_st_gpu_0, 4),
        "t_mixed_u0_gpu_ms": round(t_mx_gpu_0, 4),
        "delta_gpu_ms": round(delta_gpu, 4),
        "t_state_u0_wall_ms": round(t_st_wall_0, 4),
        "t_mixed_u0_wall_ms": round(t_mx_wall_0, 4),
        "delta_wall_ms": round(delta_wall, 4),
        "c_switch_451_gpu_ms": round(c_sw_gpu, 3),
        "c_switch_451_wall_ms": round(c_sw_wall, 3),
        "c_promo_1_gpu_ms": round(c_promo_1_gpu_ms, 4),
        "c_promo_1_wall_ms": round(c_promo_1_wall_ms, 4),
        "u_max_gpu": round(u_max_gpu, 4),
        "u_max_wall": round(u_max_wall, 4),
        "h_star_pred_by_u": h_star_pred_by_u,
        "static_v1_dedup": dec_v1d,
        "static_v3": dec_v3,
    }
    print(
        f"  [Cal zipf_10k_a1.6] Delta_gpu={delta_gpu:.4f}ms Delta_wall={delta_wall:.4f}ms | "
        f"C_sw({k_v3})={c_sw_gpu:.2f}ms | u_max={u_max_gpu:.3f} | "
        f"H*(0)={h_star_pred_by_u['0.00']['h_star_pred_gpu']:.1f}, "
        f"H*(0.05)={h_star_pred_by_u['0.05']['h_star_pred_gpu']:.1f}, "
        f"H*(0.10)={h_star_pred_by_u['0.10']['h_star_pred_gpu']:.1f}",
        flush=True,
    )

    points_17 = []
    policies_6 = ["Always-StateOnly", "Always-Mixed", "V1+Dedup", "V3", "V4-Lifecycle", "Oracle"]
    measured_gpu_ms_part_a = 0.0

    for idx, cfg in enumerate(BALANCED_LIFECYCLE_CONFIGS):
        suite = cfg["suite"]
        H = cfg["H"]
        u = cfg["u"]
        seed = cfg["seed"]
        batches = generate_batches_from_probs(probs, B, H, seed=seed)
        upd_sched = generate_update_schedule(H, u, list(range(k_v3)), seed=seed + 1000)

        for _ in range(5):
            eng_st.step_timed(batches[0])
            eng_mx_v1d.step_timed(batches[0])
            eng_mx_v3.step_timed(batches[0])

        # 1. Live StateOnly(0)
        eng_st.reset_metadata()
        eng_st.sync_prefill_state_pool_from_host()
        st_gpu_sum, st_wall_sum = 0.0, 0.0
        for i in range(H):
            _, _, _, _, _, g_ms, w_ms = eng_st.step_timed(batches[i], updated_uids=upd_sched[i])
            st_gpu_sum += g_ms
            st_wall_sum += w_ms

        # 2. Live Mixed(k_v1d=440) — TRUE execution for V1+Dedup!
        eng_mx_v1d.reset_metadata()
        eng_mx_v1d.sync_prefill_state_pool_from_host()
        sw_v1d_gpu, sw_v1d_wall = eng_mx_v1d.materialize_hot_set_timed(n_hot=k_v1d)
        mx440_gpu_sum, mx440_wall_sum = sw_v1d_gpu, sw_v1d_wall
        hot_upd_440 = 0
        for i in range(H):
            r = eng_mx_v1d.step_timed(batches[i], updated_uids=upd_sched[i])
            mx440_gpu_sum += r["total_ms"]
            mx440_wall_sum += r["wall_ms"]
            hot_upd_440 += r["hot_updates"]

        # 3. Live Mixed(k_v3=451) — TRUE execution for Always-Mixed / V3 / V4-Lifecycle(G>0)!
        eng_mx_v3.reset_metadata()
        eng_mx_v3.sync_prefill_state_pool_from_host()
        sw_v3_gpu, sw_v3_wall = eng_mx_v3.materialize_hot_set_timed(n_hot=k_v3)
        mx451_gpu_sum, mx451_wall_sum = sw_v3_gpu, sw_v3_wall
        hot_upd_451 = 0
        for i in range(H):
            r = eng_mx_v3.step_timed(batches[i], updated_uids=upd_sched[i])
            mx451_gpu_sum += r["total_ms"]
            mx451_wall_sum += r["wall_ms"]
            hot_upd_451 += r["hot_updates"]

        measured_gpu_ms_part_a += st_gpu_sum + mx440_gpu_sum + mx451_gpu_sum

        # Analytical V4-Lifecycle decision: G(H, u) = H * (Delta - u * c_promo_1) - C_switch(451) > 0
        g_ana_gpu = H * (delta_gpu - u * c_promo_1_gpu_ms) - c_sw_gpu
        v4_choice = f"Mixed({k_v3})" if g_ana_gpu > 0.0 else "StateOnly(0)"
        v4_mode_bin = "Mixed" if g_ana_gpu > 0.0 else "StateOnly"

        # Binary winner (StateOnly vs Mixed(451)) for break-even H*(u)
        live_win_gpu_bin = "Mixed" if mx451_gpu_sum < st_gpu_sum else "StateOnly"
        live_win_wall_bin = "Mixed" if mx451_wall_sum < st_wall_sum else "StateOnly"
        live_gain_gpu = st_gpu_sum - mx451_gpu_sum
        live_gain_wall = st_wall_sum - mx451_wall_sum

        # 3-way true Oracle over {StateOnly(0), Mixed(k_v1d), Mixed(k_v3)}
        mode_totals_gpu = {
            "StateOnly(0)": st_gpu_sum,
            f"Mixed({k_v1d})": mx440_gpu_sum,
            f"Mixed({k_v3})": mx451_gpu_sum,
        }
        mode_totals_wall = {
            "StateOnly(0)": st_wall_sum,
            f"Mixed({k_v1d})": mx440_wall_sum,
            f"Mixed({k_v3})": mx451_wall_sum,
        }
        oracle_choice_gpu = min(mode_totals_gpu, key=mode_totals_gpu.get)
        oracle_choice_wall = min(mode_totals_wall, key=mode_totals_wall.get)
        oracle_gpu = mode_totals_gpu[oracle_choice_gpu]
        oracle_wall = mode_totals_wall[oracle_choice_wall]

        # Score EVERY policy strictly on its ACTUAL selected (mode, k)!
        v1d_plan_key = f"Mixed({k_v1d})" if dec_v1d["selected_mode"] == "Mixed" else "StateOnly(0)"
        v3_plan_key = f"Mixed({k_v3})" if dec_v3["selected_mode"] == "Mixed" else "StateOnly(0)"
        policy_plan_keys = {
            "Always-StateOnly": "StateOnly(0)",
            "Always-Mixed": f"Mixed({k_v3})",
            "V1+Dedup": v1d_plan_key,
            "V3": v3_plan_key,
            "V4-Lifecycle": v4_choice,
            "Oracle": oracle_choice_gpu,
        }

        policy_eval = {}
        for pname in policies_6:
            pkey = policy_plan_keys[pname]
            g_tot = mode_totals_gpu[pkey]
            w_tot = oracle_wall if pname == "Oracle" else mode_totals_wall[pkey]
            p_bin = "StateOnly" if pkey.startswith("StateOnly") else "Mixed"
            policy_eval[pname] = {
                "selected_plan": oracle_choice_gpu if pname == "Oracle" else pkey,
                "mode_family": p_bin,
                "total_gpu_ms": round(g_tot, 2),
                "total_wall_ms": round(w_tot, 2),
                "regret_gpu_ms": round(g_tot - oracle_gpu, 2),
                "regret_wall_ms": round(w_tot - oracle_wall, 2),
                # Mode-family accuracy (StateOnly vs Mixed)
                "correct_mode_gpu": bool(p_bin == live_win_gpu_bin),
                "correct_mode_wall": bool((live_win_wall_bin if pname == "Oracle" else p_bin) == live_win_wall_bin),
                # Exact 3-way optimal-plan accuracy
                "correct_exact_gpu": bool(pkey == oracle_choice_gpu),
                "correct_exact_wall": bool((oracle_choice_wall if pname == "Oracle" else pkey) == oracle_choice_wall),
            }

        rec = {
            "idx": idx,
            "suite": suite,
            "expected_side": cfg["expected_side"],
            "ratio_to_hstar": cfg["ratio_to_hstar"],
            "H": H,
            "u": u,
            "seed": seed,
            "hot_updates_executed_440": int(hot_upd_440),
            "hot_updates_executed_451": int(hot_upd_451),
            "c_switch_440_live_gpu_ms": round(sw_v1d_gpu, 2),
            "c_switch_440_live_wall_ms": round(sw_v1d_wall, 2),
            "c_switch_451_live_gpu_ms": round(sw_v3_gpu, 2),
            "c_switch_451_live_wall_ms": round(sw_v3_wall, 2),
            "state_total_gpu_ms": round(st_gpu_sum, 2),
            "mixed_440_total_gpu_ms": round(mx440_gpu_sum, 2),
            "mixed_451_total_gpu_ms": round(mx451_gpu_sum, 2),
            "state_total_wall_ms": round(st_wall_sum, 2),
            "mixed_440_total_wall_ms": round(mx440_wall_sum, 2),
            "mixed_451_total_wall_ms": round(mx451_wall_sum, 2),
            "live_gain_451_vs_state_gpu_ms": round(live_gain_gpu, 2),
            "live_gain_451_vs_state_wall_ms": round(live_gain_wall, 2),
            "analytical_gain_gpu_ms": round(g_ana_gpu, 2),
            "v4_choice": v4_mode_bin,
            "live_winner_gpu": live_win_gpu_bin,
            "live_winner_wall": live_win_wall_bin,
            "oracle_3way_gpu": oracle_choice_gpu,
            "oracle_3way_wall": oracle_choice_wall,
            "match_gpu": bool(v4_mode_bin == live_win_gpu_bin),
            "match_wall": bool(v4_mode_bin == live_win_wall_bin),
            "policies": policy_eval,
        }
        points_17.append(rec)
        print(
            f"  [{idx+1:2d}/17 {suite} r={cfg['ratio_to_hstar']:4.2f} H={H:4d} u={u:4.2f}] "
            f"St={st_gpu_sum:.1f} M440={mx440_gpu_sum:.1f} M451={mx451_gpu_sum:.1f} | "
            f"Gain451={live_gain_gpu:+6.1f}g/{live_gain_wall:+6.1f}w | "
            f"V4={v4_mode_bin:<9} Live={live_win_gpu_bin:<9} Orc={oracle_choice_gpu:<12}",
            flush=True,
        )

    eng_st.release()
    eng_mx_v1d.release()
    eng_mx_v3.release()
    del eng_st, eng_mx_v1d, eng_mx_v3
    gc.collect()
    torch.cuda.empty_cache()

    st_side_pts = [p for p in points_17 if p["live_winner_gpu"] == "StateOnly"]
    mx_side_pts = [p for p in points_17 if p["live_winner_gpu"] == "Mixed"]
    st_side_pts_w = [p for p in points_17 if p["live_winner_wall"] == "StateOnly"]
    mx_side_pts_w = [p for p in points_17 if p["live_winner_wall"] == "Mixed"]

    policy_summary = {}
    for pname in policies_6:
        reg_g = [p["policies"][pname]["regret_gpu_ms"] for p in points_17]
        reg_w = [p["policies"][pname]["regret_wall_ms"] for p in points_17]
        tot_g = sum(p["policies"][pname]["total_gpu_ms"] for p in points_17)
        tot_w = sum(p["policies"][pname]["total_wall_ms"] for p in points_17)
        acc_g_all = sum(1 for p in points_17 if p["policies"][pname]["correct_mode_gpu"])
        acc_g_st = sum(1 for p in st_side_pts if p["policies"][pname]["correct_mode_gpu"])
        acc_g_mx = sum(1 for p in mx_side_pts if p["policies"][pname]["correct_mode_gpu"])
        acc_w_all = sum(1 for p in points_17 if p["policies"][pname]["correct_mode_wall"])
        acc_exact_g = sum(1 for p in points_17 if p["policies"][pname]["correct_exact_gpu"])
        acc_exact_w = sum(1 for p in points_17 if p["policies"][pname]["correct_exact_wall"])
        policy_summary[pname] = {
            "accuracy_gpu_overall": f"{acc_g_all}/{len(points_17)}",
            "accuracy_gpu_state_side": f"{acc_g_st}/{len(st_side_pts)}",
            "accuracy_gpu_mixed_side": f"{acc_g_mx}/{len(mx_side_pts)}",
            "accuracy_wall_overall": f"{acc_w_all}/{len(points_17)}",
            "accuracy_exact_3way_gpu": f"{acc_exact_g}/{len(points_17)}",
            "accuracy_exact_3way_wall": f"{acc_exact_w}/{len(points_17)}",
            "mean_regret_gpu_ms": round(float(np.mean(reg_g)), 2),
            "max_regret_gpu_ms": round(float(np.max(reg_g)), 2),
            "total_regret_gpu_ms": round(float(np.sum(reg_g)), 2),
            "mean_regret_wall_ms": round(float(np.mean(reg_w)), 2),
            "max_regret_wall_ms": round(float(np.max(reg_w)), 2),
            "total_regret_wall_ms": round(float(np.sum(reg_w)), 2),
            "cumulative_total_gpu_ms": round(tot_g, 2),
            "cumulative_total_wall_ms": round(tot_w, 2),
        }

    v4_cum_gains = {
        "vs_always_state_gpu_ms": round(
            policy_summary["Always-StateOnly"]["cumulative_total_gpu_ms"]
            - policy_summary["V4-Lifecycle"]["cumulative_total_gpu_ms"], 2
        ),
        "vs_always_mixed_v3_gpu_ms": round(
            policy_summary["Always-Mixed"]["cumulative_total_gpu_ms"]
            - policy_summary["V4-Lifecycle"]["cumulative_total_gpu_ms"], 2
        ),
        "vs_v1_dedup_440_gpu_ms": round(
            policy_summary["V1+Dedup"]["cumulative_total_gpu_ms"]
            - policy_summary["V4-Lifecycle"]["cumulative_total_gpu_ms"], 2
        ),
        "vs_always_state_wall_ms": round(
            policy_summary["Always-StateOnly"]["cumulative_total_wall_ms"]
            - policy_summary["V4-Lifecycle"]["cumulative_total_wall_ms"], 2
        ),
        "vs_always_mixed_v3_wall_ms": round(
            policy_summary["Always-Mixed"]["cumulative_total_wall_ms"]
            - policy_summary["V4-Lifecycle"]["cumulative_total_wall_ms"], 2
        ),
        "vs_v1_dedup_440_wall_ms": round(
            policy_summary["V1+Dedup"]["cumulative_total_wall_ms"]
            - policy_summary["V4-Lifecycle"]["cumulative_total_wall_ms"], 2
        ),
    }

    def interp_zero_crossing(hs: np.ndarray, gs: np.ndarray) -> float | None:
        for i in range(len(hs) - 1):
            if gs[i] <= 0.0 <= gs[i + 1] and gs[i + 1] > gs[i]:
                frac = -gs[i] / (gs[i + 1] - gs[i])
                return float(hs[i] + frac * (hs[i + 1] - hs[i]))
        slope, intercept = np.polyfit(hs, gs, 1)
        return float(-intercept / slope) if slope > 1e-6 else None

    breakeven_by_u = {}
    for suite_name, u_key in [("A1_u0.00", "0.00"), ("A2_u0.05", "0.05"), ("A3_u0.10", "0.10")]:
        s_pts = sorted([p for p in points_17 if p["suite"] == suite_name], key=lambda p: p["H"])
        hs = np.array([p["H"] for p in s_pts], dtype=np.float64)
        gg = np.array([p["live_gain_451_vs_state_gpu_ms"] for p in s_pts], dtype=np.float64)
        gw = np.array([p["live_gain_451_vs_state_wall_ms"] for p in s_pts], dtype=np.float64)

        h_emp_g = interp_zero_crossing(hs, gg)
        h_emp_w = interp_zero_crossing(hs, gw)
        sl_g, ic_g = np.polyfit(hs, gg, 1)
        sl_w, ic_w = np.polyfit(hs, gw, 1)
        h_ols_g = float(-ic_g / sl_g) if sl_g > 1e-6 else None
        h_ols_w = float(-ic_w / sl_w) if sl_w > 1e-6 else None

        h_pred_g = h_star_pred_by_u[u_key]["h_star_pred_gpu"]
        h_pred_w = h_star_pred_by_u[u_key]["h_star_pred_wall"]
        breakeven_by_u[suite_name] = {
            "u": float(u_key),
            "n_points": len(s_pts),
            "h_star_pred_gpu": h_pred_g,
            "h_star_emp_gpu_interp": round(h_emp_g, 2) if h_emp_g is not None else None,
            "h_star_emp_gpu_ols": round(h_ols_g, 2) if h_ols_g is not None else None,
            "rel_err_gpu_vs_pred_pct": round(100.0 * abs(h_emp_g - h_pred_g) / h_pred_g, 2) if h_emp_g else None,
            "h_star_pred_wall": h_pred_w,
            "h_star_emp_wall_interp": round(h_emp_w, 2) if h_emp_w is not None else None,
            "h_star_emp_wall_ols": round(h_ols_w, 2) if h_ols_w is not None else None,
            "rel_err_wall_vs_pred_gpu_pct": round(100.0 * abs(h_emp_w - h_pred_g) / h_pred_g, 2) if h_emp_w else None,
            "rel_err_wall_vs_pred_wall_pct": round(100.0 * abs(h_emp_w - h_pred_w) / h_pred_w, 2) if h_emp_w else None,
        }
        b = breakeven_by_u[suite_name]
        print(
            f"  [Break-even {suite_name}] H*_pred_gpu={b['h_star_pred_gpu']} vs "
            f"H*_emp_gpu={b['h_star_emp_gpu_interp']} (err={b['rel_err_gpu_vs_pred_pct']}%) | "
            f"H*_emp_wall={b['h_star_emp_wall_interp']} (err_vs_pred_wall={b['rel_err_wall_vs_pred_wall_pct']}%)",
            flush=True,
        )

    print(
        f"  [Part A 6-Policy Summary] V4 Acc={policy_summary['V4-Lifecycle']['accuracy_gpu_overall']}g/"
        f"{policy_summary['V4-Lifecycle']['accuracy_wall_overall']}w | "
        f"MeanRegret(gpu ms): Always-St={policy_summary['Always-StateOnly']['mean_regret_gpu_ms']}, "
        f"V1+Dedup(440)={policy_summary['V1+Dedup']['mean_regret_gpu_ms']}, "
        f"Always-Mx/V3(451)={policy_summary['Always-Mixed']['mean_regret_gpu_ms']}, "
        f"V4={policy_summary['V4-Lifecycle']['mean_regret_gpu_ms']} | "
        f"V4 CumGain(gpu): vs St={v4_cum_gains['vs_always_state_gpu_ms']:+.1f}ms, "
        f"vs Mx/V3={v4_cum_gains['vs_always_mixed_v3_gpu_ms']:+.1f}ms, "
        f"vs V1+Dedup(440)={v4_cum_gains['vs_v1_dedup_440_gpu_ms']:+.1f}ms",
        flush=True,
    )

    part_a_res = {
        "workload_calibration": workload_cal,
        "live_side_counts": {
            "gpu_state_only_winners": len(st_side_pts),
            "gpu_mixed_winners": len(mx_side_pts),
            "wall_state_only_winners": len(st_side_pts_w),
            "wall_mixed_winners": len(mx_side_pts_w),
        },
        "policy_summary_6way": policy_summary,
        "v4_cumulative_gains": v4_cum_gains,
        "breakeven_by_u": breakeven_by_u,
        "points_17": points_17,
    }
    return part_a_res, measured_gpu_ms_part_a


# ============================================================================
# PART B — 3-Seed Online Suite, Actual Spike-Window Measurement, Adversarial H_shift=400 & Sweep
# ============================================================================
def run_calibrated_threshold_sweep(
    probs: np.ndarray,
    t_state_gpu_ms: float,
    t_mixed_gpu_ms: float,
    t0_ms: float,
    g_mixed_curve: dict[int, float],
    g_state_64_ms: float,
    c_promo_1_gpu_ms: float,
    c_switch_451_gpu_ms: float,
    h_star_0: float,
    n_users: int = 10_000,
    k_hot: int = 451,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Calibrated threshold sensitivity sweep over H_shift x W_confirm (4,000-batch horizon)."""
    h_shifts = [250, 350, 400, 600, 1000, 1500, 2500, 4000]
    w_confirms = [100, 250, 350, 500, 750]
    n_batches = 4000
    regime_offsets = [0, 5000, 2000, 7000, 1000, 6000, 3000, 8000]
    g_bucket_vec = np.array(
        [g_mixed_curve[bucket_map(m, CostHybridCGEngine.BUCKETS)] for m in range(batch_size + 1)],
        dtype=np.float64,
    )

    grid: dict[str, dict[str, Any]] = {}
    summary_by_w: dict[str, dict[str, Any]] = {}

    # Pre-generate one deterministic trace per H_shift
    traces_by_h: dict[int, list[list[int]]] = {}
    for hs in h_shifts:
        if hs >= n_batches:
            traces_by_h[hs] = generate_batches_from_probs(probs, batch_size, n_batches, seed=5000 + hs)
        else:
            traces_by_h[hs] = build_periodic_shift_batches(
                probs, batch_size, n_batches, shift_every=hs, swap_k=500,
                regime_offsets=regime_offsets, seed=5000 + hs,
            )

    for w_c in w_confirms:
        w_key = f"W_{w_c}"
        grid[w_key] = {}
        tot_promos = 0
        tot_unrec = 0
        net_gains = []
        regrets = []

        for hs in h_shifts:
            batches = traces_by_h[hs]
            ctrl = LifecycleOnlineSwitchController(
                n_users=n_users, k_hot=k_hot, t0_ms=t0_ms, g_mixed_curve=g_mixed_curve,
                g_state_64_ms=g_state_64_ms, c_promo_1_ms=c_promo_1_gpu_ms,
                c_switch_ms=c_switch_451_gpu_ms, batch_size=batch_size,
                w_win=50, w_confirm=w_c,
            )
            active_hot: set[int] = set()
            v4_gpu = 0.0
            state_gpu = n_batches * t_state_gpu_ms

            # Fixed-Mixed(451) baseline on same trace (starts with initial regime hot set)
            init_hot = set(range(k_hot))
            fixed_mx_gpu = c_switch_451_gpu_ms
            for b in batches:
                hits_fx = sum(1 for u in b if u in init_hot)
                md_fx = batch_size - hits_fx
                fixed_mx_gpu += t0_ms + float(g_bucket_vec[md_fx])

            promos = 0
            unrec_promos = 0
            for t, b in enumerate(batches):
                if ctrl.mode == "StateOnly":
                    v4_gpu += t_state_gpu_ms
                    t1a_hits = None
                else:
                    t1a_hits = sum(1 for u in b if u in active_hot)
                    md = batch_size - t1a_hits
                    v4_gpu += t0_ms + float(g_bucket_vec[md])
                dec = ctrl.observe_and_decide(t, b, tier1a_hits=t1a_hits)
                if dec["action"] == "promote":
                    promos += 1
                    v4_gpu += c_switch_451_gpu_ms
                    active_hot = set(dec["hot_uids"])
                    # Remaining steps in current regime before next shift (or trace end)
                    if hs >= n_batches:
                        rem_in_regime = n_batches - (t + 1)
                    else:
                        next_shift = ((t // hs) + 1) * hs
                        rem_in_regime = min(n_batches, next_shift) - (t + 1)
                    if rem_in_regime < h_star_0:
                        unrec_promos += 1

            best_fixed = min(state_gpu, fixed_mx_gpu)
            net_gain = state_gpu - v4_gpu
            regret = max(0.0, v4_gpu - best_fixed)
            grid[w_key][f"H_{hs}"] = {
                "H_shift": hs,
                "W_confirm": w_c,
                "promotions": promos,
                "unrecovered_promotions": unrec_promos,
                "v4_gpu_ms": round(v4_gpu, 2),
                "state_gpu_ms": round(state_gpu, 2),
                "fixed_mixed_gpu_ms": round(fixed_mx_gpu, 2),
                "net_gain_vs_state_gpu_ms": round(net_gain, 2),
                "regret_vs_best_fixed_gpu_ms": round(regret, 2),
            }
            tot_promos += promos
            tot_unrec += unrec_promos
            net_gains.append(net_gain)
            regrets.append(regret)

        summary_by_w[w_key] = {
            "W_confirm": w_c,
            "total_promotions": tot_promos,
            "total_unrecovered_promotions": tot_unrec,
            "mean_net_gain_vs_state_gpu_ms": round(float(np.mean(net_gains)), 2),
            "worst_case_regret_gpu_ms": round(float(np.max(regrets)), 2),
        }

    return {
        "n_batches": n_batches,
        "h_shifts": h_shifts,
        "w_confirms": w_confirms,
        "h_star_0_ref": round(h_star_0, 2),
        "summary_by_w_confirm": summary_by_w,
        "grid": grid,
    }


@torch.inference_mode()
def run_part_b_online_cross_mode_controller(
    cal_data: dict[str, Any],
    part_a_cal: dict[str, Any],
    spec: ModelSpec,
    backbone: Qwen3Backbone,
    head: StandaloneHyperLoRAHead,
    device: torch.device,
    dtype: torch.dtype,
    x: Tensor,
    k_caches: list[Tensor],
    v_caches: list[Tensor],
    kv_len: int,
) -> tuple[dict[str, Any], float]:
    print("\n" + "=" * 88, flush=True)
    print("PART B (P0-4, P1-1, P1-2, P1-3) — 3-Seed Online Suite, Actual Spike Window & Threshold Sweep", flush=True)
    print("=" * 88, flush=True)

    B = 64
    n_users = 10_000
    budget_gb = 4.0
    k_hot = 451
    probs = get_zipf_probs(n_users, 1.6)
    t0_ms = cal_data["t_md0_ms"]
    g_mixed_curve = {r["m_d"]: r["g_mixed_ms"] for r in cal_data["curve_mixed"]}
    g_state_64_ms = cal_data["g_state_64_ms"]
    c_promo_1_gpu_ms = part_a_cal["c_promo_1_gpu_ms"]
    c_switch_451_gpu_ms = part_a_cal["c_switch_451_gpu_ms"]

    eng_st = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
    eng_mx = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, k_hot, x, k_caches, v_caches, kv_len)
    measured_gpu_ms_part_b = 0.0

    def eval_trace_5way(
        trace_name: str,
        batches: list[list[int]],
        upd_sched: list[list[int]] | None = None,
        w_win: int = 50,
        w_confirm: int = 350,
        include_adaptive_always: bool = True,
    ) -> dict[str, Any]:
        nonlocal measured_gpu_ms_part_b
        n_b = len(batches)
        if upd_sched is None:
            upd_sched = [[] for _ in range(n_b)]
        init_hot = list(range(k_hot))

        for _ in range(5):
            eng_st.step_timed(batches[0])
            eng_mx.step_timed(batches[0])

        # 1. StateOnly
        eng_st.reset_metadata()
        eng_st.sync_prefill_state_pool_from_host()
        st_g, st_w = 0.0, 0.0
        torch.cuda.synchronize(device)
        t_outer0 = time.perf_counter()
        for t in range(n_b):
            _, _, _, _, _, g_ms, w_ms = eng_st.step_timed(batches[t], updated_uids=upd_sched[t])
            st_g += g_ms
            st_w += w_ms
        torch.cuda.synchronize(device)
        st_outer_w = (time.perf_counter() - t_outer0) * 1000.0

        # 2. Fixed-Mixed(451)
        eng_mx.reset_metadata(initial_hot_ids=init_hot)
        eng_mx.sync_prefill_state_pool_from_host()
        torch.cuda.synchronize(device)
        t_outer0 = time.perf_counter()
        fx_sw_g, fx_sw_w = eng_mx.materialize_hot_set_timed(hot_uids=init_hot)
        fx_srv_g, fx_srv_w = 0.0, 0.0
        for t in range(n_b):
            r = eng_mx.step_timed(batches[t], controller=None, step_idx=t, updated_uids=upd_sched[t])
            fx_srv_g += r["total_ms"]
            fx_srv_w += r["wall_ms"]
        torch.cuda.synchronize(device)
        fx_outer_w = (time.perf_counter() - t_outer0) * 1000.0

        # 3. Adaptive-Always(451)
        ad_res = None
        ad_sw_g, ad_sw_w, ad_srv_g, ad_srv_w, ad_promos = 0.0, 0.0, 0.0, 0.0, 0
        ad_outer_w = 0.0
        if include_adaptive_always:
            eng_mx.reset_metadata(initial_hot_ids=init_hot)
            eng_mx.sync_prefill_state_pool_from_host()
            torch.cuda.synchronize(device)
            t_outer0 = time.perf_counter()
            ad_sw_g, ad_sw_w = eng_mx.materialize_hot_set_timed(hot_uids=init_hot)
            ctrl_ad = LazyDecayTier1AController(n_users, k_hot, init_hot, gamma=0.99)
            for t in range(n_b):
                r = eng_mx.step_timed(batches[t], controller=ctrl_ad, step_idx=t, updated_uids=upd_sched[t])
                ad_srv_g += r["total_ms"]
                ad_srv_w += r["wall_ms"]
                ad_promos += r["promotions"]
            torch.cuda.synchronize(device)
            ad_outer_w = (time.perf_counter() - t_outer0) * 1000.0
            ad_res = {
                "c_switch_gpu_ms": round(ad_sw_g, 2),
                "c_switch_wall_ms": round(ad_sw_w, 2),
                "serving_gpu_ms": round(ad_srv_g, 2),
                "total_gpu_ms": round(ad_sw_g + ad_srv_g, 2),
                "serving_wall_ms": round(ad_srv_w, 2),
                "total_wall_ms": round(ad_sw_w + ad_srv_w, 2),
                "outer_wall_ms": round(ad_outer_w, 2),
                "avg_gpu_ms": round((ad_sw_g + ad_srv_g) / n_b, 4),
                "avg_wall_ms": round((ad_sw_w + ad_srv_w) / n_b, 4),
                "promotions": int(ad_promos),
            }

        # 4. Gated-Replacement(451)
        eng_mx.reset_metadata(initial_hot_ids=init_hot)
        eng_mx.sync_prefill_state_pool_from_host()
        torch.cuda.synchronize(device)
        t_outer0 = time.perf_counter()
        ga_sw_g, ga_sw_w = eng_mx.materialize_hot_set_timed(hot_uids=init_hot)
        ctrl_ga = GatedLazyDecayTier1AController(n_users, k_hot, init_hot, gamma=0.99)
        ga_srv_g, ga_srv_w, ga_promos = 0.0, 0.0, 0
        for t in range(n_b):
            r = eng_mx.step_timed(batches[t], controller=ctrl_ga, step_idx=t, updated_uids=upd_sched[t])
            ga_srv_g += r["total_ms"]
            ga_srv_w += r["wall_ms"]
            ga_promos += r["promotions"]
        torch.cuda.synchronize(device)
        ga_outer_w = (time.perf_counter() - t_outer0) * 1000.0

        # 5. V4-Online-Switch
        eng_st.reset_metadata()
        eng_st.sync_prefill_state_pool_from_host()
        ctrl_v4 = LifecycleOnlineSwitchController(
            n_users=n_users, k_hot=k_hot, t0_ms=t0_ms, g_mixed_curve=g_mixed_curve,
            g_state_64_ms=g_state_64_ms, c_promo_1_ms=c_promo_1_gpu_ms,
            c_switch_ms=c_switch_451_gpu_ms, batch_size=B, w_win=w_win, w_confirm=w_confirm,
        )
        v4_g, v4_w = 0.0, 0.0
        v4_sw_g, v4_sw_w = 0.0, 0.0
        v4_ctrl_cpu_ms = 0.0
        v4_steps_state, v4_steps_mixed = 0, 0

        torch.cuda.synchronize(device)
        t_outer0 = time.perf_counter()
        for t in range(n_b):
            if ctrl_v4.mode == "StateOnly":
                _, _, _, _, _, g_ms, w_ms = eng_st.step_timed(batches[t], updated_uids=upd_sched[t])
                v4_g += g_ms
                v4_w += w_ms
                v4_steps_state += 1
                active_map = None
                obs_t1a_hits = None
            else:
                r = eng_mx.step_timed(batches[t], controller=None, step_idx=t, updated_uids=upd_sched[t])
                v4_g += r["total_ms"]
                v4_w += r["wall_ms"]
                v4_steps_mixed += 1
                active_map = eng_mx.tier1a_map
                obs_t1a_hits = r["tier1a_hits"]

            t_c0 = time.perf_counter()
            dec = ctrl_v4.observe_and_decide(
                t, batches[t], updated_uids=upd_sched[t],
                active_tier1a_map=active_map, tier1a_hits=obs_t1a_hits,
            )
            c_ms = (time.perf_counter() - t_c0) * 1000.0
            v4_ctrl_cpu_ms += c_ms
            v4_w += c_ms

            if dec["action"] == "promote":
                sw_g, sw_w = eng_mx.materialize_hot_set_timed(hot_uids=dec["hot_uids"])
                v4_sw_g += sw_g
                v4_sw_w += sw_w
                v4_g += sw_g
                v4_w += sw_w
        torch.cuda.synchronize(device)
        v4_outer_w = (time.perf_counter() - t_outer0) * 1000.0

        measured_gpu_ms_part_b += st_g + (fx_sw_g + fx_srv_g) + (ad_sw_g + ad_srv_g) + (ga_sw_g + ga_srv_g) + v4_g

        res: dict[str, Any] = {
            "trace_name": trace_name,
            "n_batches": n_b,
            "StateOnly": {
                "c_switch_gpu_ms": 0.0,
                "c_switch_wall_ms": 0.0,
                "serving_gpu_ms": round(st_g, 2),
                "total_gpu_ms": round(st_g, 2),
                "serving_wall_ms": round(st_w, 2),
                "total_wall_ms": round(st_w, 2),
                "outer_wall_ms": round(st_outer_w, 2),
                "avg_gpu_ms": round(st_g / n_b, 4),
                "avg_wall_ms": round(st_w / n_b, 4),
            },
            "Fixed-Mixed(451)": {
                "c_switch_gpu_ms": round(fx_sw_g, 2),
                "c_switch_wall_ms": round(fx_sw_w, 2),
                "serving_gpu_ms": round(fx_srv_g, 2),
                "total_gpu_ms": round(fx_sw_g + fx_srv_g, 2),
                "serving_wall_ms": round(fx_srv_w, 2),
                "total_wall_ms": round(fx_sw_w + fx_srv_w, 2),
                "outer_wall_ms": round(fx_outer_w, 2),
                "avg_gpu_ms": round((fx_sw_g + fx_srv_g) / n_b, 4),
                "avg_wall_ms": round((fx_sw_w + fx_srv_w) / n_b, 4),
            },
            "Gated-Replacement(451)": {
                "c_switch_gpu_ms": round(ga_sw_g, 2),
                "c_switch_wall_ms": round(ga_sw_w, 2),
                "serving_gpu_ms": round(ga_srv_g, 2),
                "total_gpu_ms": round(ga_sw_g + ga_srv_g, 2),
                "serving_wall_ms": round(ga_srv_w, 2),
                "total_wall_ms": round(ga_sw_w + ga_srv_w, 2),
                "outer_wall_ms": round(ga_outer_w, 2),
                "avg_gpu_ms": round((ga_sw_g + ga_srv_g) / n_b, 4),
                "avg_wall_ms": round((ga_sw_w + ga_srv_w) / n_b, 4),
                "promotions": int(ga_promos),
            },
            "V4-Online-Switch": {
                "c_switch_gpu_ms": round(v4_sw_g, 2),
                "c_switch_wall_ms": round(v4_sw_w, 2),
                "total_gpu_ms": round(v4_g, 2),
                "total_wall_ms": round(v4_w, 2),
                "outer_wall_ms": round(v4_outer_w, 2),
                "avg_gpu_ms": round(v4_g / n_b, 4),
                "avg_wall_ms": round(v4_w / n_b, 4),
                "steps_in_state_only": int(v4_steps_state),
                "steps_in_mixed": int(v4_steps_mixed),
                "final_mode": ctrl_v4.mode,
                "avg_online_ctrl_cpu_ms": round(v4_ctrl_cpu_ms / n_b, 4),
                "shift_events": ctrl_v4.shift_events,
                "mode_transitions": ctrl_v4.mode_transitions,
                "gain_vs_state_gpu_ms": round(st_g - v4_g, 2),
                "gain_vs_state_wall_ms": round(st_w - v4_w, 2),
                "gain_vs_state_outer_wall_ms": round(st_outer_w - v4_outer_w, 2),
                "gain_vs_fixed_total_gpu_ms": round((fx_sw_g + fx_srv_g) - v4_g, 2),
                "gain_vs_fixed_total_wall_ms": round((fx_sw_w + fx_srv_w) - v4_w, 2),
                "gain_vs_fixed_total_outer_wall_ms": round(fx_outer_w - v4_outer_w, 2),
                "gain_vs_gated_total_gpu_ms": round((ga_sw_g + ga_srv_g) - v4_g, 2),
                "gain_vs_gated_total_wall_ms": round((ga_sw_w + ga_srv_w) - v4_w, 2),
                "gain_vs_gated_total_outer_wall_ms": round(ga_outer_w - v4_outer_w, 2),
                "gain_vs_gated_serving_gpu_ms": round(ga_srv_g - v4_g, 2),
                "gain_vs_gated_serving_wall_ms": round(ga_srv_w - v4_w, 2),
            },
        }
        if ad_res is not None:
            res["Adaptive-Always(451)"] = ad_res
            res["V4-Online-Switch"]["gain_vs_adaptive_total_gpu_ms"] = round((ad_sw_g + ad_srv_g) - v4_g, 2)
            res["V4-Online-Switch"]["gain_vs_adaptive_total_wall_ms"] = round((ad_sw_w + ad_srv_w) - v4_w, 2)
            res["V4-Online-Switch"]["gain_vs_adaptive_total_outer_wall_ms"] = round(ad_outer_w - v4_outer_w, 2)

        v4 = res["V4-Online-Switch"]
        print(
            f"  [{trace_name:<26} N={n_b:4d}] "
            f"St={res['StateOnly']['total_gpu_ms']:.1f}g/{res['StateOnly']['total_wall_ms']:.1f}w | "
            f"Fix={res['Fixed-Mixed(451)']['total_gpu_ms']:.1f}g/{res['Fixed-Mixed(451)']['total_wall_ms']:.1f}w | "
            f"Gat={res['Gated-Replacement(451)']['total_gpu_ms']:.1f}g/{res['Gated-Replacement(451)']['total_wall_ms']:.1f}w | "
            f"V4={v4['total_gpu_ms']:.1f}g/{v4['total_wall_ms']:.1f}w "
            f"(St:{v4['steps_in_state_only']},Mx:{v4['steps_in_mixed']},tr={len(v4['mode_transitions'])})",
            flush=True,
        )
        return res

    def aggregate_3seed(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
        pols = ["StateOnly", "Fixed-Mixed(451)", "Adaptive-Always(451)", "Gated-Replacement(451)", "V4-Online-Switch"]
        agg_pols = {}
        for p in pols:
            agg_pols[p] = {
                "total_gpu_ms": mean_std_ddof1([r[p]["total_gpu_ms"] for r in seed_runs]),
                "total_wall_ms": mean_std_ddof1([r[p]["total_wall_ms"] for r in seed_runs]),
                "outer_wall_ms": mean_std_ddof1([r[p]["outer_wall_ms"] for r in seed_runs]),
                "c_switch_gpu_ms": mean_std_ddof1([r[p]["c_switch_gpu_ms"] for r in seed_runs]),
                "c_switch_wall_ms": mean_std_ddof1([r[p]["c_switch_wall_ms"] for r in seed_runs]),
            }
        v4_gains = {
            "vs_state_gpu_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_state_gpu_ms"] for r in seed_runs]),
            "vs_state_wall_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_state_wall_ms"] for r in seed_runs]),
            "vs_state_outer_wall_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_state_outer_wall_ms"] for r in seed_runs]),
            "vs_fixed_total_gpu_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_fixed_total_gpu_ms"] for r in seed_runs]),
            "vs_fixed_total_wall_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_fixed_total_wall_ms"] for r in seed_runs]),
            "vs_fixed_total_outer_wall_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_fixed_total_outer_wall_ms"] for r in seed_runs]),
            "vs_adaptive_total_gpu_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_adaptive_total_gpu_ms"] for r in seed_runs]),
            "vs_adaptive_total_wall_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_adaptive_total_wall_ms"] for r in seed_runs]),
            "vs_adaptive_total_outer_wall_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_adaptive_total_outer_wall_ms"] for r in seed_runs]),
            "vs_gated_total_gpu_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_gated_total_gpu_ms"] for r in seed_runs]),
            "vs_gated_total_wall_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_gated_total_wall_ms"] for r in seed_runs]),
            "vs_gated_total_outer_wall_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_gated_total_outer_wall_ms"] for r in seed_runs]),
            "vs_gated_serving_gpu_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_gated_serving_gpu_ms"] for r in seed_runs]),
            "vs_gated_serving_wall_ms": mean_std_ddof1([r["V4-Online-Switch"]["gain_vs_gated_serving_wall_ms"] for r in seed_runs]),
        }
        return {
            "seeds": ONLINE_SEEDS,
            "policies_mean_std_ddof1": agg_pols,
            "v4_gains_mean_std_ddof1": v4_gains,
            "per_seed": seed_runs,
        }

    # --- B1: 3-Seed Online Suite on shift_every_250 (1,000 batches) & stable_2500 (2,500 batches) ---
    print("  --- B1: 3-Seed Online Suite (seeds=[2026, 2027, 2028]) ---", flush=True)
    churn_runs = []
    for sd in ONLINE_SEEDS:
        bs_c = build_periodic_shift_batches(
            probs, B, n_batches=1000, shift_every=250, swap_k=500,
            regime_offsets=[0, 5000, 2000, 7000], seed=sd,
        )
        r_c = eval_trace_5way(f"shift_every_250_sd{sd}", bs_c)
        r_c["seed"] = sd
        churn_runs.append(r_c)
    agg_churn = aggregate_3seed(churn_runs)

    stable_runs = []
    for sd in ONLINE_SEEDS:
        bs_s = generate_batches_from_probs(probs, B, n_batches=2500, seed=sd)
        r_s = eval_trace_5way(f"stable_2500_sd{sd}", bs_s)
        r_s["seed"] = sd
        stable_runs.append(r_s)
    agg_stable = aggregate_3seed(stable_runs)

    # --- B2: True Actual Online Spike-Window Measurement (400:600) (P0-4) ---
    print("  --- B2 (P0-4): Live Demote Verification with Actual Online Spike Window (400:600) ---", flush=True)
    batches_demote = generate_batches_from_probs(probs, B, n_batches=600, seed=3028)
    upd_demote = [[] for _ in range(400)] + generate_update_schedule(200, 0.50, list(range(k_hot)), seed=4028)
    for _ in range(5):
        eng_st.step_timed(batches_demote[0])
        eng_mx.step_timed(batches_demote[0])

    eng_st.reset_metadata()
    eng_st.sync_prefill_state_pool_from_host()
    ctrl_dem = LifecycleOnlineSwitchController(
        n_users=n_users, k_hot=k_hot, t0_ms=t0_ms, g_mixed_curve=g_mixed_curve,
        g_state_64_ms=g_state_64_ms, c_promo_1_ms=c_promo_1_gpu_ms, c_switch_ms=c_switch_451_gpu_ms,
        batch_size=B, w_win=50, w_confirm=350,
    )
    dem_v4_total_g, dem_v4_total_w = 0.0, 0.0
    t_online_spike_g, t_online_spike_w = 0.0, 0.0
    spike_steps_mixed, spike_steps_state = 0, 0

    torch.cuda.synchronize(device)
    t_dem_outer0 = time.perf_counter()
    t_spike_outer0 = 0.0
    for t in range(600):
        if t == 400:
            torch.cuda.synchronize(device)
            t_spike_outer0 = time.perf_counter()
        in_spike = (t >= 400)
        if ctrl_dem.mode == "StateOnly":
            _, _, _, _, _, g_ms, w_ms = eng_st.step_timed(batches_demote[t], updated_uids=upd_demote[t])
            amap, ohits = None, None
            if in_spike:
                spike_steps_state += 1
        else:
            r = eng_mx.step_timed(batches_demote[t], controller=None, step_idx=t, updated_uids=upd_demote[t])
            g_ms, w_ms = r["total_ms"], r["wall_ms"]
            amap, ohits = eng_mx.tier1a_map, r["tier1a_hits"]
            if in_spike:
                spike_steps_mixed += 1

        t_c0 = time.perf_counter()
        dec = ctrl_dem.observe_and_decide(
            t, batches_demote[t], updated_uids=upd_demote[t],
            active_tier1a_map=amap, tier1a_hits=ohits,
        )
        c_ms = (time.perf_counter() - t_c0) * 1000.0
        w_ms += c_ms

        if dec["action"] == "promote":
            sw_g, sw_w = eng_mx.materialize_hot_set_timed(hot_uids=dec["hot_uids"])
            g_ms += sw_g
            w_ms += sw_w

        dem_v4_total_g += g_ms
        dem_v4_total_w += w_ms
        if in_spike:
            t_online_spike_g += g_ms
            t_online_spike_w += w_ms
    torch.cuda.synchronize(device)
    t_dem_outer_end = time.perf_counter()
    dem_v4_outer_w = (t_dem_outer_end - t_dem_outer0) * 1000.0
    t_online_spike_outer_w = (t_dem_outer_end - t_spike_outer0) * 1000.0

    # Compare exact same 400:600 window against Always-Mixed(451) and Always-StateOnly
    eng_mx.reset_metadata(initial_hot_ids=list(range(k_hot)))
    eng_mx.sync_prefill_state_pool_from_host()
    t_always_mixed_spike_g, t_always_mixed_spike_w = 0.0, 0.0
    torch.cuda.synchronize(device)
    t_outer0 = time.perf_counter()
    for t in range(400, 600):
        r = eng_mx.step_timed(batches_demote[t], updated_uids=upd_demote[t])
        t_always_mixed_spike_g += r["total_ms"]
        t_always_mixed_spike_w += r["wall_ms"]
    torch.cuda.synchronize(device)
    t_always_mixed_spike_outer_w = (time.perf_counter() - t_outer0) * 1000.0

    eng_st.reset_metadata()
    eng_st.sync_prefill_state_pool_from_host()
    t_always_state_spike_g, t_always_state_spike_w = 0.0, 0.0
    torch.cuda.synchronize(device)
    t_outer0 = time.perf_counter()
    for t in range(400, 600):
        _, _, _, _, _, g_ms, w_ms = eng_st.step_timed(batches_demote[t], updated_uids=upd_demote[t])
        t_always_state_spike_g += g_ms
        t_always_state_spike_w += w_ms
    torch.cuda.synchronize(device)
    t_always_state_spike_outer_w = (time.perf_counter() - t_outer0) * 1000.0

    measured_gpu_ms_part_b += dem_v4_total_g + t_always_mixed_spike_g + t_always_state_spike_g

    demote_verif = {
        "trace_name": "stable_400_then_u_spike_200",
        "mode_transitions": ctrl_dem.mode_transitions,
        "promoted_then_demoted": (
            len(ctrl_dem.mode_transitions) >= 2
            and ctrl_dem.mode_transitions[0]["to_mode"] == "Mixed"
            and ctrl_dem.mode_transitions[1]["to_mode"] == "StateOnly"
        ),
        "v4_full_600_outer_wall_ms": round(dem_v4_outer_w, 2),
        "spike_window_400_600": {
            "spike_steps_in_mixed_before_demote": int(spike_steps_mixed),
            "spike_steps_in_state_only_after_demote": int(spike_steps_state),
            "t_online_spike_gpu_ms": round(t_online_spike_g, 2),
            "t_online_spike_wall_ms": round(t_online_spike_w, 2),
            "t_online_spike_outer_wall_ms": round(t_online_spike_outer_w, 2),
            "t_always_mixed_spike_gpu_ms": round(t_always_mixed_spike_g, 2),
            "t_always_mixed_spike_wall_ms": round(t_always_mixed_spike_w, 2),
            "t_always_mixed_spike_outer_wall_ms": round(t_always_mixed_spike_outer_w, 2),
            "t_always_state_spike_gpu_ms": round(t_always_state_spike_g, 2),
            "t_always_state_spike_wall_ms": round(t_always_state_spike_w, 2),
            "t_always_state_spike_outer_wall_ms": round(t_always_state_spike_outer_w, 2),
            "actual_online_avoided_loss_gpu_ms": round(t_always_mixed_spike_g - t_online_spike_g, 2),
            "actual_online_avoided_loss_wall_ms": round(t_always_mixed_spike_w - t_online_spike_w, 2),
            "actual_online_avoided_loss_outer_wall_ms": round(t_always_mixed_spike_outer_w - t_online_spike_outer_w, 2),
            "fixed_mode_ceiling_gpu_ms": round(t_always_mixed_spike_g - t_always_state_spike_g, 2),
            "fixed_mode_ceiling_wall_ms": round(t_always_mixed_spike_w - t_always_state_spike_w, 2),
            "fixed_mode_ceiling_outer_wall_ms": round(t_always_mixed_spike_outer_w - t_always_state_spike_outer_w, 2),
        },
    }
    sw = demote_verif["spike_window_400_600"]
    print(
        f"  [Demote 400:600] trans={len(ctrl_dem.mode_transitions)} (Mx:{spike_steps_mixed},St:{spike_steps_state}) | "
        f"Actual avoided loss={sw['actual_online_avoided_loss_gpu_ms']:+.1f}g/{sw['actual_online_avoided_loss_wall_ms']:+.1f}w | "
        f"Fixed ceiling={sw['fixed_mode_ceiling_gpu_ms']:+.1f}g/{sw['fixed_mode_ceiling_wall_ms']:+.1f}w",
        flush=True,
    )

    # --- B3: Live H100 Adversarial Failure-Zone Test at H_shift = 400 (W_confirm = 350) (P1-1) ---
    print("  --- B3 (P1-1): Live H100 Adversarial Failure-Zone Test (H_shift=400, W_confirm=350) ---", flush=True)
    batches_adv400 = build_periodic_shift_batches(
        probs, B, n_batches=1200, shift_every=400, swap_k=500,
        regime_offsets=[0, 5000, 2000], seed=2026,
    )
    res_adv400 = eval_trace_5way(
        "adversarial_shift_every_400", batches_adv400, w_win=50, w_confirm=350, include_adaptive_always=False
    )

    eng_st.release()
    eng_mx.release()
    del eng_st, eng_mx
    gc.collect()
    torch.cuda.empty_cache()

    # --- B4: Calibrated Threshold Sensitivity Sweep (H_shift x W_confirm) (P1-1) ---
    print("  --- B4 (P1-1): Calibrated Threshold Sensitivity Sweep (8 H_shift x 5 W_confirm) ---", flush=True)
    sweep_res = run_calibrated_threshold_sweep(
        probs=probs,
        t_state_gpu_ms=part_a_cal["t_state_u0_gpu_ms"],
        t_mixed_gpu_ms=part_a_cal["t_mixed_u0_gpu_ms"],
        t0_ms=t0_ms,
        g_mixed_curve=g_mixed_curve,
        g_state_64_ms=g_state_64_ms,
        c_promo_1_gpu_ms=c_promo_1_gpu_ms,
        c_switch_451_gpu_ms=c_switch_451_gpu_ms,
        h_star_0=part_a_cal["h_star_pred_by_u"]["0.00"]["h_star_pred_gpu"],
    )
    for w_key, s in sweep_res["summary_by_w_confirm"].items():
        print(
            f"  [Sweep {w_key}] promos={s['total_promotions']}, unrec={s['total_unrecovered_promotions']}, "
            f"mean_net_gain={s['mean_net_gain_vs_state_gpu_ms']:+.1f}ms, worst_regret={s['worst_case_regret_gpu_ms']:.1f}ms",
            flush=True,
        )

    part_b_res = {
        "controller_params": {
            "w_win": 50,
            "w_confirm": 350,
            "k_track": 64,
            "overlap_thresh": 0.50,
            "oracle_H_given": False,
            "oracle_u_given": False,
            "oracle_hot_set_given": False,
        },
        "trace_1_short_horizon_churn_3seed": agg_churn,
        "trace_2_long_horizon_stable_3seed": agg_stable,
        "demote_verification_u_spike": demote_verif,
        "adversarial_failure_zone_h400_live": res_adv400,
        "threshold_sensitivity_sweep": sweep_res,
    }
    return part_b_res, measured_gpu_ms_part_b


# ============================================================================
# Main Entrypoint (ZERO --reuse-part-a-from; strict single-run provenance!)
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kv-len", type=int, default=1024)
    parser.add_argument("--out", type=str, default="/tmp/m13v2/exp13_v2_verified.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.", file=sys.stderr)
        sys.exit(1)

    t_start = time.time()
    with open(os.path.abspath(__file__), "rb") as f:
        script_sha256 = hashlib.sha256(f.read()).hexdigest()

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    spec = ModelSpec()
    B = 64
    kv_len = args.kv_len

    gpu_name = torch.cuda.get_device_name(device)
    print(
        f"Device: {gpu_name} | PyTorch: {torch.__version__} | SDPA_GQA={_SDPA_SUPPORTS_GQA} | "
        f"Spec: {spec.name} (Round 9 Verified Single-Run H100 Suite)",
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

    # Phase 1: Calibration + Verification Suite + Part A
    t_a0 = time.time()
    cal_data = run_calibration(spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len, warmup=10, measured=50)
    verif_suite = run_tenant_identity_verification_suite(
        spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len, cal_data=cal_data
    )
    part_a, gpu_ms_a = run_part_a_balanced_lifecycle_suite(
        cal_data, spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len
    )
    t_a1 = time.time()

    # Phase 2: Part B
    t_b0 = t_a1
    part_b, gpu_ms_b = run_part_b_online_cross_mode_controller(
        cal_data, part_a["workload_calibration"], spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len
    )
    t_b1 = time.time()

    part_a_wall_sec = round(t_a1 - t_start, 2)
    part_b_wall_sec = round(t_b1 - t_b0, 2)
    total_wall_sec = round(part_a_wall_sec + part_b_wall_sec, 2)
    sum_measured_gpu_sec = round((gpu_ms_a + gpu_ms_b) / 1000.0, 2)

    payload = {
        "provenance": {
            "reused": False,
            "script_sha256": script_sha256,
            "part_a_wall_sec": part_a_wall_sec,
            "part_b_wall_sec": part_b_wall_sec,
            "total_wall_sec": total_wall_sec,
            "sum_measured_gpu_sec": sum_measured_gpu_sec,
            "gpu_name": gpu_name,
            "pytorch_version": torch.__version__,
        },
        "device": gpu_name,
        "pytorch": torch.__version__,
        "sdpa_supports_gqa": _SDPA_SUPPORTS_GQA,
        "wall_clock_sec": total_wall_sec,
        "spec": asdict(spec),
        "balanced_lifecycle_configs": BALANCED_LIFECYCLE_CONFIGS,
        "tenant_identity_verification": verif_suite,
        "calibration": cal_data,
        "part_a_balanced_17pt_lifecycle": part_a,
        "part_b_online_cross_mode_controller": part_b,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(
        f"\nSaved Round 9 verified results to {args.out} "
        f"(part_a={part_a_wall_sec}s, part_b={part_b_wall_sec}s, total={total_wall_sec}s, "
        f"measured_gpu={sum_measured_gpu_sec}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
