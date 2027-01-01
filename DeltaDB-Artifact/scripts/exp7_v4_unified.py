#!/usr/bin/env python3
"""
Exp 7-v4 (Work Package C — Consolidated H100 Verification Suite):
Closes ALL GPU / optimizer / dynamic / memory / versioning audit items
(D01-D11, E01-E06, A05) in ONE clean 1x H100 80GB run:

  1. D02 Unit Test: Unified Regret Denominator Invariance (order-invariant T* over locked K_unified).
  2. D09 Fix: Strictly descending ranked bimodal distributions with explicit uid <-> rank mapping.
  3. D01, D03, D04, D08, E06:
     - Live H100 capacity sweeps across ALL 9 workloads (6 Zipf + 3 Bimodal, dense near-boundary grid on 1.5 GiB).
     - 4-Way Controlled Optimizer Ablation (V0, V1, V2, V3 + EndpointSelector) under IDENTICAL calibrated constants,
       IDENTICAL probability inputs, IDENTICAL candidate pool, paired traces, and rotated evaluation order.
     - Online History-Window Estimator with Shuffled UIDs (disjoint 200-batch warmup + Good-Turing smoothing) on 3 workloads.
  4. D10: Full GPU Memory Budget & Peak Allocation Breakdown across all 4 modes on live H100.
  5. E01, E02, E03, E04:
     - Algorithm 1B 5-trace state-machine verification + deterministic replay (promoted & evicted UIDs).
     - Chained End-to-End Dynamic Lifecycle (3 seeds, ddof=1 sample std, per-seed breakdown) on BOTH
       bimodal_100k_1.5gib (where V3 auto-selects Mixed!) and zipf_10k_a1.6 (explicitly comparing StateOnly,
       Dedup-LRU-Dynamic, Fixed-Mixed, Adaptive-Always, Adaptive-Gated, AutoPlanned-DeltaDB).
     - BOTH GPU CUDA-event timing AND outer monotonic wall-clock timing (time.perf_counter()) with G_gpu(t), G_wall(t), t_be.
  6. A05 & E05: Real H100 9 MiB Version-Tagged GPU Cache Invalidation & Stale-Promotion Race Test.

Model: Qwen3-8B (36 layers, GQA 32/8, SwiGLU 4096/12288, BF16), B=64, kv_len=1024, H100 80GB.
100% self-contained.
"""

from __future__ import annotations

import argparse
import gc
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

    def forward(self, lora_emb: Tensor) -> dict[str, dict[str, Tensor]]:
        with torch.autocast(
            device_type=lora_emb.device.type,
            dtype=torch.bfloat16,
            enabled=lora_emb.device.type == "cuda",
        ):
            h = self.layers(lora_emb)
            h = h / torch.norm(h, dim=-1, keepdim=True)
            flat = self.head(h)[:, :, 0]
        d_in = self.spec.intermediate_size
        A = flat[..., :d_in] * self.scaler_A["down_proj"]
        B = flat[..., d_in:] * self.scaler_B["down_proj"]
        return {"down_proj": {"A": A, "B": B}}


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

        q = q.view(bs, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bs, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bs, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)

        k_cache[:, :, kv_len : kv_len + 1, :].copy_(k)
        v_cache[:, :, kv_len : kv_len + 1, :].copy_(v)

        attn_out = F.scaled_dot_product_attention(q, k_cache, v_cache, is_causal=False, enable_gqa=True)
        attn_out = attn_out.transpose(1, 2).reshape(bs, 1, self.q_dim)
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
# Helpers: D02 Unified Regret, D09 Ranked Distributions, LRU, Decoding
# ============================================================================
def compute_unified_regrets(
    locked_pool: dict[tuple[str, int], float],
    policy_choices: dict[str, tuple[str, int]],
) -> dict[str, Any]:
    """
    D02: Unified regret denominator T* = min_{p in K_unified} T(p).
    Every policy's selected (plan, k) MUST be in locked_pool before computing T*,
    ensuring invariance to policy evaluation order.
    """
    for pname, key in policy_choices.items():
        if key not in locked_pool:
            raise KeyError(f"Policy {pname} selection {key} missing from locked_pool!")
    oracle_key, t_star = min(locked_pool.items(), key=lambda kv: kv[1])
    per_policy: dict[str, Any] = {}
    for pname, key in policy_choices.items():
        t_sel = locked_pool[key]
        regret_pct = 100.0 * (t_sel - t_star) / t_star
        per_policy[pname] = {
            "plan": key[0],
            "k_selected": int(key[1]),
            "avg_ms": round(t_sel, 3),
            "regret_pct": round(regret_pct, 4),
        }
    return {
        "oracle": {
            "plan": oracle_key[0],
            "k_star": int(oracle_key[1]),
            "avg_ms": round(t_star, 3),
        },
        "k_unified_size": len(locked_pool),
        "policies": per_policy,
    }


class LRUCacheMeta:
    def __init__(self, capacity: int, n_users: int, prefill_ids: list[int] | None = None):
        self.capacity = capacity
        self.n_users = n_users
        self._map: OrderedDict[int, int] = OrderedDict()
        if prefill_ids is not None:
            init_ids = prefill_ids[:capacity]
        else:
            init_ids = list(range(min(capacity, n_users)))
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
    probs = weights / weights.sum()
    assert abs(float(probs.sum()) - 1.0) < 1e-12
    assert bool(np.all(np.diff(probs) <= 1e-15))
    return probs


def get_bimodal_probs_ranked(
    n_users: int,
    n_hot: int,
    hot_mass: float,
    tail_alpha: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    D09 Fix: Enterprise hot-core + Zipf long-tail distribution, strictly sorted descending
    by probability with explicit raw_uid <-> rank mapping preserved so top-k probability mass
    matches prefilled hot tenant IDs 0..k-1 100%.
    """
    raw_probs = np.empty(n_users, dtype=np.float64)
    raw_probs[:n_hot] = hot_mass / n_hot
    n_tail = n_users - n_hot
    tail_ranks = np.arange(1, n_tail + 1, dtype=np.float64)
    tail_w = np.power(tail_ranks, -tail_alpha)
    raw_probs[n_hot:] = (1.0 - hot_mass) * (tail_w / tail_w.sum())
    raw_probs /= raw_probs.sum()

    # Stable descending sort -> rank_to_raw_uid[rank] = raw_uid
    rank_to_raw_uid = np.argsort(-raw_probs, kind="mergesort")
    sorted_probs = raw_probs[rank_to_raw_uid].copy()
    sorted_probs /= sorted_probs.sum()

    raw_uid_to_rank = np.empty(n_users, dtype=np.int64)
    raw_uid_to_rank[rank_to_raw_uid] = np.arange(n_users, dtype=np.int64)

    n_tail_above_core = int(np.sum(raw_probs[n_hot:] > (hot_mass / n_hot)))
    sum_p = float(sorted_probs.sum())
    is_mono = bool(np.all(np.diff(sorted_probs) <= 1e-15))
    assert abs(sum_p - 1.0) < 1e-12, f"Prob sum mismatch: {sum_p}"
    assert is_mono, "Bimodal probabilities not monotonically descending!"

    meta = {
        "n_hot": n_hot,
        "hot_mass": hot_mass,
        "tail_alpha": tail_alpha,
        "n_tail_promoted_above_core": n_tail_above_core,
        "sum_probs": round(sum_p, 12),
        "is_monotonic_descending": is_mono,
        "top_100_mass": round(float(sorted_probs[:100].sum()), 6),
        "top_80_mass": round(float(sorted_probs[:80].sum()), 6),
        "p_rank0": round(float(sorted_probs[0]), 6),
        "p_rank_nhot_minus1": round(float(sorted_probs[n_hot - 1]), 6),
        "p_rank_nhot": round(float(sorted_probs[n_hot]), 6),
    }
    return sorted_probs, meta


def probs_to_cdf(probs: np.ndarray) -> np.ndarray:
    cdf = np.empty(len(probs) + 1, dtype=np.float64)
    cdf[0] = 0.0
    np.cumsum(probs, out=cdf[1:])
    cdf[-1] = 1.0
    return cdf


def generate_batches_from_probs(
    probs: np.ndarray, batch_size: int, n_batches: int, seed: int = 42
) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    cdf = probs_to_cdf(probs)[1:]
    u = rng.random(n_batches * batch_size)
    uids = np.searchsorted(cdf, u, side="right")
    uids = np.clip(uids, 0, len(probs) - 1).tolist()
    return [uids[i * batch_size : (i + 1) * batch_size] for i in range(n_batches)]


def generate_zipf_batches(
    n_users: int, alpha: float, batch_size: int, n_batches: int, seed: int = 42
) -> list[list[int]]:
    return generate_batches_from_probs(get_zipf_probs(n_users, alpha), batch_size, n_batches, seed)


def apply_batched_lora_16(mlp_act: Tensor, flat_lora_l: Tensor, d_in: int, scaling: float) -> Tensor:
    A = flat_lora_l[:, :, :d_in]
    B_mat = flat_lora_l[:, :, d_in:]
    h = torch.bmm(A, mlp_act.unsqueeze(-1))
    out = torch.bmm(B_mat.transpose(1, 2), h).squeeze(-1)
    return out * scaling


@torch.inference_mode()
def decode_unscaled_gen_lora(
    head: StandaloneHyperLoRAHead,
    packed_state: Tensor,
    layer_map_list: list[int],
    dtype: torch.dtype,
) -> Tensor:
    N = packed_state.shape[0]
    spec = head.spec
    head_w = head.head.weight.to(device=packed_state.device, dtype=dtype).contiguous()
    h_22 = head.layers(packed_state.to(dtype))
    h_22 = h_22 / torch.norm(h_22, dim=-1, keepdim=True)
    h_22_c = h_22.transpose(0, 1).contiguous().view(spec.encoder_layers, N * spec.r_gen, spec.d_latent)
    out = torch.empty((N, spec.n_layers, spec.r_gen, spec.d_lora), device=packed_state.device, dtype=dtype)
    for l in range(spec.n_layers):
        mm_out = torch.mm(h_22_c[layer_map_list[l]], head_w[l])
        out[:, l].copy_(mm_out.view(N, spec.r_gen, spec.d_lora))
    return out


# ============================================================================
# Engines (Base, Materialized-LRU-18M, Materialized-Dedup-9M, StateOnly, CostHybrid)
# All engines now return BOTH GPU CUDA-event time AND outer wall-clock time (E04)
# ============================================================================
class BaseQwen3CGEngine:
    def __init__(
        self,
        spec: ModelSpec,
        backbone: Qwen3Backbone,
        device: torch.device,
        dtype: torch.dtype,
        x: Tensor,
        k_caches: list[Tensor],
        v_caches: list[Tensor],
        kv_len: int,
    ):
        self.spec = spec
        self.backbone = backbone
        self.device = device
        self.static_x = x.clone()
        self.k_caches = k_caches
        self.v_caches = v_caches
        self.kv_len = kv_len
        self.static_out = torch.empty_like(self.static_x)
        self.stream = torch.cuda.Stream(device=device)
        self.graph = torch.cuda.CUDAGraph()
        self._capture()

    @torch.inference_mode()
    def _forward(self) -> Tensor:
        h = self.static_x
        for l, layer in enumerate(self.backbone.layers):
            x_attn, _, base_down = layer.forward_pre_lora(h, self.k_caches[l], self.v_caches[l], self.kv_len)
            h = x_attn + base_down.unsqueeze(1)
        return h

    @torch.inference_mode()
    def _capture(self) -> None:
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.static_out.copy_(self._forward())
        torch.cuda.synchronize(self.device)
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.static_out.copy_(self._forward())
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def benchmark(self, warmup: int, measured: int) -> dict[str, Any]:
        B = self.static_x.shape[0]
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.stream):
            for _ in range(warmup):
                self.graph.replay()
        self.stream.synchronize()

        times = []
        for _ in range(measured):
            with torch.cuda.stream(self.stream):
                ev_s.record(self.stream)
                self.graph.replay()
                ev_e.record(self.stream)
            self.stream.synchronize()
            times.append(ev_s.elapsed_time(ev_e))
        arr = np.array(times, dtype=np.float64)
        avg_ms = float(np.mean(arr))
        return {
            "engine": "Base-Qwen3-CG",
            "batch_size": B,
            "avg_ms": round(avg_ms, 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "throughput_rps": round((B * 1000.0) / avg_ms, 1),
        }

    def release(self) -> None:
        del self.graph, self.static_x, self.static_out


class MaterializedLRUCGEngine:
    def __init__(
        self,
        spec: ModelSpec,
        backbone: Qwen3Backbone,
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
        self.cap = max(int((cache_budget_gb * (1024**3)) // spec.full_lora_bytes_bf16), batch_size)
        self.lru = LRUCacheMeta(self.cap, n_users, prefill_ids=prefill_ids)

        self.hbm_cache = torch.empty((self.cap, spec.n_layers, spec.r_total, spec.d_lora), device=device, dtype=dtype)
        self.batch_lora = torch.empty((batch_size, spec.n_layers, spec.r_total, spec.d_lora), device=device, dtype=dtype)
        self.host_pool_size = batch_size * 2
        self.host_pool = torch.empty(
            (self.host_pool_size, spec.n_layers, spec.r_total, spec.d_lora),
            dtype=dtype,
            pin_memory=True,
        )
        self.peak_active_adapter_mib = self.batch_lora.nbytes / (1024**2)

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
        torch.index_select(self.hbm_cache, 0, self.static_slot_ids, out=self.batch_lora)
        h = self.static_x
        d_in = self.spec.intermediate_size
        scaling = self.spec.lora_scaling
        for l, layer in enumerate(self.backbone.layers):
            x_attn, mlp_act, base_down = layer.forward_pre_lora(h, self.k_caches[l], self.v_caches[l], self.kv_len)
            lora_out = apply_batched_lora_16(mlp_act, self.batch_lora[:, l], d_in, scaling)
            h = x_attn + (base_down + lora_out).unsqueeze(1)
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
    def step_timed(self, user_ids: list[int]) -> tuple[Tensor, int, int, float, float, float, float]:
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

    def memory_components_bytes(self) -> dict[str, int]:
        return {
            "m_shared_prior": 0,
            "m_ring_buf": 0,
            "m_workspace": (
                self.batch_lora.nbytes
                + self.static_x.nbytes
                + self.static_out.nbytes
                + self.static_slot_ids.nbytes
            ),
            "m_cache_tier1a": self.hbm_cache.nbytes,
            "m_cache_tier1b": 0,
        }

    def release(self) -> None:
        del self.graph, self.hbm_cache, self.batch_lora, self.host_pool
        del self.static_x, self.static_out, self.static_slot_ids, self.slot_ids_cpu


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
        self.peak_active_adapter_mib = (self.batch_gen.nbytes + spec.shared_lora_bytes_bf16) / (1024**2)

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
    def step_timed(self, user_ids: list[int]) -> tuple[Tensor, int, int, float, float, float, float]:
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

    def memory_components_bytes(self) -> dict[str, int]:
        return {
            "m_shared_prior": self.bias_A.nbytes + self.bias_B.nbytes + self.scaler_ab.nbytes,
            "m_ring_buf": 0,
            "m_workspace": (
                self.batch_gen.nbytes
                + self.static_x.nbytes
                + self.static_out.nbytes
                + self.static_slot_ids.nbytes
            ),
            "m_cache_tier1a": self.hbm_cache.nbytes,
            "m_cache_tier1b": 0,
        }

    def release(self) -> None:
        del self.graph, self.hbm_cache, self.batch_gen, self.host_pool
        del self.bias_A, self.bias_B, self.scaler_ab
        del self.static_x, self.static_out, self.static_slot_ids, self.slot_ids_cpu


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
            assert decode_buf_pool is not None and decode_buf_pool.shape[0] >= m_decode
            assert ring_buf_ext.shape[1] >= batch_size + m_decode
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
        self.peak_active_adapter_mib = (self.ring_buf.nbytes + spec.shared_lora_bytes_bf16) / (1024**2)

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
    def step_timed(self, user_ids: list[int]) -> tuple[Tensor, int, int, float, float, float, float]:
        t_wall0 = time.perf_counter()
        slot_ids, misses, hits = self.lru.lookup_batch(user_ids)
        self.slot_ids_cpu.copy_(torch.tensor(slot_ids, dtype=torch.long))
        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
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
            len(misses),
            self.ev_start.elapsed_time(self.ev_after_h2d),
            self.ev_after_h2d.elapsed_time(self.ev_end),
            self.ev_start.elapsed_time(self.ev_end),
            wall_ms,
        )

    def memory_components_bytes(self) -> dict[str, int]:
        return {
            "m_shared_prior": self.bias_A.nbytes + self.bias_B.nbytes + self.scaler_ab.nbytes,
            "m_ring_buf": self.ring_buf.nbytes,
            "m_workspace": (
                self.head_w.nbytes
                + self.static_x.nbytes
                + self.pgraph.static_out.nbytes
                + self.pgraph.static_hit_slots.nbytes
                + self.pgraph.static_dec_slots.nbytes
            ),
            "m_cache_tier1a": 0,
            "m_cache_tier1b": self.state_pool.nbytes,
        }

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

        total_bytes = int(cache_budget_gb * (1024**3))
        used_shared = spec.shared_lora_bytes_bf16
        used_1a = k_hot * spec.gen_lora_bytes_bf16
        rem_bytes = max(0, total_bytes - used_shared - used_1a)
        self.k_state = max(int(rem_bytes // spec.packed_state_bytes_fp32), batch_size)
        self.cap = self.k_hot + self.k_state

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
        decode_buf_bytes = self.decode_buf_pool.nbytes if self.decode_buf_pool is not None else 0
        self.peak_active_adapter_mib = (
            self.ring_buf_ext.nbytes + decode_buf_bytes + spec.shared_lora_bytes_bf16
        ) / (1024**2)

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
        if self.k_hot > 0:
            hot_init = (
                initial_hot_ids[: self.k_hot]
                if initial_hot_ids is not None
                else list(range(min(self.k_hot, self.n_users)))
            )
            for slot, uid in enumerate(hot_init):
                self.tier1a_map[uid] = slot
                self.tier1a_slot_to_uid[slot] = uid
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
    def step_timed(
        self,
        user_ids: list[int],
        controller: Any = None,
        step_idx: int = 0,
    ) -> dict[str, Any]:
        t_wall0 = time.perf_counter()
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
            "promo_h2d_loads": promo_h2d_loads,
            "promotions": len(planned_promos),
            "actual_md": actual_md,
            "bucket_md": bucket_md,
            "h2d_ms": h2d_ms,
            "compute_ms": compute_ms,
            "total_ms": total_ms,
            "wall_ms": wall_ms,
            "cpu_ctrl_ms": cpu_ctrl_ms,
        }

    def memory_components_bytes(self) -> dict[str, int]:
        graph_ws = sum(
            pg.static_out.nbytes + pg.static_hit_slots.nbytes + pg.static_dec_slots.nbytes + pg.static_miss_dst_rows.nbytes
            for pg in self.graphs.values()
        )
        return {
            "m_shared_prior": self.bias_A.nbytes + self.bias_B.nbytes + self.scaler_ab.nbytes,
            "m_ring_buf": self.ring_buf_ext.nbytes,
            "m_workspace": (
                (self.decode_buf_pool.nbytes if self.decode_buf_pool is not None else 0)
                + self.head_w.nbytes
                + self.static_x.nbytes
                + graph_ws
            ),
            "m_cache_tier1a": self.tier1a_cache.nbytes if self.tier1a_cache is not None else 0,
            "m_cache_tier1b": self.state_pool.nbytes,
        }

    def release(self) -> None:
        for pg in self.graphs.values():
            pg.release()
        self.graphs.clear()
        del self.tier1a_cache, self.state_pool, self.host_pool, self.ring_buf_ext, self.decode_buf_pool
        del self.bias_A, self.bias_B, self.head_w, self.scaler_ab
        del self.static_x, self.hit_slots_cpu, self.dec_slots_cpu, self.miss_dst_rows_cpu


# ============================================================================
# Deterministic Controllers: Algorithm 1 (Adaptive-Always) & Algorithm 1B (Adaptive-Gated)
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
    """
    Algorithm 1B: Steady-State Gated Adaptive Controller.
    EMA alpha=0.15, shift drop >= 0.03 or single-batch >= 0.10, W_recheck=16,
    hysteresis 1.25 (steady) / 1.15 (fast), cap=B/8=8 (fast) / 1 (steady),
    recovery <= 0.015 for 5 consecutive batches, 60-batch permanent step-down cooldown.
    """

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
# D03: 4-Way Controlled Optimizer Ablation (V0, V1, V2, V3 + EndpointSelector)
# ============================================================================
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


def bucket_map(m: int, buckets: tuple[int, ...] = CostHybridCGEngine.BUCKETS) -> int:
    for b in buckets:
        if m <= b:
            return b
    return buckets[-1]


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
) -> dict[str, Any]:
    """
    D03 Controlled Ablation under IDENTICAL calibrated constants, probs, and feasibility:
      - V0: Mean-interp g_mixed(E[M_d]), NO g_state(64) mode-split, NO Dedup candidate
      - V1: Mean-interp g_mixed(E[M_d]) + g_state(64) mode-split, NO Dedup candidate
      - V2: Bucketed E[g_mixed(b(M_d))] + g_state(64) mode-split, NO Dedup candidate
      - V3: Full Bucket-Aware E[g_mixed(b(M_d))] + g_state(64) mode-split + Dedup candidate
      - EndpointSelector: Only {StateOnly, Dedup-9M}
    """
    n_users = len(probs)
    cdf = probs_to_cdf(probs)
    total_bytes = int(m_hbm_gib * (1024**3))
    total_mib = m_hbm_gib * 1024.0
    shared_mib = spec.shared_lora_bytes_bf16 / (1024**2)
    gen_mib = spec.gen_lora_bytes_bf16 / (1024**2)
    state_mib = spec.packed_state_bytes_fp32 / (1024**2)

    k_state_only = min(n_users, max(int(total_bytes // spec.packed_state_bytes_fp32), batch_size))
    p_miss_state_only = max(0.0, 1.0 - float(cdf[k_state_only]))
    cost_state_only_split = t0_ms + g_state_64_ms + batch_size * p_miss_state_only * t_h2d_state_ms
    cost_state_only_nosplit = t0_ms + g_mixed_curve[batch_size] + batch_size * p_miss_state_only * t_h2d_state_ms

    k_max_dedup = min(n_users, max(int(total_bytes // spec.gen_lora_bytes_bf16), batch_size))
    p_miss_dedup = max(0.0, 1.0 - float(cdf[k_max_dedup]))
    cost_dedup = t_dedup_compute_ms + batch_size * p_miss_dedup * t_h2d_9m_ms

    k_max_mixed = min(n_users, int((total_mib - shared_mib - batch_size * state_mib) // gen_mib))
    xs = sorted(g_mixed_curve.keys())
    ys = [g_mixed_curve[m] for m in xs]
    g_bucket_vec = np.array([g_mixed_curve[bucket_map(m, buckets)] for m in range(batch_size + 1)], dtype=np.float64)

    use_mode_split = variant in ("V1", "V2", "V3", "EndpointSelector")
    use_bucket_pmf = variant in ("V2", "V3")
    allow_dedup = variant in ("V3", "EndpointSelector")
    allow_mixed = variant in ("V0", "V1", "V2", "V3")

    cost_state_only = cost_state_only_split if use_mode_split else cost_state_only_nosplit
    candidates: list[tuple[str, int, float]] = [("state_only", 0, cost_state_only)]
    if allow_dedup:
        candidates.append(("dedup_9m", k_max_dedup, cost_dedup))

    best_mixed_k: int | None = None
    best_mixed_cost: float | None = None
    if allow_mixed and k_max_mixed >= 1:
        best_mixed_k = 1
        best_mixed_cost = float("inf")
        for k in range(1, k_max_mixed + 1):
            rem_mib = total_mib - shared_mib - k * gen_mib
            k_state = min(n_users - k, max(int(rem_mib // state_mib), batch_size))
            p_hit_1a = float(cdf[k])
            p_miss_hbm = max(0.0, 1.0 - float(cdf[min(n_users, k + k_state)]))
            if use_bucket_pmf:
                pmf = binomial_pmf_vector(batch_size, 1.0 - p_hit_1a)
                exp_g = float(np.dot(pmf, g_bucket_vec))
            else:
                exp_md = batch_size * (1.0 - p_hit_1a)
                exp_g = float(np.interp(exp_md, xs, ys))
            cost_k = t0_ms + exp_g + batch_size * p_miss_hbm * t_h2d_state_ms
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
            "dedup_9m": round(cost_dedup, 4) if allow_dedup else None,
            "best_mixed": round(best_mixed_cost, 4) if best_mixed_cost is not None else None,
            "best_mixed_k": int(best_mixed_k) if best_mixed_k is not None else None,
        },
        "k_max_dedup": int(k_max_dedup),
        "k_max_mixed": int(k_max_mixed),
    }


def estimate_online_distribution_good_turing(
    warmup_batches: list[list[int]],
    n_users: int,
) -> tuple[np.ndarray, list[int], dict[str, Any]]:
    """
    D08: Estimate tenant ranking AND empirical probabilities from a disjoint warmup window
    with Good-Turing unseen-tail smoothing (zero knowledge of true UID ranking).
    """
    counts = np.zeros(n_users, dtype=np.int64)
    for b in warmup_batches:
        for u in b:
            counts[u] += 1
    total_obs = int(counts.sum())
    n_seen = int(np.sum(counts > 0))
    n_unseen = n_users - n_seen
    n1 = int(np.sum(counts == 1))

    p_hat = np.zeros(n_users, dtype=np.float64)
    if n_unseen > 0:
        p_unseen_total = min(0.5, max(n1, 1) / float(total_obs))
        p_hat[counts > 0] = (1.0 - p_unseen_total) * (counts[counts > 0] / float(total_obs))
        p_hat[counts == 0] = p_unseen_total / float(n_unseen)
    else:
        p_unseen_total = 0.0
        p_hat = counts / float(total_obs)
    p_hat /= p_hat.sum()

    ranked_uids = np.argsort(-p_hat, kind="mergesort")
    sorted_probs = p_hat[ranked_uids].copy()
    sorted_probs /= sorted_probs.sum()

    return sorted_probs, ranked_uids.tolist(), {
        "warmup_batches": len(warmup_batches),
        "total_obs": total_obs,
        "unique_seen": n_seen,
        "singletons_n1": n1,
        "p_unseen_total": round(p_unseen_total, 5),
    }


# ============================================================================
# CPU Unit Tests: D02 + D09 + E01 (5-Trace Algorithm 1B) + P0-1/P0-2 Routing
# ============================================================================
def run_e01_algorithm1b_5trace_verification() -> dict[str, Any]:
    """
    E01: 5 hand-verifiable traces verifying Algorithm 1B's exact state transitions
    (EMA alpha=0.15, drop>=0.03 or single-batch>=0.10, W_recheck=16, hysteresis 1.25/1.15,
    cap=8, recovery <=0.015 for 5 consecutive batches, 60-batch permanent step-down cooldown)
    + deterministic replay matching BOTH promoted AND evicted UIDs.
    """
    B = 64
    n_users = 200
    k_hot = 64

    def make_ctrl():
        t1a_map = {u: u for u in range(k_hot)}
        t1a_s2u = list(range(k_hot))
        ctrl = GatedLazyDecayTier1AController(n_users, k_hot, list(range(k_hot)))
        return ctrl, t1a_map, t1a_s2u

    # Trace 1: steady (100% hits for 40 batches) -> never enters fast_mode, rechecks at 16, 32
    c1, m1, s1 = make_ctrl()
    steady_batch = list(range(64))
    for t in range(40):
        c1.plan_promotions(t, steady_batch, m1, s1, tier1a_hits=64)
    assert c1.fast_mode_steps_total == 0
    assert c1.steady_rechecks_total == 2  # steps 16 and 32

    # Trace 2: sudden_drop (hit rate drops from 1.0 to 0.875 -> single-batch drop 0.125 >= 0.10)
    c2, m2, s2 = make_ctrl()
    for t in range(6):
        c2.plan_promotions(t, steady_batch, m2, s2, tier1a_hits=64)
    assert not c2.fast_mode
    drop_batch = [100 + i for i in range(8)] + list(range(56))  # 56/64 = 0.875
    promos_2 = c2.plan_promotions(6, drop_batch, m2, s2, tier1a_hits=56)
    assert c2.fast_mode is True, "Sudden drop >= 0.10 must enter fast_mode immediately!"
    assert len(promos_2) <= 8  # cap = B/8 = 8

    # Trace 3: gradual_drop (hit rate 60/64=0.9375, single-batch drop 0.0625 < 0.10, but EMA drops > 0.03)
    c3, m3, s3 = make_ctrl()
    for t in range(6):
        c3.plan_promotions(t, steady_batch, m3, s3, tier1a_hits=64)
    grad_batch = [100, 101, 102, 103] + list(range(60))  # 60/64 = 0.9375 (drop=0.0625 < 0.10)
    entered_step = None
    for t in range(6, 20):
        c3.plan_promotions(t, grad_batch, m3, s3, tier1a_hits=60)
        if c3.fast_mode and entered_step is None:
            entered_step = t
            break
    # Analytically: after k steps of h=0.9375 from h_ema=1.0, 1 - h_ema = 0.0625 * (1 - 0.85^k) > 0.03 -> k=5 (step 10)
    assert entered_step == 10, f"Expected gradual_drop entry at step 10, got {entered_step}"

    # Trace 4: recovery (enter fast_mode via sudden drop, then 100% hits -> exits after 5 consecutive batches with h_ema >= h_peak - 0.015)
    c4, m4, s4 = make_ctrl()
    for t in range(6):
        c4.plan_promotions(t, steady_batch, m4, s4, tier1a_hits=64)
    c4.plan_promotions(6, drop_batch, m4, s4, tier1a_hits=56)
    assert c4.fast_mode is True
    exited_step = None
    for t in range(7, 30):
        c4.plan_promotions(t, steady_batch, m4, s4, tier1a_hits=64)
        if not c4.fast_mode and exited_step is None:
            exited_step = t
            break
    assert exited_step is not None and exited_step >= 12, f"Unexpected recovery exit step: {exited_step}"

    # Trace 5: permanent_step_down (hit rate permanently stays at 0.75 -> exits at fast_steps == 60 and resets h_peak)
    c5, m5, s5 = make_ctrl()
    for t in range(6):
        c5.plan_promotions(t, steady_batch, m5, s5, tier1a_hits=64)
    low_batch = [100 + i for i in range(16)] + list(range(48))  # 48/64 = 0.75
    c5.plan_promotions(6, low_batch, m5, s5, tier1a_hits=48)
    assert c5.fast_mode is True
    cooldown_exit_step = None
    for t in range(7, 80):
        c5.plan_promotions(t, low_batch, m5, s5, tier1a_hits=48)
        if not c5.fast_mode and cooldown_exit_step is None:
            cooldown_exit_step = t
            break
    assert cooldown_exit_step == 66, f"Expected permanent step-down exit at step 66 (6+60), got {cooldown_exit_step}"
    assert abs(c5.h_peak - 0.75) < 1e-3

    # Deterministic replay check matching BOTH promoted AND evicted UIDs
    def run_det(seed: int) -> list[tuple[int, int, int]]:
        batches = generate_zipf_batches(500, 1.4, 64, 50, seed=seed)
        m = {u: u for u in range(32)}
        s = list(range(32))
        c = GatedLazyDecayTier1AController(500, 32, list(range(32)))
        log = []
        for t, b in enumerate(batches):
            hits = sum(1 for u in b if u in m)
            p = c.plan_promotions(t, b, m, s, tier1a_hits=hits)
            c.commit_promotions(p, m, s)
            log.extend(p)
        return log

    rep1 = run_det(77)
    rep2 = run_det(77)
    assert rep1 == rep2 and len(rep1) > 0, "Deterministic replay failed!"

    return {
        "passed": True,
        "trace1_steady_fast_steps": c1.fast_mode_steps_total,
        "trace1_steady_rechecks": c1.steady_rechecks_total,
        "trace2_sudden_drop_entered_immediately": True,
        "trace3_gradual_drop_entered_step": entered_step,
        "trace4_recovery_exited_step": exited_step,
        "trace5_permanent_stepdown_exited_step": cooldown_exit_step,
        "trace5_reset_h_peak": round(float(c5.h_peak), 4),
        "deterministic_replay_events_matched": len(rep1),
    }


@torch.inference_mode()
def run_cpu_unit_tests() -> dict[str, Any]:
    # 1. D02 Unit Test: Unified Regret Denominator Invariance
    pool_ab = {("grid_min", 0): 12.0, ("A", 1): 11.0, ("B", 2): 11.5}
    res_ab = compute_unified_regrets(pool_ab, {"A": ("A", 1), "B": ("B", 2)})
    res_ba = compute_unified_regrets(pool_ab, {"B": ("B", 2), "A": ("A", 1)})
    assert res_ab["oracle"]["avg_ms"] == 11.0 and res_ba["oracle"]["avg_ms"] == 11.0
    assert res_ab["policies"]["A"]["regret_pct"] == 0.0 and res_ba["policies"]["A"]["regret_pct"] == 0.0
    assert abs(res_ab["policies"]["B"]["regret_pct"] - (100.0 * 0.5 / 11.0)) < 1e-3
    assert f"{res_ab['policies']['B']['regret_pct']:.2f}" == "4.55"
    assert res_ab["policies"]["B"]["regret_pct"] == res_ba["policies"]["B"]["regret_pct"]

    # 2. D09 Unit Test: Ranked bimodal monotonicity & mass
    bi_probs, bi_meta = get_bimodal_probs_ranked(100_000, 100, 0.75, 1.0)
    assert bi_meta["is_monotonic_descending"] is True
    assert abs(bi_meta["sum_probs"] - 1.0) < 1e-12

    # 3. E01 Unit Test: 5-trace Algorithm 1B state machine + deterministic replay
    e01_res = run_e01_algorithm1b_5trace_verification()

    # 4. P0-1 & P0-2 CPU routing & bucket invariance across all 65 actual_md
    B, n_users, k_hot, k_state, r_gen, d_lora = 64, 160, 64, 64, 8, 32
    buckets = CostHybridCGEngine.BUCKETS
    torch.manual_seed(2026)
    true_adapters = torch.randn((n_users, r_gen, d_lora), dtype=torch.bfloat16)
    tier1a_map = {u: u for u in range(k_hot)}
    tier1a_cache = true_adapters[:k_hot].clone()
    state_lru = LRUCacheMeta(k_state, n_users, prefill_ids=list(range(k_hot, k_hot + k_state)))
    state_pool = true_adapters[k_hot : k_hot + k_state].clone()
    ring_buf_ext = torch.empty((B + max(buckets), r_gen, d_lora), dtype=torch.bfloat16)

    rng = np.random.default_rng(12345)
    max_abs_diff_all = 0.0
    for actual_md in range(0, B + 1):
        n_hits = B - actual_md
        hit_uids = rng.choice(k_hot, size=n_hits, replace=True).tolist() if n_hits > 0 else []
        miss_uids = rng.choice(np.arange(k_hot, n_users), size=actual_md, replace=True).tolist() if actual_md > 0 else []
        combined = hit_uids + miss_uids
        batch_uids = [combined[int(i)] for i in rng.permutation(B)]
        b_md = bucket_map(actual_md, buckets)
        routing = build_batch_routing(batch_uids, tier1a_map, state_lru, b_md)
        for uid, slot in routing["h2d_misses"]:
            state_pool[slot].copy_(true_adapters[uid])
        torch.index_select(tier1a_cache, 0, torch.tensor(routing["hit_slots_full"]), out=ring_buf_ext[:B])
        if b_md > 0:
            dec_pad = torch.index_select(state_pool, 0, torch.tensor(routing["dec_slots_padded"]))
            ring_buf_ext.index_copy_(0, torch.tensor(routing["miss_dst_rows_padded"]), dec_pad)
        diff = (ring_buf_ext[:B].float() - true_adapters[torch.tensor(batch_uids)].float()).abs().max().item()
        max_abs_diff_all = max(max_abs_diff_all, diff)
        assert diff == 0.0

    print(
        f"[CPU Unit Tests] D02(T*={res_ab['oracle']['avg_ms']}, RegretA=0.00%, RegretB={res_ab['policies']['B']['regret_pct']:.2f}%) | "
        f"D09(ranked_tail_promoted={bi_meta['n_tail_promoted_above_core']}) | "
        f"E01(5 traces + {e01_res['deterministic_replay_events_matched']} det events) | "
        f"65 actual_md max_diff={max_abs_diff_all:.2e} -> PASS",
        flush=True,
    )
    return {
        "passed": True,
        "d02_unified_regret_unit_test": {
            "passed": True,
            "order_AB": res_ab,
            "order_BA": res_ba,
            "order_invariant": res_ab["policies"] == res_ba["policies"],
        },
        "d09_bimodal_ranking_check": bi_meta,
        "e01_algorithm1b_5trace_verification": e01_res,
        "routing_65_mds_max_abs_diff": max_abs_diff_all,
    }


# ============================================================================
# A05 & E05: Real H100 9 MiB Version-Tagged GPU Cache Invalidation & Stale-Promotion Race Test
# ============================================================================
@torch.inference_mode()
def run_a05_e05_versioned_cache_race_test(
    spec: ModelSpec,
    head: StandaloneHyperLoRAHead,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """
    A05 & E05: Real H100 9 MiB private LoRA rows keyed by (uid, version).
    Tests v1 -> v2 update -> delayed stale v1 promotion rejected -> v2 exact serve -> v3 delete.
    """
    print("\n" + "=" * 82, flush=True)
    print("A05 & E05: Real H100 9 MiB Version-Tagged Cache Invalidation & Stale-Promotion Race", flush=True)
    print("=" * 82, flush=True)

    layer_map_list = [l * spec.encoder_layers // spec.n_layers for l in range(spec.n_layers)]
    k_hot = 8
    uid = 7

    # Deterministic (uid, version)-keyed packed states
    def make_state(u: int, ver: int) -> Tensor:
        g = torch.Generator(device="cpu").manual_seed(100000 + u * 100 + ver)
        return torch.randn((1, spec.encoder_layers, spec.r_gen, spec.d_latent), generator=g, dtype=torch.float32) * 0.1

    st_v1 = make_state(uid, 1).to(device)
    st_v2 = make_state(uid, 2).to(device)
    ref_v1 = decode_unscaled_gen_lora(head, st_v1, layer_map_list, dtype)[0]  # (36, 8, 16384) = 9.0 MiB
    ref_v2 = decode_unscaled_gen_lora(head, st_v2, layer_map_list, dtype)[0]
    assert ref_v1.nbytes == spec.gen_lora_bytes_bf16 == 9_437_184
    assert (ref_v1.float() - ref_v2.float()).abs().max().item() > 1e-3

    # Live GPU Tier-1A (k_hot x 9 MiB) + version metadata
    tier1a_gpu = torch.zeros((k_hot, spec.n_layers, spec.r_gen, spec.d_lora), device=device, dtype=dtype)
    version_table: dict[int, int] = {uid: 1}  # -1 = deleted tombstone
    tier1a_entry: dict[int, tuple[int, int]] = {}  # uid -> (slot, version)
    state_store: dict[int, tuple[Tensor, int]] = {uid: (st_v1, 1)}

    def try_commit_promotion(u: int, promo_ver: int, slot: int, mat_9m: Tensor) -> bool:
        cur_ver = version_table.get(u, -1)
        if cur_ver != promo_ver or cur_ver < 0:
            return False  # Reject stale promotion!
        tier1a_gpu[slot].copy_(mat_9m)
        tier1a_entry[u] = (slot, promo_ver)
        return True

    def update_tenant(u: int, new_ver: int, new_state: Tensor) -> None:
        version_table[u] = new_ver
        tier1a_entry.pop(u, None)  # Immediate invalidation
        state_store[u] = (new_state, new_ver)

    def delete_tenant(u: int) -> None:
        version_table[u] = -1  # Tombstone
        tier1a_entry.pop(u, None)
        state_store.pop(u, None)

    def serve_tenant(u: int) -> tuple[str, Tensor | None]:
        cur_ver = version_table.get(u, -1)
        if cur_ver < 0:
            return "DELETED", None
        ent = tier1a_entry.get(u)
        if ent is not None and ent[1] == cur_ver:
            return "TIER1A_HIT", tier1a_gpu[ent[0]]
        st, st_ver = state_store[u]
        assert st_ver == cur_ver
        mat = decode_unscaled_gen_lora(head, st, layer_map_list, dtype)[0]
        return "DECODE_MISS", mat

    stale_reads = 0
    nan_inf_count = 0

    # Step 1: Promote & serve v1
    ok_v1 = try_commit_promotion(uid, 1, 0, ref_v1)
    assert ok_v1
    src1, out1 = serve_tenant(uid)
    assert src1 == "TIER1A_HIT"
    diff_v1 = (out1.float() - ref_v1.float()).abs().max().item()
    nan_inf_count += int(not torch.isfinite(out1).all().item())

    # Step 2: Start async v1 promotion (captured at promo_ver=1), DELAY commit until AFTER v2 commits
    delayed_promo_ver = 1
    delayed_promo_tensor = ref_v1.clone()

    # Step 3: Commit v2 update (invalidates v1 in Tier-1A)
    update_tenant(uid, 2, st_v2)
    assert uid not in tier1a_entry

    # Step 4: Delayed v1 promotion attempts to commit -> MUST BE REJECTED!
    stale_promo_accepted = try_commit_promotion(uid, delayed_promo_ver, 0, delayed_promo_tensor)
    stale_promotion_rejected = not stale_promo_accepted
    assert stale_promotion_rejected and (uid not in tier1a_entry)

    # Step 5: Serve v2 (misses Tier-1A, decodes v2), then promote v2 and serve from Tier-1A
    src2_miss, out2_miss = serve_tenant(uid)
    assert src2_miss == "DECODE_MISS"
    diff_v2_miss = (out2_miss.float() - ref_v2.float()).abs().max().item()
    if diff_v2_miss > 0.0:
        stale_reads += 1
    nan_inf_count += int(not torch.isfinite(out2_miss).all().item())

    ok_v2 = try_commit_promotion(uid, 2, 0, out2_miss)
    assert ok_v2
    src2_hit, out2_hit = serve_tenant(uid)
    assert src2_hit == "TIER1A_HIT"
    diff_v2_hit = (out2_hit.float() - ref_v2.float()).abs().max().item()
    if diff_v2_hit > 0.0:
        stale_reads += 1
    nan_inf_count += int(not torch.isfinite(out2_hit).all().item())

    # Step 6: Delete tenant (v3 tombstone) -> invalidates Tier-1A & Tier-1B, rejects stale v2 promotion
    delete_tenant(uid)
    post_delete_promo_rejected = not try_commit_promotion(uid, 2, 0, ref_v2)
    src3, out3 = serve_tenant(uid)
    assert src3 == "DELETED" and out3 is None and post_delete_promo_rejected

    del tier1a_gpu, st_v1, st_v2, ref_v1, ref_v2, delayed_promo_tensor, out2_miss
    gc.collect()
    torch.cuda.empty_cache()

    passed = (
        stale_promotion_rejected
        and post_delete_promo_rejected
        and diff_v1 == 0.0
        and diff_v2_miss == 0.0
        and diff_v2_hit == 0.0
        and stale_reads == 0
        and nan_inf_count == 0
    )
    print(
        f"  [A05/E05] 9 MiB bytes={spec.gen_lora_bytes_bf16} | stale_v1_rejected={stale_promotion_rejected} | "
        f"diff_v1={diff_v1:.2e} diff_v2_miss={diff_v2_miss:.2e} diff_v2_hit={diff_v2_hit:.2e} | "
        f"delete_rejected={post_delete_promo_rejected} stale_reads={stale_reads} nan_inf={nan_inf_count} -> PASS",
        flush=True,
    )
    assert passed
    return {
        "passed": passed,
        "adapter_row_bytes": spec.gen_lora_bytes_bf16,
        "stale_promotion_rejected": stale_promotion_rejected,
        "post_delete_promotion_rejected": post_delete_promo_rejected,
        "max_abs_diff_v1": diff_v1,
        "max_abs_diff_v2_decode": diff_v2_miss,
        "max_abs_diff_v2_tier1a_hit": diff_v2_hit,
        "stale_reads": stale_reads,
        "nan_inf_count": nan_inf_count,
    }


# ============================================================================
# D10: Full GPU Memory Budget & Peak Allocation Breakdown on H100
# ============================================================================
@torch.inference_mode()
def run_d10_memory_breakdown(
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
    print("\n" + "=" * 82, flush=True)
    print("D10: Full GPU Memory Budget & Live Peak Allocation Breakdown on H100", flush=True)
    print("=" * 82, flush=True)

    mib = 1024.0 ** 2
    B = 64
    m_base_bytes = sum(p.numel() * p.element_size() for p in backbone.parameters())
    m_hyper_bytes = sum(p.numel() * p.element_size() for p in head.parameters())
    m_kv_bytes = sum(t.nbytes for t in k_caches) + sum(t.nbytes for t in v_caches)

    batch_sample = list(range(B))
    modes_spec = [
        ("LRU-18M (4.0 GiB)", "lru18", 4.0, 0),
        ("Dedup-9M (4.0 GiB)", "dedup9", 4.0, 0),
        ("StateOnly (4.0 GiB)", "state", 4.0, 0),
        ("Mixed k=320 (4.0 GiB)", "mixed", 4.0, 320),
        ("Mixed k=128 (1.5 GiB)", "mixed", 1.5, 128),
    ]
    results = []
    for label, kind, budget_gb, k_hot in modes_spec:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline_alloc = torch.cuda.memory_allocated(device)

        if kind == "lru18":
            eng = MaterializedLRUCGEngine(spec, backbone, device, dtype, B, 10_000, budget_gb, x, k_caches, v_caches, kv_len)
        elif kind == "dedup9":
            eng = MaterializedDedupCGEngine(spec, backbone, head, device, dtype, B, 10_000, budget_gb, x, k_caches, v_caches, kv_len)
        elif kind == "state":
            eng = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, 10_000, budget_gb, x, k_caches, v_caches, kv_len)
        else:
            eng = CostHybridCGEngine(spec, backbone, head, device, dtype, B, 10_000, budget_gb, k_hot, x, k_caches, v_caches, kv_len)

        eng.step_timed(batch_sample)
        torch.cuda.synchronize(device)
        post_alloc = torch.cuda.memory_allocated(device)
        peak_alloc = torch.cuda.max_memory_allocated(device)
        comps = eng.memory_components_bytes()
        eng.release()
        del eng
        gc.collect()
        torch.cuda.empty_cache()

        row = {
            "mode": label,
            "cache_budget_gib": budget_gb,
            "m_base_mib": round(m_base_bytes / mib, 2),
            "m_kv_mib": round(m_kv_bytes / mib, 2),
            "m_hyper_decoder_mib": round(m_hyper_bytes / mib, 2),
            "m_shared_prior_mib": round(comps["m_shared_prior"] / mib, 2),
            "m_ring_buf_mib": round(comps["m_ring_buf"] / mib, 2),
            "m_workspace_mib": round(comps["m_workspace"] / mib, 2),
            "m_cache_tier1a_mib": round(comps["m_cache_tier1a"] / mib, 2),
            "m_cache_tier1b_mib": round(comps["m_cache_tier1b"] / mib, 2),
            "m_engine_delta_mib": round((post_alloc - baseline_alloc) / mib, 2),
            "m_total_allocated_mib": round(post_alloc / mib, 2),
            "m_total_peak_mib": round(peak_alloc / mib, 2),
            "m_total_peak_gib": round(peak_alloc / (1024.0 ** 3), 3),
        }
        results.append(row)
        print(
            f"  [{label:<22}] Base={row['m_base_mib']:.0f} KV={row['m_kv_mib']:.0f} "
            f"Hyper={row['m_hyper_decoder_mib']:.0f} Sh={row['m_shared_prior_mib']:.1f} "
            f"Ring={row['m_ring_buf_mib']:.1f} WS={row['m_workspace_mib']:.1f} "
            f"1A={row['m_cache_tier1a_mib']:.0f} 1B={row['m_cache_tier1b_mib']:.0f} | "
            f"Peak={row['m_total_peak_gib']:.3f} GiB",
            flush=True,
        )

    return {
        "base_components_mib": {
            "m_base_mib": round(m_base_bytes / mib, 2),
            "m_kv_mib": round(m_kv_bytes / mib, 2),
            "m_hyper_decoder_mib": round(m_hyper_bytes / mib, 2),
        },
        "modes": results,
    }


# ============================================================================
# Exp 7A-v4: Disentangled Partial-Decode Curves + Calibration
# ============================================================================
@torch.inference_mode()
def run_exp7a_v4(
    spec: ModelSpec,
    backbone: Qwen3Backbone,
    head: StandaloneHyperLoRAHead,
    device: torch.device,
    dtype: torch.dtype,
    x: Tensor,
    k_caches: list[Tensor],
    v_caches: list[Tensor],
    kv_len: int,
    warmup: int,
    measured: int,
) -> dict[str, Any]:
    print("\n" + "=" * 82, flush=True)
    print("EXP 7A-v4: Disentangled Partial-Decode Curves g_mixed(M_d) vs g_state(64)", flush=True)
    print("=" * 82, flush=True)

    B = 64
    md_list = [0, 8, 16, 32, 64]

    eng_base = BaseQwen3CGEngine(spec, backbone, device, dtype, x, k_caches, v_caches, kv_len)
    base_ref = eng_base.benchmark(warmup, measured)
    eng_base.release()
    del eng_base
    gc.collect()
    torch.cuda.empty_cache()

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

    # Calibrate H2D state, H2D 9M, Dedup-9M compute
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

    del tier1a_cache, state_pool, ring_buf_ext, decode_buf_pool, bias_A, bias_B, head_w, scaler_ab
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"  [Calibrated] Base={base_ref['avg_ms']:.3f}ms | T_0={t0:.3f}ms | T_dedup_cmp={t_dedup_compute_ms:.3f}ms | "
        f"g_state(64)={g_state_64:.3f}ms | g_mixed(64)={g_mixed_64:.3f}ms | "
        f"t_h2d_st={t_h2d_state_ms:.5f}ms | t_h2d_9m={t_h2d_9m_ms:.5f}ms",
        flush=True,
    )
    return {
        "batch_size": B,
        "kv_len": kv_len,
        "base_qwen3_cg": base_ref,
        "t_md0_ms": round(t0, 4),
        "t_mixed_64_ms": round(t_mixed_64, 4),
        "g_mixed_64_ms": round(g_mixed_64, 4),
        "t_state_64_ms": round(t_state_64, 4),
        "g_state_64_ms": round(g_state_64, 4),
        "calibration": {
            "t_dedup_compute_ms": round(t_dedup_compute_ms, 4),
            "t_h2d_state_ms": round(t_h2d_state_ms, 5),
            "t_h2d_9m_ms": round(t_h2d_9m_ms, 5),
        },
        "curve_mixed": curve_mixed,
        "state_only_64": state_only_64,
    }


# ============================================================================
# Benchmark Helpers (GPU + Wall Clock)
# ============================================================================
@torch.inference_mode()
def run_standard_engine(
    engine: Any,
    engine_name: str,
    bytes_per_miss: int,
    batches: list[list[int]],
    warmup: int,
) -> dict[str, Any]:
    B = len(batches[0])
    for i in range(warmup):
        engine.step_timed(batches[i])
    tot_t, wall_t, h2d_t, cmp_t = [], [], [], []
    hits_sum, reqs_sum, xfer_sum = 0, 0, 0
    for i in range(warmup, len(batches)):
        _, hits, n_miss, h2d_ms, cmp_ms, total_ms, wall_ms = engine.step_timed(batches[i])
        tot_t.append(total_ms)
        wall_t.append(wall_ms)
        h2d_t.append(h2d_ms)
        cmp_t.append(cmp_ms)
        hits_sum += hits
        reqs_sum += B
        xfer_sum += n_miss
    arr_tot = np.array(tot_t, dtype=np.float64)
    avg_ms = float(np.mean(arr_tot))
    return {
        "engine": engine_name,
        "cache_capacity_users": engine.cap,
        "cache_hit_rate_pct": round(100.0 * hits_sum / max(1, reqs_sum), 2),
        "avg_ms": round(avg_ms, 3),
        "avg_wall_ms": round(float(np.mean(wall_t)), 3),
        "p50_ms": round(float(np.percentile(arr_tot, 50)), 3),
        "p99_ms": round(float(np.percentile(arr_tot, 99)), 3),
        "avg_compute_ms": round(float(np.mean(cmp_t)), 3),
        "avg_h2d_ms": round(float(np.mean(h2d_t)), 3),
        "throughput_rps": round((B * 1000.0) / avg_ms, 1),
        "avg_h2d_mib": round((xfer_sum / len(tot_t)) * bytes_per_miss / (1024**2), 3),
    }


@torch.inference_mode()
def run_costhybrid_engine(
    engine: CostHybridCGEngine,
    bytes_per_miss: int,
    batches: list[list[int]],
    warmup: int,
) -> dict[str, Any]:
    B = len(batches[0])
    for i in range(warmup):
        engine.step_timed(batches[i])
    tot_t, wall_t, h2d_t, cmp_t = [], [], [], []
    t1a_hits_sum, st_hits_sum, h2d_miss_sum = 0, 0, 0
    actual_mds, bucket_mds = [], []
    reqs_sum = 0
    for i in range(warmup, len(batches)):
        res = engine.step_timed(batches[i])
        tot_t.append(res["total_ms"])
        wall_t.append(res["wall_ms"])
        h2d_t.append(res["h2d_ms"])
        cmp_t.append(res["compute_ms"])
        t1a_hits_sum += res["tier1a_hits"]
        st_hits_sum += res["state_hits"]
        h2d_miss_sum += res["h2d_misses"]
        actual_mds.append(res["actual_md"])
        bucket_mds.append(res["bucket_md"])
        reqs_sum += B
    arr_tot = np.array(tot_t, dtype=np.float64)
    avg_ms = float(np.mean(arr_tot))
    return {
        "engine": "CostHybrid-CG",
        "k_hot": engine.k_hot,
        "k_state": engine.k_state,
        "tier1a_hit_rate_pct": round(100.0 * t1a_hits_sum / max(1, reqs_sum), 2),
        "total_hbm_hit_rate_pct": round(100.0 * (t1a_hits_sum + st_hits_sum) / max(1, reqs_sum), 2),
        "avg_actual_md": round(float(np.mean(actual_mds)), 2),
        "avg_bucket_md": round(float(np.mean(bucket_mds)), 2),
        "avg_ms": round(avg_ms, 3),
        "avg_wall_ms": round(float(np.mean(wall_t)), 3),
        "p50_ms": round(float(np.percentile(arr_tot, 50)), 3),
        "p99_ms": round(float(np.percentile(arr_tot, 99)), 3),
        "avg_compute_ms": round(float(np.mean(cmp_t)), 3),
        "avg_h2d_ms": round(float(np.mean(h2d_t)), 3),
        "throughput_rps": round((B * 1000.0) / avg_ms, 1),
        "avg_h2d_mib": round((h2d_miss_sum / len(tot_t)) * bytes_per_miss / (1024**2), 3),
    }


# ============================================================================
# Exp 7B-v4: Unified Capacity Sweeps + 4-Way Ablation + Online Shuffled-UID (D01-D04, D08, D09, E06)
# ============================================================================
@torch.inference_mode()
def evaluate_unified_workload(
    workload_idx: int,
    name: str,
    probs: np.ndarray,
    budget_gb: float,
    k_grid_mixed: list[int],
    spec: ModelSpec,
    backbone: Qwen3Backbone,
    head: StandaloneHyperLoRAHead,
    device: torch.device,
    dtype: torch.dtype,
    x: Tensor,
    k_caches: list[Tensor],
    v_caches: list[Tensor],
    kv_len: int,
    exp7a: dict[str, Any],
    warmup: int,
    measured: int,
    seed: int = 42,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    B = 64
    n_users = len(probs)
    batches = generate_batches_from_probs(probs, B, warmup + measured, seed=seed)

    t0_ms = exp7a["t_md0_ms"]
    g_mixed_curve = {r["m_d"]: r["g_mixed_ms"] for r in exp7a["curve_mixed"]}
    g_state_64_ms = exp7a["g_state_64_ms"]
    cal = exp7a["calibration"]

    # Run all 5 policies under IDENTICAL calibrated constants & probs
    variants = ["V0", "V1", "V2", "V3", "EndpointSelector"]
    opt_decisions = {
        v: optimize_controlled(
            v, probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
            cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"],
            batch_size=B,
        )
        for v in variants
    }
    k_max_dedup = opt_decisions["V3"]["k_max_dedup"]

    # Build locked unified candidate pool K_unified = endpoints + sweep grid + all policy selections
    cand_set: set[tuple[str, int]] = {("state_only", 0), ("dedup_9m", k_max_dedup)}
    for k in k_grid_mixed:
        if k > 0:
            cand_set.add(("mixed", k))
    policy_choices: dict[str, tuple[str, int]] = {}
    for v, dec in opt_decisions.items():
        key = (dec["selected_plan"], dec["selected_k"])
        cand_set.add(key)
        policy_choices[v] = key

    # E06: Rotate evaluation order across workloads deterministically
    ordered_cands = sorted(cand_set, key=lambda item: (0 if item[0] == "state_only" else (2 if item[0] == "dedup_9m" else 1), item[1]))
    rot = workload_idx % len(ordered_cands)
    eval_order = ordered_cands[rot:] + ordered_cands[:rot]

    measured_details: dict[tuple[str, int], dict[str, Any]] = {}
    locked_pool_ms: dict[tuple[str, int], float] = {}

    for plan, k_val in eval_order:
        if plan == "state_only":
            eng = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
            r = run_standard_engine(eng, "StateOnly-CG", spec.packed_state_bytes_fp32, batches, warmup)
        elif plan == "dedup_9m":
            eng = MaterializedDedupCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
            r = run_standard_engine(eng, "Materialized-Dedup-CG (9M)", spec.gen_lora_bytes_bf16, batches, warmup)
        else:
            eng = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, k_val, x, k_caches, v_caches, kv_len)
            r = run_costhybrid_engine(eng, spec.packed_state_bytes_fp32, batches, warmup)
        eng.release()
        del eng
        gc.collect()
        torch.cuda.empty_cache()

        measured_details[(plan, k_val)] = r
        locked_pool_ms[(plan, k_val)] = r["avg_ms"]

    # Also measure LRU-18M as reference baseline
    eng_18m = MaterializedLRUCGEngine(spec, backbone, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
    res_18m = run_standard_engine(eng_18m, "Materialized-LRU-CG (18M)", spec.full_lora_bytes_bf16, batches, warmup)
    eng_18m.release()
    del eng_18m
    gc.collect()
    torch.cuda.empty_cache()

    # D02: Compute unified regrets from locked_pool_ms
    unified = compute_unified_regrets(locked_pool_ms, policy_choices)

    sweep_table = []
    for plan, k_val in ordered_cands:
        d = measured_details[(plan, k_val)]
        sweep_table.append({
            "plan": plan,
            "k_hot": k_val,
            "avg_ms": d["avg_ms"],
            "avg_wall_ms": d["avg_wall_ms"],
            "avg_compute_ms": d["avg_compute_ms"],
            "avg_h2d_ms": d["avg_h2d_ms"],
            "p99_ms": d["p99_ms"],
            "hit_rate_pct": d.get("tier1a_hit_rate_pct", d.get("cache_hit_rate_pct")),
            "total_hbm_hit_rate_pct": d.get("total_hbm_hit_rate_pct", d.get("cache_hit_rate_pct")),
        })

    ablation_summary = {}
    for v in variants:
        pinfo = unified["policies"][v]
        ablation_summary[v] = {
            "selected_plan": pinfo["plan"],
            "selected_k": pinfo["k_selected"],
            "predicted_ms": opt_decisions[v]["predicted_ms"],
            "avg_ms": pinfo["avg_ms"],
            "regret_pct": pinfo["regret_pct"],
            "plan_costs_ms": opt_decisions[v]["plan_costs_ms"],
        }

    orc = unified["oracle"]
    print(
        f"  [{name:<25} M={budget_gb:.1f}G] Oracle={orc['plan']}(k={orc['k_star']})={orc['avg_ms']:.3f}ms | "
        f"V0={ablation_summary['V0']['regret_pct']:.2f}% "
        f"V1={ablation_summary['V1']['regret_pct']:.2f}% "
        f"V2={ablation_summary['V2']['regret_pct']:.2f}% "
        f"V3={ablation_summary['V3']['regret_pct']:.2f}%({ablation_summary['V3']['selected_plan']},k={ablation_summary['V3']['selected_k']}) "
        f"Endpt={ablation_summary['EndpointSelector']['regret_pct']:.2f}% | "
        f"LRU18={res_18m['avg_ms']:.2f}ms",
        flush=True,
    )

    out = {
        "workload": name,
        "n_users": n_users,
        "cache_budget_gb": budget_gb,
        "eval_order": [f"{p}:{k}" for p, k in eval_order],
        "lru_18m": res_18m,
        "oracle_unified": orc,
        "k_unified_size": unified["k_unified_size"],
        "sweep_points": sweep_table,
        "ablation_5way": ablation_summary,
    }
    if extra_meta:
        out.update(extra_meta)
    return out


@torch.inference_mode()
def run_d08_online_shuffled_uid_test(
    workloads_d08: list[tuple[str, np.ndarray, float]],
    known_results_by_name: dict[str, dict[str, Any]],
    spec: ModelSpec,
    backbone: Qwen3Backbone,
    head: StandaloneHyperLoRAHead,
    device: torch.device,
    dtype: torch.dtype,
    x: Tensor,
    k_caches: list[Tensor],
    v_caches: list[Tensor],
    kv_len: int,
    exp7a: dict[str, Any],
    warmup: int,
    measured: int,
) -> list[dict[str, Any]]:
    print("\n" + "=" * 82, flush=True)
    print("D08: Online History-Window Estimator with Shuffled UIDs (Disjoint 200-Batch Warmup)", flush=True)
    print("=" * 82, flush=True)

    B = 64
    t0_ms = exp7a["t_md0_ms"]
    g_mixed_curve = {r["m_d"]: r["g_mixed_ms"] for r in exp7a["curve_mixed"]}
    g_state_64_ms = exp7a["g_state_64_ms"]
    cal = exp7a["calibration"]

    results = []
    for idx, (wname, true_probs, budget_gb) in enumerate(workloads_d08):
        n_users = len(true_probs)
        rng_perm = np.random.default_rng(1337 + idx)
        perm = rng_perm.permutation(n_users)  # true_rank -> physical_uid

        # Disjoint 200-batch warmup window (seed 1000+idx)
        warmup_ranks = generate_batches_from_probs(true_probs, B, 200, seed=1000 + idx)
        warmup_phys = [[int(perm[r]) for r in b] for b in warmup_ranks]

        # Disjoint test trace (same seed=42 as known-distribution evaluation, mapped to physical UIDs)
        test_ranks = generate_batches_from_probs(true_probs, B, warmup + measured, seed=42)
        test_phys = [[int(perm[r]) for r in b] for b in test_ranks]

        # Estimate distribution + physical UID ranking ONLY from warmup_phys
        est_probs, est_ranked_uids, est_meta = estimate_online_distribution_good_turing(warmup_phys, n_users)

        # Run V3 online planner on estimated distribution
        opt_online = optimize_controlled(
            "V3", est_probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
            cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"],
            batch_size=B,
        )
        plan = opt_online["selected_plan"]
        k_sel = opt_online["selected_k"]

        # Evaluate online-planned engine prefilled ONLY with est_ranked_uids on test_phys
        if plan == "state_only":
            eng = StateOnlyCGEngine(
                spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len,
                prefill_ids=est_ranked_uids,
            )
            res_on = run_standard_engine(eng, "StateOnly-CG (Online)", spec.packed_state_bytes_fp32, test_phys, warmup)
        elif plan == "dedup_9m":
            eng = MaterializedDedupCGEngine(
                spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len,
                prefill_ids=est_ranked_uids,
            )
            res_on = run_standard_engine(eng, "Dedup-9M (Online)", spec.gen_lora_bytes_bf16, test_phys, warmup)
        else:
            eng = CostHybridCGEngine(
                spec, backbone, head, device, dtype, B, n_users, budget_gb, k_sel, x, k_caches, v_caches, kv_len,
                initial_hot_ids=est_ranked_uids[:k_sel],
                initial_state_ids=est_ranked_uids[k_sel:],
            )
            res_on = run_costhybrid_engine(eng, spec.packed_state_bytes_fp32, test_phys, warmup)
        eng.release()
        del eng
        gc.collect()
        torch.cuda.empty_cache()

        known_rec = known_results_by_name[wname]
        known_v3 = known_rec["ablation_5way"]["V3"]
        oracle_ms = min(known_rec["oracle_unified"]["avg_ms"], res_on["avg_ms"])
        regret_vs_oracle = 100.0 * (res_on["avg_ms"] - oracle_ms) / oracle_ms
        regret_vs_known_v3 = 100.0 * (res_on["avg_ms"] - known_v3["avg_ms"]) / known_v3["avg_ms"]

        # Top-k overlap between estimated ranking and true top-k physical UIDs
        check_k = max(k_sel, 100)
        true_top = set(int(perm[r]) for r in range(check_k))
        est_top = set(est_ranked_uids[:check_k])
        topk_recall = 100.0 * len(true_top & est_top) / check_k

        entry = {
            "workload": wname,
            "cache_budget_gb": budget_gb,
            "estimator_meta": est_meta,
            "topk_checked": check_k,
            "topk_id_recall_pct": round(topk_recall, 2),
            "online_v3": {
                "selected_plan": plan,
                "selected_k": k_sel,
                "predicted_ms": opt_online["predicted_ms"],
                "avg_ms": res_on["avg_ms"],
                "avg_wall_ms": res_on["avg_wall_ms"],
                "regret_pct_vs_oracle": round(regret_vs_oracle, 3),
                "diff_pct_vs_known_v3": round(regret_vs_known_v3, 3),
            },
            "known_v3": {
                "selected_plan": known_v3["selected_plan"],
                "selected_k": known_v3["selected_k"],
                "avg_ms": known_v3["avg_ms"],
                "regret_pct": known_v3["regret_pct"],
            },
            "oracle_ms": round(oracle_ms, 3),
        }
        results.append(entry)
        print(
            f"  [D08 {wname:<22}] OnlineV3=({plan},k={k_sel})={res_on['avg_ms']:.3f}ms | "
            f"KnownV3=({known_v3['selected_plan']},k={known_v3['selected_k']})={known_v3['avg_ms']:.3f}ms | "
            f"Oracle={oracle_ms:.3f}ms | RegretVsOracle={regret_vs_oracle:.2f}% | "
            f"Top-{check_k} recall={topk_recall:.1f}%",
            flush=True,
        )
    return results


# ============================================================================
# Exp 7C-v4: Chained End-to-End Dynamic Lifecycle + Outer Wall-Clock Timing (E02, E03, E04)
# ============================================================================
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


@torch.inference_mode()
def run_chained_dynamic_suite(
    suite_name: str,
    probs: np.ndarray,
    budget_gb: float,
    k_mixed: int,
    v3_auto_plan: str,
    v3_auto_k: int,
    shift_step: int,
    swap_k: int,
    swap_offset: int,
    seeds: list[int],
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
    print(f"\n  --- Chained Dynamic Lifecycle: {suite_name} (M={budget_gb}G, V3->({v3_auto_plan},k={v3_auto_k}), k_mixed={k_mixed}) ---", flush=True)
    B = 64
    n_users = len(probs)
    n_batches = 500

    # Instantiate the 3 engines once and reuse across all 3 seeds (resetting metadata cleanly!)
    eng_st = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
    eng_9m = MaterializedDedupCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
    eng_hyb = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, k_mixed, x, k_caches, v_caches, kv_len)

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

        # Warmup GPU graphs before measuring
        for _ in range(5):
            eng_st.step_timed(batches[0])
            eng_9m.step_timed(batches[0])
            eng_hyb.step_timed(batches[0])

        # 1. StateOnly
        eng_st.reset_metadata()
        st_gpu, st_wall = [], []
        for b in batches:
            _, _, _, _, _, g_ms, w_ms = eng_st.step_timed(b)
            st_gpu.append(g_ms)
            st_wall.append(w_ms)

        # 2. Dedup-LRU-Dynamic (9M)
        eng_9m.reset_metadata()
        d9_gpu, d9_wall = [], []
        for b in batches:
            _, _, _, _, _, g_ms, w_ms = eng_9m.step_timed(b)
            d9_gpu.append(g_ms)
            d9_wall.append(w_ms)

        # 3. Fixed-Mixed (static k_mixed)
        eng_hyb.reset_metadata()
        fx_gpu, fx_wall = [], []
        for t, b in enumerate(batches):
            r = eng_hyb.step_timed(b, controller=None, step_idx=t)
            fx_gpu.append(r["total_ms"])
            fx_wall.append(r["wall_ms"])

        # 4. Adaptive-Always (k_mixed + Algorithm 1)
        eng_hyb.reset_metadata()
        ctrl_al = LazyDecayTier1AController(n_users, k_mixed, list(range(k_mixed)), gamma=0.99, hysteresis=1.15, max_promotions_per_step=8)
        al_gpu, al_wall, al_promos = [], [], 0
        for t, b in enumerate(batches):
            r = eng_hyb.step_timed(b, controller=ctrl_al, step_idx=t)
            al_gpu.append(r["total_ms"])
            al_wall.append(r["wall_ms"])
            al_promos += r["promotions"]

        # 5. Adaptive-Gated (k_mixed + Algorithm 1B)
        eng_hyb.reset_metadata()
        ctrl_ga = GatedLazyDecayTier1AController(n_users, k_mixed, list(range(k_mixed)), gamma=0.99)
        ga_gpu, ga_wall, ga_promos, ga_cpu = [], [], 0, []
        for t, b in enumerate(batches):
            r = eng_hyb.step_timed(b, controller=ctrl_ga, step_idx=t)
            ga_gpu.append(r["total_ms"])
            ga_wall.append(r["wall_ms"])
            ga_promos += r["promotions"]
            ga_cpu.append(r["cpu_ctrl_ms"])

        be_ga_gpu, gain_ga_gpu = calc_be(fx_gpu, ga_gpu, shift_step)
        be_ga_wall, gain_ga_wall = calc_be(fx_wall, ga_wall, shift_step)
        be_al_gpu, gain_al_gpu = calc_be(fx_gpu, al_gpu, shift_step)
        be_al_wall, gain_al_wall = calc_be(fx_wall, al_wall, shift_step)

        def win_mean(arr: list[float], s: int, e: int) -> float:
            return round(float(np.mean(arr[s:e])), 3)

        auto_gpu = ga_gpu if v3_auto_plan == "mixed" else (d9_gpu if v3_auto_plan == "dedup_9m" else st_gpu)
        auto_wall = ga_wall if v3_auto_plan == "mixed" else (d9_wall if v3_auto_plan == "dedup_9m" else st_wall)

        sd_rec = {
            "seed": sd,
            "state_only": {
                "full_gpu_ms": win_mean(st_gpu, 0, n_batches),
                "full_wall_ms": win_mean(st_wall, 0, n_batches),
                "pre_gpu_ms": win_mean(st_gpu, 0, shift_step),
                "post_gpu_ms": win_mean(st_gpu, shift_step, n_batches),
            },
            "dedup_lru_dynamic": {
                "full_gpu_ms": win_mean(d9_gpu, 0, n_batches),
                "full_wall_ms": win_mean(d9_wall, 0, n_batches),
                "pre_gpu_ms": win_mean(d9_gpu, 0, shift_step),
                "post_gpu_ms": win_mean(d9_gpu, shift_step, n_batches),
            },
            "fixed_mixed": {
                "full_gpu_ms": win_mean(fx_gpu, 0, n_batches),
                "full_wall_ms": win_mean(fx_wall, 0, n_batches),
                "pre_gpu_ms": win_mean(fx_gpu, 0, shift_step),
                "post_gpu_ms": win_mean(fx_gpu, shift_step, n_batches),
            },
            "adaptive_always": {
                "full_gpu_ms": win_mean(al_gpu, 0, n_batches),
                "full_wall_ms": win_mean(al_wall, 0, n_batches),
                "pre_gpu_ms": win_mean(al_gpu, 0, shift_step),
                "post_gpu_ms": win_mean(al_gpu, shift_step, n_batches),
                "promotions": al_promos,
                "cum_gain_gpu_ms": round(gain_al_gpu, 2),
                "cum_gain_wall_ms": round(gain_al_wall, 2),
                "breakeven_batch_gpu": be_al_gpu,
                "breakeven_batch_wall": be_al_wall,
            },
            "adaptive_gated": {
                "full_gpu_ms": win_mean(ga_gpu, 0, n_batches),
                "full_wall_ms": win_mean(ga_wall, 0, n_batches),
                "pre_gpu_ms": win_mean(ga_gpu, 0, shift_step),
                "post_gpu_ms": win_mean(ga_gpu, shift_step, n_batches),
                "promotions": ga_promos,
                "avg_cpu_ctrl_ms": round(float(np.mean(ga_cpu)), 4),
                "cum_gain_gpu_ms": round(gain_ga_gpu, 2),
                "cum_gain_wall_ms": round(gain_ga_wall, 2),
                "breakeven_batch_gpu": be_ga_gpu,
                "breakeven_batch_wall": be_ga_wall,
            },
            "auto_planned_deltadb": {
                "selected_plan": v3_auto_plan,
                "selected_k": v3_auto_k,
                "full_gpu_ms": win_mean(auto_gpu, 0, n_batches),
                "full_wall_ms": win_mean(auto_wall, 0, n_batches),
                "pre_gpu_ms": win_mean(auto_gpu, 0, shift_step),
                "post_gpu_ms": win_mean(auto_gpu, shift_step, n_batches),
            },
        }
        per_seed.append(sd_rec)
        print(
            f"    seed={sd} | StOnly={sd_rec['state_only']['full_gpu_ms']:.3f}({sd_rec['state_only']['full_wall_ms']:.3f}w) | "
            f"Dedup={sd_rec['dedup_lru_dynamic']['full_gpu_ms']:.3f}({sd_rec['dedup_lru_dynamic']['full_wall_ms']:.3f}w) | "
            f"FixMix={sd_rec['fixed_mixed']['full_gpu_ms']:.3f}({sd_rec['fixed_mixed']['full_wall_ms']:.3f}w) | "
            f"Always={sd_rec['adaptive_always']['full_gpu_ms']:.3f}({sd_rec['adaptive_always']['full_wall_ms']:.3f}w,p={al_promos}) | "
            f"Gated={sd_rec['adaptive_gated']['full_gpu_ms']:.3f}({sd_rec['adaptive_gated']['full_wall_ms']:.3f}w,p={ga_promos}) | "
            f"G_gpu={gain_ga_gpu:+.1f}ms(be={be_ga_gpu}) G_wall={gain_ga_wall:+.1f}ms(be={be_ga_wall})",
            flush=True,
        )

    eng_st.release()
    eng_9m.release()
    eng_hyb.release()
    del eng_st, eng_9m, eng_hyb
    gc.collect()
    torch.cuda.empty_cache()

    def agg(fn) -> dict[str, float]:
        vals = [float(fn(r)) for r in per_seed]
        return {
            "mean": round(float(np.mean(vals)), 3),
            "std_ddof1": round(float(np.std(vals, ddof=1)), 3) if len(vals) > 1 else 0.0,
        }

    summary = {
        "suite": suite_name,
        "cache_budget_gb": budget_gb,
        "v3_auto_plan": v3_auto_plan,
        "v3_auto_k": v3_auto_k,
        "k_mixed": k_mixed,
        "seeds": seeds,
        "agg_3seed_ddof1": {
            "state_only_gpu_ms": agg(lambda r: r["state_only"]["full_gpu_ms"]),
            "state_only_wall_ms": agg(lambda r: r["state_only"]["full_wall_ms"]),
            "dedup_lru_gpu_ms": agg(lambda r: r["dedup_lru_dynamic"]["full_gpu_ms"]),
            "dedup_lru_wall_ms": agg(lambda r: r["dedup_lru_dynamic"]["full_wall_ms"]),
            "fixed_mixed_gpu_ms": agg(lambda r: r["fixed_mixed"]["full_gpu_ms"]),
            "fixed_mixed_wall_ms": agg(lambda r: r["fixed_mixed"]["full_wall_ms"]),
            "adaptive_always_gpu_ms": agg(lambda r: r["adaptive_always"]["full_gpu_ms"]),
            "adaptive_always_wall_ms": agg(lambda r: r["adaptive_always"]["full_wall_ms"]),
            "adaptive_gated_gpu_ms": agg(lambda r: r["adaptive_gated"]["full_gpu_ms"]),
            "adaptive_gated_wall_ms": agg(lambda r: r["adaptive_gated"]["full_wall_ms"]),
            "auto_planned_gpu_ms": agg(lambda r: r["auto_planned_deltadb"]["full_gpu_ms"]),
            "auto_planned_wall_ms": agg(lambda r: r["auto_planned_deltadb"]["full_wall_ms"]),
            "gated_cum_gain_gpu_ms": agg(lambda r: r["adaptive_gated"]["cum_gain_gpu_ms"]),
            "gated_cum_gain_wall_ms": agg(lambda r: r["adaptive_gated"]["cum_gain_wall_ms"]),
            "gated_promotions": agg(lambda r: r["adaptive_gated"]["promotions"]),
            "always_promotions": agg(lambda r: r["adaptive_always"]["promotions"]),
            "breakeven_gpu_per_seed": [r["adaptive_gated"]["breakeven_batch_gpu"] for r in per_seed],
            "breakeven_wall_per_seed": [r["adaptive_gated"]["breakeven_batch_wall"] for r in per_seed],
        },
        "per_seed": per_seed,
    }
    return summary


# ============================================================================
# Main Entrypoint
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--measured", type=int, default=60)
    parser.add_argument("--kv-len", type=int, default=1024)
    parser.add_argument("--out", type=str, default="/tmp/deltadb-work/exp7_v4_unified.json")
    parser.add_argument("--cpu-test", action="store_true")
    args = parser.parse_args()

    cpu_tests = run_cpu_unit_tests()
    if args.cpu_test:
        return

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
    print(f"Device: {gpu_name} | PyTorch: {torch.__version__} | Spec: {spec.name} (Exp 7-v4 Unified)", flush=True)

    torch.manual_seed(42)
    backbone = Qwen3Backbone(spec).to(device=device, dtype=dtype).eval()
    head = build_hyper_head(spec, device=device, dtype=dtype, seed=123)

    # A05 & E05: Real H100 9 MiB Version-Tagged Cache Invalidation & Stale-Promotion Race Test
    a05_e05 = run_a05_e05_versioned_cache_race_test(spec, head, device, dtype)

    x = torch.randn((B, 1, spec.hidden_size), device=device, dtype=dtype) * 0.1
    k_caches = [
        torch.randn((B, spec.n_kv_heads, kv_len + 1, spec.head_dim), device=device, dtype=dtype) * 0.1
        for _ in range(spec.n_layers)
    ]
    v_caches = [
        torch.randn((B, spec.n_kv_heads, kv_len + 1, spec.head_dim), device=device, dtype=dtype) * 0.1
        for _ in range(spec.n_layers)
    ]

    # D10: Full GPU Memory Budget & Peak Allocation Breakdown
    d10_mem = run_d10_memory_breakdown(spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len)

    # Exp 7A-v4: Disentangled Partial-Decode Curve & Calibration
    exp7a = run_exp7a_v4(spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len, args.warmup, args.measured)

    # Exp 7B-v4: All 9 Workloads (Unified Sweeps + 5-Way Controlled Ablation + D09 Ranked Bimodal)
    print("\n" + "=" * 82, flush=True)
    print("EXP 7B-v4: Unified Capacity Sweeps + 4-Way Controlled Optimizer Ablation (All 9 Workloads)", flush=True)
    print("=" * 82, flush=True)

    zipf_specs = [
        ("zipf_10k_a0.8", 10_000, 0.8, 4.0),
        ("zipf_10k_a1.0", 10_000, 1.0, 4.0),
        ("zipf_10k_a1.6", 10_000, 1.6, 4.0),
        ("zipf_100k_a0.8", 100_000, 0.8, 4.0),
        ("zipf_100k_a1.0", 100_000, 1.0, 4.0),
        ("zipf_100k_a1.6", 100_000, 1.6, 4.0),
    ]
    zipf_grid = [0, 64, 192, 320, 442]

    bimodal_specs = [
        ("bimodal_100k_1.5gib", 100_000, 100, 0.75, 1.0, 1.5, [0, 32, 64, 100, 128, 145, 150, 155, 160, 165]),
        ("bimodal_100k_1.0gib", 100_000, 80, 0.80, 1.0, 1.0, [0, 32, 64, 80, 96, 104, 110]),
        ("bimodal_100k_1.0gib_85pct", 100_000, 80, 0.85, 0.8, 1.0, [0, 32, 64, 80, 96, 104, 110]),
    ]

    all_9_results = []
    results_by_name: dict[str, dict[str, Any]] = {}
    probs_by_name: dict[str, np.ndarray] = {}

    w_idx = 0
    for wname, n_u, alpha, b_gb in zipf_specs:
        p = get_zipf_probs(n_u, alpha)
        probs_by_name[wname] = p
        r = evaluate_unified_workload(
            w_idx, wname, p, b_gb, zipf_grid,
            spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len,
            exp7a, args.warmup, args.measured, seed=42, extra_meta={"alpha": alpha},
        )
        all_9_results.append(r)
        results_by_name[wname] = r
        w_idx += 1

    for wname, n_u, n_hot, h_mass, t_alpha, b_gb, b_grid in bimodal_specs:
        p, bi_meta = get_bimodal_probs_ranked(n_u, n_hot, h_mass, t_alpha)
        probs_by_name[wname] = p
        r = evaluate_unified_workload(
            w_idx, wname, p, b_gb, b_grid,
            spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len,
            exp7a, args.warmup, args.measured, seed=42, extra_meta={"bimodal_ranking_meta": bi_meta},
        )
        all_9_results.append(r)
        results_by_name[wname] = r
        w_idx += 1

    # D08: Online History-Window Estimator with Shuffled UIDs on 3 representative workloads
    d08_res = run_d08_online_shuffled_uid_test(
        [
            ("zipf_10k_a1.0", probs_by_name["zipf_10k_a1.0"], 4.0),
            ("zipf_10k_a1.6", probs_by_name["zipf_10k_a1.6"], 4.0),
            ("bimodal_100k_1.5gib", probs_by_name["bimodal_100k_1.5gib"], 1.5),
        ],
        results_by_name, spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len,
        exp7a, args.warmup, args.measured,
    )

    # Exp 7C-v4: Chained End-to-End Dynamic Lifecycle (3 seeds, GPU + Wall-Clock)
    print("\n" + "=" * 82, flush=True)
    print("EXP 7C-v4: Chained End-to-End Dynamic Lifecycle (3 Seeds, GPU + Wall-Clock)", flush=True)
    print("=" * 82, flush=True)

    bi15_v3 = results_by_name["bimodal_100k_1.5gib"]["ablation_5way"]["V3"]
    bi15_k_mixed = bi15_v3["selected_k"] if bi15_v3["selected_plan"] == "mixed" else 128
    dyn_bimodal = run_chained_dynamic_suite(
        "bimodal_100k_1.5gib_shift250",
        probs_by_name["bimodal_100k_1.5gib"],
        1.5,
        k_mixed=bi15_k_mixed,
        v3_auto_plan=bi15_v3["selected_plan"],
        v3_auto_k=bi15_v3["selected_k"],
        shift_step=250,
        swap_k=100,
        swap_offset=50_000,
        seeds=[2026, 2027, 2028],
        spec=spec, backbone=backbone, head=head, device=device, dtype=dtype,
        x=x, k_caches=k_caches, v_caches=v_caches, kv_len=kv_len,
    )

    z16_v3 = results_by_name["zipf_10k_a1.6"]["ablation_5way"]["V3"]
    dyn_zipf16 = run_chained_dynamic_suite(
        "zipf_10k_a1.6_shift250",
        probs_by_name["zipf_10k_a1.6"],
        4.0,
        k_mixed=442,
        v3_auto_plan=z16_v3["selected_plan"],
        v3_auto_k=z16_v3["selected_k"],
        shift_step=250,
        swap_k=500,
        swap_offset=5_000,
        seeds=[2026, 2027, 2028],
        spec=spec, backbone=backbone, head=head, device=device, dtype=dtype,
        x=x, k_caches=k_caches, v_caches=v_caches, kv_len=kv_len,
    )

    payload = {
        "device": gpu_name,
        "pytorch": torch.__version__,
        "wall_clock_sec": round(time.time() - t_start, 2),
        "spec": asdict(spec),
        "cpu_unit_tests": cpu_tests,
        "a05_e05_versioned_cache_race": a05_e05,
        "d10_memory_breakdown": d10_mem,
        "exp7a_v4_calibration": exp7a,
        "exp7b_v4_all9_unified": all_9_results,
        "d08_online_shuffled_uid": d08_res,
        "exp7c_v4_chained_dynamic": {
            "bimodal_100k_1.5gib": dyn_bimodal,
            "zipf_10k_a1.6": dyn_zipf16,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Exp 7-v4 unified results to {args.out} (elapsed={payload['wall_clock_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
