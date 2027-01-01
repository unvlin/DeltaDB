#!/usr/bin/env python3
"""
Exp 7-v5 & Exp 9 (Phase 2 — High-Score GPU Research Breakthroughs on H100 80GB):
1. Part 1 — Fix E02: Exact Capacity Consistency (`assert selected_k == allocated_k == executed_k`)
   on `zipf_10k_a1.6_shift250` at ACTUAL `k=451` (3 seeds: 2026, 2027, 2028), logging
   `selected_k`, `allocated_k`, `executed_k`, `selected_mode`, `executed_mode`,
   `initial_hot_uids_sha256`, and reporting cumulative net gain `G_gpu` and `G_wall`
   relative to BOTH `Fixed-Mixed(451)` AND `StateOnly`.
2. Part 2 — Strong Simple Baseline `ModeAware+Dedup` (`V1+Dedup`) across all 9 workloads
   + Live H100 CUDA-Graph Bucket-Boundary Stress Suite (`E[M_d] in {6..10, 14..18, 30..34}`)
   + Empirical validation of the conditional `2*epsilon` regret bound.
3. Part 3 — Exp 9: Update-Aware Lifecycle Cost Model `G(H) = H*(Delta - C_inv(u)) - C_switch(k)`
   + Live H100 2D Empirical Policy Regime Map (`H` x `u`) on `bimodal_100k_1.5gib` and
   `zipf_10k_a1.6`, hot-vs-tail update comparison, and live H100 end-to-end replay validation
   on 6 representative boundary `(H, u)` cells.

Model: Qwen3-8B (36 layers, GQA 32/8, SwiGLU 4096/12288, BF16), B=64, kv_len=1024, H100 80GB.
100% self-contained.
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
# Model & HyperLoRA Spec (identical to exp7_v4_unified.py)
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
# Helpers: Distributions, LRU, Routing, Optimizer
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
    probs = weights / weights.sum()
    return probs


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
        # Invalidate updated hot adapters so they must be reloaded/re-materialized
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
        """Measure cold-start / shift switch cost C_switch(k): materialize k hot adapters on GPU."""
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

        # Process version-tagged tenant updates BEFORE serving the batch:
        # - Hot Tier-1A tenant update: bump version, H2D updated 352 KiB state, re-materialize 9 MiB adapter in Tier-1A.
        # - Tail Tier-1B tenant update: bump version, H2D updated 352 KiB state (zero Tier-1A invalidation!).
        hot_updates: list[tuple[int, int, int]] = []  # (uid, st_slot, t1a_slot)
        tail_updates: list[tuple[int, int]] = []      # (uid, st_slot)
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
            # Apply updates (state H2D + hot Tier-1A re-materialization)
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
# Controlled Optimizer (V0, V1, V1+Dedup, V2, V3, EndpointSelector)
# ============================================================================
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
    6-Way Controlled Optimizer Ablation under IDENTICAL calibrated constants, probs, and feasibility:
      - V0: Mean-interp g_mixed(E[M_d]), NO g_state(64) mode-split, NO Dedup
      - V1: Mean-interp g_mixed(E[M_d]) + g_state(64) mode-split, NO Dedup
      - V1+Dedup (ModeAware+Dedup): Mean-interp g_mixed(E[M_d]) + g_state(64) mode-split + Dedup
      - V2: Bucketed E[g_mixed(b(M_d))] + g_state(64) mode-split, NO Dedup
      - V3: Full Bucket-Aware E[g_mixed(b(M_d))] + g_state(64) mode-split + Dedup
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

    use_mode_split = variant in ("V1", "V1+Dedup", "V2", "V3", "EndpointSelector")
    use_bucket_pmf = variant in ("V2", "V3")
    allow_dedup = variant in ("V1+Dedup", "V3", "EndpointSelector")
    allow_mixed = variant in ("V0", "V1", "V1+Dedup", "V2", "V3")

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


# ============================================================================
# Live Calibration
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
    print("\n" + "=" * 82, flush=True)
    print("CALIBRATION: Live H100 Disentangled Partial-Decode Curves & Transfer Constants", flush=True)
    print("=" * 82, flush=True)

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

    del tier1a_cache, state_pool, ring_buf_ext, decode_buf_pool, bias_A, bias_B, head_w, scaler_ab
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"  [Calibrated] T_0={t0:.3f}ms | T_dedup_cmp={t_dedup_compute_ms:.3f}ms | "
        f"g_state(64)={g_state_64:.3f}ms | g_mixed(8,16,32,64)="
        f"({curve_mixed[1]['g_mixed_ms']:.3f}, {curve_mixed[2]['g_mixed_ms']:.3f}, "
        f"{curve_mixed[3]['g_mixed_ms']:.3f}, {curve_mixed[4]['g_mixed_ms']:.3f})ms | "
        f"t_h2d_st={t_h2d_state_ms:.5f}ms | t_h2d_9m={t_h2d_9m_ms:.5f}ms",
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
        },
        "curve_mixed": curve_mixed,
        "state_only_64": state_only_64,
    }


# ============================================================================
# PART 1 — Fix E02: Exact Capacity Consistency on zipf_10k_a1.6_shift250 at k=451
# ============================================================================
@torch.inference_mode()
def run_part1_e02_exact_capacity_dynamic(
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
    print("\n" + "=" * 82, flush=True)
    print("PART 1 — FIX E02: Exact Capacity Consistency on zipf_10k_a1.6_shift250 (ACTUAL k=451)", flush=True)
    print("=" * 82, flush=True)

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
    assert plan.selected_mode == "mixed", f"Expected V3 to select mixed, got {plan.selected_mode}"
    print(
        f"  [E02 Plan] selected_mode={plan.selected_mode}, selected_k={plan.selected_k}, "
        f"predicted_ms={plan.predicted_ms:.4f}, initial_hot_uids_sha256={plan.initial_hot_uids_sha256[:16]}...",
        flush=True,
    )

    eng_st = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
    eng_9m = MaterializedDedupCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
    eng_hyb = CostHybridCGEngine(
        spec, backbone, head, device, dtype, B, n_users, budget_gb,
        k_hot=plan.selected_k,
        x=x, k_caches=k_caches, v_caches=v_caches, kv_len=kv_len,
        initial_hot_ids=list(plan.initial_hot_uids),
    )

    # STRICT E02 RUNTIME ASSERTIONS
    executed_k = len(eng_hyb.tier1a_map)
    assert plan.selected_k == eng_hyb.allocated_k == executed_k, (
        f"E02 violation: selected_k={plan.selected_k}, allocated_k={eng_hyb.allocated_k}, executed_k={executed_k}"
    )
    assert plan.selected_mode == eng_hyb.executed_mode, (
        f"E02 mode violation: selected_mode={plan.selected_mode}, executed_mode={eng_hyb.executed_mode}"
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

        # 3. Fixed-Mixed(selected_k)
        eng_hyb.reset_metadata(initial_hot_ids=list(plan.initial_hot_uids))
        assert plan.selected_k == eng_hyb.allocated_k == len(eng_hyb.tier1a_map)
        fx_gpu, fx_wall = [], []
        for t, b in enumerate(batches):
            r = eng_hyb.step_timed(b, controller=None, step_idx=t)
            fx_gpu.append(r["total_ms"])
            fx_wall.append(r["wall_ms"])

        # 4. Adaptive-Always(selected_k)
        eng_hyb.reset_metadata(initial_hot_ids=list(plan.initial_hot_uids))
        assert plan.selected_k == eng_hyb.allocated_k == len(eng_hyb.tier1a_map)
        ctrl_al = LazyDecayTier1AController(
            n_users, plan.selected_k, list(plan.initial_hot_uids),
            gamma=0.99, hysteresis=1.15, max_promotions_per_step=8,
        )
        al_gpu, al_wall, al_promos = [], [], 0
        for t, b in enumerate(batches):
            r = eng_hyb.step_timed(b, controller=ctrl_al, step_idx=t)
            al_gpu.append(r["total_ms"])
            al_wall.append(r["wall_ms"])
            al_promos += r["promotions"]

        # 5. AutoPlanned-DeltaDB(selected_k) = Adaptive-Gated(selected_k)
        eng_hyb.reset_metadata(initial_hot_ids=list(plan.initial_hot_uids))
        assert plan.selected_k == eng_hyb.allocated_k == len(eng_hyb.tier1a_map)
        ctrl_ga = GatedLazyDecayTier1AController(n_users, plan.selected_k, list(plan.initial_hot_uids), gamma=0.99)
        ga_gpu, ga_wall, ga_promos, ga_cpu = [], [], 0, []
        for t, b in enumerate(batches):
            r = eng_hyb.step_timed(b, controller=ctrl_ga, step_idx=t)
            ga_gpu.append(r["total_ms"])
            ga_wall.append(r["wall_ms"])
            ga_promos += r["promotions"]
            ga_cpu.append(r["cpu_ctrl_ms"])
        assert len(eng_hyb.tier1a_map) == plan.selected_k

        be_vs_fx_gpu, gain_vs_fx_gpu = calc_be(fx_gpu, ga_gpu, shift_step)
        be_vs_fx_wall, gain_vs_fx_wall = calc_be(fx_wall, ga_wall, shift_step)
        be_vs_st_gpu, gain_vs_st_gpu = calc_be(st_gpu, ga_gpu, 0)
        be_vs_st_wall, gain_vs_st_wall = calc_be(st_wall, ga_wall, 0)

        def win_mean(arr: list[float], s: int, e: int) -> float:
            return round(float(np.mean(arr[s:e])), 3)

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
                "executed_k": plan.selected_k,
                "full_gpu_ms": win_mean(fx_gpu, 0, n_batches),
                "full_wall_ms": win_mean(fx_wall, 0, n_batches),
                "pre_gpu_ms": win_mean(fx_gpu, 0, shift_step),
                "post_gpu_ms": win_mean(fx_gpu, shift_step, n_batches),
            },
            "adaptive_always": {
                "executed_k": plan.selected_k,
                "full_gpu_ms": win_mean(al_gpu, 0, n_batches),
                "full_wall_ms": win_mean(al_wall, 0, n_batches),
                "pre_gpu_ms": win_mean(al_gpu, 0, shift_step),
                "post_gpu_ms": win_mean(al_gpu, shift_step, n_batches),
                "promotions": al_promos,
            },
            "auto_planned_deltadb": {
                "selected_mode": plan.selected_mode,
                "executed_mode": eng_hyb.executed_mode,
                "selected_k": plan.selected_k,
                "allocated_k": eng_hyb.allocated_k,
                "executed_k": len(eng_hyb.tier1a_map),
                "full_gpu_ms": win_mean(ga_gpu, 0, n_batches),
                "full_wall_ms": win_mean(ga_wall, 0, n_batches),
                "pre_gpu_ms": win_mean(ga_gpu, 0, shift_step),
                "post_gpu_ms": win_mean(ga_gpu, shift_step, n_batches),
                "promotions": ga_promos,
                "avg_cpu_ctrl_ms": round(float(np.mean(ga_cpu)), 4),
                "cum_gain_vs_fixed_gpu_ms": round(gain_vs_fx_gpu, 2),
                "cum_gain_vs_fixed_wall_ms": round(gain_vs_fx_wall, 2),
                "breakeven_vs_fixed_gpu": be_vs_fx_gpu,
                "breakeven_vs_fixed_wall": be_vs_fx_wall,
                "cum_gain_vs_state_gpu_ms": round(gain_vs_st_gpu, 2),
                "cum_gain_vs_state_wall_ms": round(gain_vs_st_wall, 2),
                "breakeven_vs_state_gpu": be_vs_st_gpu,
                "breakeven_vs_state_wall": be_vs_st_wall,
            },
        }
        per_seed.append(sd_rec)
        print(
            f"  seed={sd} (k={plan.selected_k}) | StOnly={sd_rec['state_only']['full_gpu_ms']:.3f}({sd_rec['state_only']['full_wall_ms']:.3f}w) | "
            f"Dedup={sd_rec['dedup_lru_dynamic']['full_gpu_ms']:.3f} | "
            f"FixMix={sd_rec['fixed_mixed']['full_gpu_ms']:.3f}({sd_rec['fixed_mixed']['full_wall_ms']:.3f}w) | "
            f"Always={sd_rec['adaptive_always']['full_gpu_ms']:.3f}(p={al_promos}) | "
            f"AutoDeltaDB={sd_rec['auto_planned_deltadb']['full_gpu_ms']:.3f}({sd_rec['auto_planned_deltadb']['full_wall_ms']:.3f}w,p={ga_promos}) | "
            f"G_wall(vsFix)={gain_vs_fx_wall:+.1f}ms(be={be_vs_fx_wall}) G_wall(vsSt)={gain_vs_st_wall:+.1f}ms",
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

    return {
        "suite": "zipf_10k_a1.6_shift250",
        "cache_budget_gb": budget_gb,
        "e02_consistency_verified": True,
        "selected_mode": plan.selected_mode,
        "executed_mode": "mixed",
        "selected_k": plan.selected_k,
        "allocated_k": plan.selected_k,
        "executed_k": plan.selected_k,
        "initial_hot_uids_sha256": plan.initial_hot_uids_sha256,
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
            "auto_planned_gpu_ms": agg(lambda r: r["auto_planned_deltadb"]["full_gpu_ms"]),
            "auto_planned_wall_ms": agg(lambda r: r["auto_planned_deltadb"]["full_wall_ms"]),
            "cum_gain_vs_fixed_gpu_ms": agg(lambda r: r["auto_planned_deltadb"]["cum_gain_vs_fixed_gpu_ms"]),
            "cum_gain_vs_fixed_wall_ms": agg(lambda r: r["auto_planned_deltadb"]["cum_gain_vs_fixed_wall_ms"]),
            "cum_gain_vs_state_gpu_ms": agg(lambda r: r["auto_planned_deltadb"]["cum_gain_vs_state_gpu_ms"]),
            "cum_gain_vs_state_wall_ms": agg(lambda r: r["auto_planned_deltadb"]["cum_gain_vs_state_wall_ms"]),
            "gated_promotions": agg(lambda r: r["auto_planned_deltadb"]["promotions"]),
            "always_promotions": agg(lambda r: r["adaptive_always"]["promotions"]),
            "breakeven_vs_fixed_gpu_per_seed": [r["auto_planned_deltadb"]["breakeven_vs_fixed_gpu"] for r in per_seed],
            "breakeven_vs_fixed_wall_per_seed": [r["auto_planned_deltadb"]["breakeven_vs_fixed_wall"] for r in per_seed],
        },
        "per_seed": per_seed,
    }


# ============================================================================
# PART 2 — Strong Simple Baseline V1+Dedup (9 Workloads) + Bucket-Boundary Stress Suite
# ============================================================================
@torch.inference_mode()
def run_part2_v1dedup_and_bucket_boundary(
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
    print("\n" + "=" * 82, flush=True)
    print("PART 2A — Strong Simple Baseline V1+Dedup (ModeAware+Dedup) Across All 9 Workloads", flush=True)
    print("=" * 82, flush=True)

    B = 64
    t0_ms = cal_data["t_md0_ms"]
    g_mixed_curve = {r["m_d"]: r["g_mixed_ms"] for r in cal_data["curve_mixed"]}
    g_state_64_ms = cal_data["g_state_64_ms"]
    cal = cal_data["calibration"]

    workloads_9 = [
        ("zipf_10k_a0.8", get_zipf_probs(10_000, 0.8), 4.0),
        ("zipf_10k_a1.0", get_zipf_probs(10_000, 1.0), 4.0),
        ("zipf_10k_a1.6", get_zipf_probs(10_000, 1.6), 4.0),
        ("zipf_100k_a0.8", get_zipf_probs(100_000, 0.8), 4.0),
        ("zipf_100k_a1.0", get_zipf_probs(100_000, 1.0), 4.0),
        ("zipf_100k_a1.6", get_zipf_probs(100_000, 1.6), 4.0),
        ("bimodal_100k_1.5gib", get_bimodal_probs_ranked(100_000, 100, 0.75, 1.0), 1.5),
        ("bimodal_100k_1.0gib", get_bimodal_probs_ranked(100_000, 80, 0.80, 1.0), 1.0),
        ("bimodal_100k_1.0gib_85pct", get_bimodal_probs_ranked(100_000, 80, 0.85, 0.8), 1.0),
    ]

    variants = ["V0", "V1", "V1+Dedup", "V2", "V3", "EndpointSelector"]
    warmup_9, measured_9 = 10, 60

    all9_ablation = []
    eps_records = []

    for wname, probs, budget_gb in workloads_9:
        n_users = len(probs)
        batches = generate_batches_from_probs(probs, B, warmup_9 + measured_9, seed=42)
        decs = {
            v: optimize_controlled(
                v, probs, budget_gb, spec, t0_ms, g_mixed_curve, g_state_64_ms,
                cal["t_dedup_compute_ms"], cal["t_h2d_state_ms"], cal["t_h2d_9m_ms"],
                batch_size=B,
            )
            for v in variants
        }
        # Measure every unique (plan, k) selected by any of the 6 variants + StateOnly + Dedup-9M
        k_max_dedup = decs["V3"]["k_max_dedup"]
        to_eval: set[tuple[str, int]] = {("state_only", 0), ("dedup_9m", k_max_dedup)}
        for dec in decs.values():
            to_eval.add((dec["selected_plan"], dec["selected_k"]))

        meas_ms: dict[tuple[str, int], float] = {}
        for plan, k_val in sorted(to_eval):
            if plan == "state_only":
                eng = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
                for i in range(warmup_9):
                    eng.step_timed(batches[i])
                ts = [eng.step_timed(batches[i])[5] for i in range(warmup_9, warmup_9 + measured_9)]
            elif plan == "dedup_9m":
                eng = MaterializedDedupCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
                for i in range(warmup_9):
                    eng.step_timed(batches[i])
                ts = [eng.step_timed(batches[i])[5] for i in range(warmup_9, warmup_9 + measured_9)]
            else:
                eng = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, k_val, x, k_caches, v_caches, kv_len)
                for i in range(warmup_9):
                    eng.step_timed(batches[i])
                ts = [eng.step_timed(batches[i])["total_ms"] for i in range(warmup_9, warmup_9 + measured_9)]
            eng.release()
            del eng
            gc.collect()
            torch.cuda.empty_cache()
            meas_ms[(plan, k_val)] = round(float(np.mean(ts)), 3)

        oracle_key, t_star = min(meas_ms.items(), key=lambda kv: kv[1])
        row_pol = {}
        for v in variants:
            key = (decs[v]["selected_plan"], decs[v]["selected_k"])
            t_sel = meas_ms[key]
            reg_pct = 100.0 * (t_sel - t_star) / t_star
            row_pol[v] = {
                "selected_plan": key[0],
                "selected_k": key[1],
                "predicted_ms": decs[v]["predicted_ms"],
                "avg_ms": t_sel,
                "regret_pct": round(reg_pct, 4),
            }

        # Compute V3 model error epsilon across evaluated candidate families for 2*epsilon bound check
        v3_costs = decs["V3"]["plan_costs_ms"]
        errs = [
            abs(v3_costs["state_only"] - meas_ms[("state_only", 0)]),
            abs(v3_costs["dedup_9m"] - meas_ms[("dedup_9m", k_max_dedup)]),
        ]
        if v3_costs["best_mixed_k"] is not None and ("mixed", v3_costs["best_mixed_k"]) in meas_ms:
            errs.append(abs(v3_costs["best_mixed"] - meas_ms[("mixed", v3_costs["best_mixed_k"])]))
        max_eps_w = max(errs)
        v3_regret_ms = row_pol["V3"]["avg_ms"] - t_star
        eps_records.append({
            "source": f"workload:{wname}",
            "max_eps_ms": round(max_eps_w, 4),
            "two_eps_ms": round(2.0 * max_eps_w, 4),
            "observed_regret_ms": round(v3_regret_ms, 4),
            "bound_satisfied": bool(v3_regret_ms <= 2.0 * max_eps_w + 1e-6),
        })

        all9_ablation.append({
            "workload": wname,
            "cache_budget_gb": budget_gb,
            "oracle": {"plan": oracle_key[0], "k_star": oracle_key[1], "avg_ms": t_star},
            "policies": row_pol,
        })
        print(
            f"  [{wname:<25}] Oracle=({oracle_key[0]},k={oracle_key[1]})={t_star:.3f}ms | "
            f"V1+Dedup=({row_pol['V1+Dedup']['selected_plan']},k={row_pol['V1+Dedup']['selected_k']}) "
            f"reg={row_pol['V1+Dedup']['regret_pct']:.2f}% | "
            f"V3=({row_pol['V3']['selected_plan']},k={row_pol['V3']['selected_k']}) "
            f"reg={row_pol['V3']['regret_pct']:.2f}%",
            flush=True,
        )

    # ------------------------------------------------------------------------
    # PART 2B: Live H100 CUDA-Graph Bucket-Boundary Stress Suite
    # ------------------------------------------------------------------------
    print("\n" + "=" * 82, flush=True)
    print("PART 2B — Live H100 CUDA-Graph Bucket-Boundary Stress Suite (E[M_d] in {6..10, 14..18, 30..34})", flush=True)
    print("=" * 82, flush=True)

    n_users_bb = 1000
    k_hot_bb = 64
    budget_bb = 4.0
    warmup_bb = 10
    measured_bb = 100

    xs = sorted(g_mixed_curve.keys())
    ys = [g_mixed_curve[m] for m in xs]
    g_bucket_vec = np.array([g_mixed_curve[bucket_map(m)] for m in range(B + 1)], dtype=np.float64)
    t_pred_state = t0_ms + g_state_64_ms

    eng_st_bb = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users_bb, budget_bb, x, k_caches, v_caches, kv_len)
    eng_mx_bb = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users_bb, budget_bb, k_hot_bb, x, k_caches, v_caches, kv_len)

    groups = [
        ("GroupA_boundary8", 8, [6, 7, 8, 9, 10]),
        ("GroupB_boundary16", 16, [14, 15, 16, 17, 18]),
        ("GroupC_boundary32", 32, [30, 31, 32, 33, 34]),
    ]

    bb_points = []
    for gname, boundary, targets in groups:
        for m_target in targets:
            q = m_target / float(B)
            p_hit = 1.0 - q
            probs_bb = np.empty(n_users_bb, dtype=np.float64)
            probs_bb[:k_hot_bb] = p_hit / k_hot_bb
            probs_bb[k_hot_bb:] = q / (n_users_bb - k_hot_bb)
            probs_bb /= probs_bb.sum()

            batches_bb = generate_batches_from_probs(probs_bb, B, warmup_bb + measured_bb, seed=5000 + m_target)

            eng_mx_bb.reset_metadata()
            for i in range(warmup_bb):
                eng_mx_bb.step_timed(batches_bb[i])
            mx_times, act_mds, bkt_mds = [], [], []
            for i in range(warmup_bb, warmup_bb + measured_bb):
                r = eng_mx_bb.step_timed(batches_bb[i])
                mx_times.append(r["total_ms"])
                act_mds.append(r["actual_md"])
                bkt_mds.append(r["bucket_md"])

            eng_st_bb.reset_metadata()
            for i in range(warmup_bb):
                eng_st_bb.step_timed(batches_bb[i])
            st_times = [eng_st_bb.step_timed(batches_bb[i])[5] for i in range(warmup_bb, warmup_bb + measured_bb)]

            t_actual_mixed = float(np.mean(mx_times))
            t_actual_state = float(np.mean(st_times))
            t_pred_mean = t0_ms + float(np.interp(m_target, xs, ys))
            pmf = binomial_pmf_vector(B, q)
            t_pred_bucket = t0_ms + float(np.dot(pmf, g_bucket_vec))
            p_spill_above_boundary = float(pmf[boundary + 1 :].sum())

            err_mean = abs(t_pred_mean - t_actual_mixed)
            err_bucket = abs(t_pred_bucket - t_actual_mixed)

            v1d_choice = "mixed" if t_pred_mean < t_pred_state else "state_only"
            v3_choice = "mixed" if t_pred_bucket < t_pred_state else "state_only"
            oracle_choice = "mixed" if t_actual_mixed < t_actual_state else "state_only"
            t_opt = min(t_actual_mixed, t_actual_state)

            t_v1d = t_actual_mixed if v1d_choice == "mixed" else t_actual_state
            t_v3 = t_actual_mixed if v3_choice == "mixed" else t_actual_state
            reg_v1d_pct = 100.0 * (t_v1d - t_opt) / t_opt
            reg_v3_pct = 100.0 * (t_v3 - t_opt) / t_opt

            eps_bb = max(abs(t_pred_bucket - t_actual_mixed), abs(t_pred_state - t_actual_state))
            v3_reg_ms = t_v3 - t_opt
            eps_records.append({
                "source": f"bucket_boundary:E[M]={m_target}",
                "max_eps_ms": round(eps_bb, 4),
                "two_eps_ms": round(2.0 * eps_bb, 4),
                "observed_regret_ms": round(v3_reg_ms, 4),
                "bound_satisfied": bool(v3_reg_ms <= 2.0 * eps_bb + 1e-6),
            })

            pt = {
                "group": gname,
                "boundary": boundary,
                "target_e_md": m_target,
                "empirical_mean_md": round(float(np.mean(act_mds)), 2),
                "empirical_mean_bucket": round(float(np.mean(bkt_mds)), 2),
                "p_spill_above_boundary": round(p_spill_above_boundary, 4),
                "t_actual_mixed_ms": round(t_actual_mixed, 4),
                "t_actual_state_ms": round(t_actual_state, 4),
                "t_pred_mean_ms": round(t_pred_mean, 4),
                "t_pred_bucket_ms": round(t_pred_bucket, 4),
                "t_pred_state_ms": round(t_pred_state, 4),
                "err_mean_ms": round(err_mean, 4),
                "err_bucket_ms": round(err_bucket, 4),
                "oracle_choice": oracle_choice,
                "v1_dedup_choice": v1d_choice,
                "v3_choice": v3_choice,
                "v1_dedup_regret_pct": round(reg_v1d_pct, 4),
                "v3_regret_pct": round(reg_v3_pct, 4),
            }
            bb_points.append(pt)
            print(
                f"  [{gname:<17} E[M]={m_target:2d}] T_mx={t_actual_mixed:.3f} T_st={t_actual_state:.3f} | "
                f"PredMean={t_pred_mean:.3f}(err={err_mean:.3f}) PredBkt={t_pred_bucket:.3f}(err={err_bucket:.3f}) | "
                f"V1+D={v1d_choice:<10}(reg={reg_v1d_pct:.2f}%) V3={v3_choice:<10}(reg={reg_v3_pct:.2f}%) "
                f"P(M>{boundary})={p_spill_above_boundary:.2f}",
                flush=True,
            )

    eng_st_bb.release()
    eng_mx_bb.release()
    del eng_st_bb, eng_mx_bb
    gc.collect()
    torch.cuda.empty_cache()

    # Summary statistics for Bucket-Boundary Stress Suite + 2*epsilon bound
    bb_summary = {
        "mae_mean_ms": round(float(np.mean([p["err_mean_ms"] for p in bb_points])), 4),
        "mae_bucket_ms": round(float(np.mean([p["err_bucket_ms"] for p in bb_points])), 4),
        "max_err_mean_ms": round(float(np.max([p["err_mean_ms"] for p in bb_points])), 4),
        "max_err_bucket_ms": round(float(np.max([p["err_bucket_ms"] for p in bb_points])), 4),
        "v1_dedup_misclassifications": int(sum(1 for p in bb_points if p["v1_dedup_choice"] != p["oracle_choice"])),
        "v3_misclassifications": int(sum(1 for p in bb_points if p["v3_choice"] != p["oracle_choice"])),
        "v1_dedup_max_regret_pct": round(float(np.max([p["v1_dedup_regret_pct"] for p in bb_points])), 4),
        "v3_max_regret_pct": round(float(np.max([p["v3_regret_pct"] for p in bb_points])), 4),
        "group_b_v1_dedup_misclassifications": int(
            sum(1 for p in bb_points if p["group"] == "GroupB_boundary16" and p["v1_dedup_choice"] != p["oracle_choice"])
        ),
        "group_b_v3_misclassifications": int(
            sum(1 for p in bb_points if p["group"] == "GroupB_boundary16" and p["v3_choice"] != p["oracle_choice"])
        ),
    }

    max_eps_all = max(r["max_eps_ms"] for r in eps_records)
    obs_max_reg_ms = max(r["observed_regret_ms"] for r in eps_records)
    bound_validation = {
        "num_cases": len(eps_records),
        "max_eps_ms": round(max_eps_all, 4),
        "two_max_eps_ms": round(2.0 * max_eps_all, 4),
        "observed_max_regret_ms": round(obs_max_reg_ms, 4),
        "all_cases_satisfy_2eps_bound": bool(all(r["bound_satisfied"] for r in eps_records)),
        "per_case": eps_records,
    }
    print(
        f"  [Part 2 Summary] MAE: V1+Dedup={bb_summary['mae_mean_ms']:.4f}ms vs V3={bb_summary['mae_bucket_ms']:.4f}ms | "
        f"Misclass: V1+Dedup={bb_summary['v1_dedup_misclassifications']}/15 (max_reg={bb_summary['v1_dedup_max_regret_pct']:.2f}%) "
        f"vs V3={bb_summary['v3_misclassifications']}/15 (max_reg={bb_summary['v3_max_regret_pct']:.2f}%) | "
        f"2*eps Bound: obs_max_reg={obs_max_reg_ms:.4f}ms <= 2*max_eps={2.0*max_eps_all:.4f}ms (all_ok={bound_validation['all_cases_satisfy_2eps_bound']})",
        flush=True,
    )

    return {
        "all9_6way_ablation": all9_ablation,
        "bucket_boundary_stress_suite": {
            "summary": bb_summary,
            "points": bb_points,
        },
        "two_epsilon_regret_bound_validation": bound_validation,
    }


# ============================================================================
# PART 3 — Exp 9: Update-Aware Lifecycle Cost Model & Live H100 2D Regime Map
# ============================================================================
def generate_update_schedule(
    n_batches: int,
    u: float,
    target_uids: list[int],
    seed: int,
) -> list[list[int]]:
    """Generate per-batch list of updated UIDs with Poisson(u) updates/batch (exact 0 when u==0)."""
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


@torch.inference_mode()
def run_part3_exp9_update_aware_lifecycle(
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
    print("PART 3 — EXP 9: Update-Aware Lifecycle Cost Model & Live H100 2D Regime Map (H x u)", flush=True)
    print("=" * 82, flush=True)

    B = 64
    u_grid = [0.0, 0.01, 0.05, 0.10, 0.20, 0.50]
    h_grid = [50, 100, 200, 500, 1000, 2000]
    warmup_u = 10
    measured_u = 100

    # Microbenchmark single-tenant hot re-materialization cost c_promo_1_ms
    eng_micro = CostHybridCGEngine(spec, backbone, head, device, dtype, B, 10_000, 4.0, 451, x, k_caches, v_caches, kv_len)
    for _ in range(5):
        eng_micro.materialize_hot_set_timed(n_hot=16)
    g16, w16 = eng_micro.materialize_hot_set_timed(n_hot=64)
    c_promo_1_gpu_ms = g16 / 64.0
    c_promo_1_wall_ms = w16 / 64.0
    c_switch_145_gpu, c_switch_145_wall = eng_micro.materialize_hot_set_timed(n_hot=145)
    c_switch_451_gpu, c_switch_451_wall = eng_micro.materialize_hot_set_timed(n_hot=451)
    eng_micro.release()
    del eng_micro
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"  [Microbench] c_promo_1={c_promo_1_gpu_ms:.4f}ms(gpu) / {c_promo_1_wall_ms:.4f}ms(wall) | "
        f"C_switch(145)={c_switch_145_gpu:.2f}ms | C_switch(451)={c_switch_451_gpu:.2f}ms",
        flush=True,
    )

    exp9_workloads = [
        ("zipf_10k_a1.6", get_zipf_probs(10_000, 1.6), 4.0, 451, c_switch_451_gpu, c_switch_451_wall),
        ("bimodal_100k_1.5gib", get_bimodal_probs_ranked(100_000, 100, 0.75, 1.0), 1.5, 145, c_switch_145_gpu, c_switch_145_wall),
    ]

    workload_maps = {}
    hot_vs_tail_res = {}

    for wname, probs, budget_gb, k_hot, c_sw_gpu, c_sw_wall in exp9_workloads:
        n_users = len(probs)
        print(f"\n  --- Exp 9 Sweep on {wname} (M={budget_gb}G, k={k_hot}, C_switch={c_sw_gpu:.2f}ms) ---", flush=True)
        batches = generate_batches_from_probs(probs, B, warmup_u + measured_u, seed=9001)
        hot_uids = list(range(k_hot))
        tail_uids = list(range(k_hot, min(n_users, k_hot + 1000)))

        eng_st = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
        eng_mx = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, k_hot, x, k_caches, v_caches, kv_len)
        eng_d9 = MaterializedDedupCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)

        per_u_meas: dict[float, dict[str, Any]] = {}
        for u_idx, u in enumerate(u_grid):
            upd_sched = generate_update_schedule(warmup_u + measured_u, u, hot_uids, seed=9100 + u_idx)

            eng_st.reset_metadata()
            for i in range(warmup_u):
                eng_st.step_timed(batches[i], updated_uids=upd_sched[i])
            st_g = [eng_st.step_timed(batches[i], updated_uids=upd_sched[i])[5] for i in range(warmup_u, warmup_u + measured_u)]

            eng_mx.reset_metadata()
            for i in range(warmup_u):
                eng_mx.step_timed(batches[i], updated_uids=upd_sched[i])
            mx_g = []
            tot_hot_upd = 0
            for i in range(warmup_u, warmup_u + measured_u):
                r = eng_mx.step_timed(batches[i], updated_uids=upd_sched[i])
                mx_g.append(r["total_ms"])
                tot_hot_upd += r["hot_updates"]

            eng_d9.reset_metadata()
            for i in range(warmup_u):
                eng_d9.step_timed(batches[i], updated_uids=upd_sched[i])
            d9_g = [eng_d9.step_timed(batches[i], updated_uids=upd_sched[i])[5] for i in range(warmup_u, warmup_u + measured_u)]

            t_st = float(np.mean(st_g))
            t_mx = float(np.mean(mx_g))
            t_d9 = float(np.mean(d9_g))
            per_u_meas[u] = {
                "u": u,
                "empirical_updates_per_batch": round(tot_hot_upd / float(measured_u), 3),
                "t_state_ms": round(t_st, 4),
                "t_mixed_ms": round(t_mx, 4),
                "t_dedup_ms": round(t_d9, 4),
            }
            print(
                f"    u={u:4.2f} (emp={tot_hot_upd/measured_u:.2f}/b) | "
                f"StateOnly={t_st:.3f}ms | Mixed({k_hot})={t_mx:.3f}ms | Dedup={t_d9:.3f}ms",
                flush=True,
            )

        # Hot-tenant vs Tail-tenant update comparison on zipf_10k_a1.6
        if wname == "zipf_10k_a1.6":
            hvt = []
            for u_cmp in [0.20, 0.50]:
                sched_hot = generate_update_schedule(warmup_u + measured_u, u_cmp, hot_uids, seed=9200 + int(u_cmp * 100))
                sched_tail = generate_update_schedule(warmup_u + measured_u, u_cmp, tail_uids, seed=9300 + int(u_cmp * 100))
                eng_mx.reset_metadata()
                for i in range(warmup_u):
                    eng_mx.step_timed(batches[i], updated_uids=sched_hot[i])
                t_hot = float(np.mean([eng_mx.step_timed(batches[i], updated_uids=sched_hot[i])["total_ms"] for i in range(warmup_u, warmup_u + measured_u)]))

                eng_mx.reset_metadata()
                for i in range(warmup_u):
                    eng_mx.step_timed(batches[i], updated_uids=sched_tail[i])
                t_tail = float(np.mean([eng_mx.step_timed(batches[i], updated_uids=sched_tail[i])["total_ms"] for i in range(warmup_u, warmup_u + measured_u)]))

                t_ro = per_u_meas[0.0]["t_mixed_ms"]
                hvt.append({
                    "u": u_cmp,
                    "t_readonly_ms": round(t_ro, 4),
                    "t_hot_update_ms": round(t_hot, 4),
                    "t_tail_update_ms": round(t_tail, 4),
                    "hot_overhead_ms": round(t_hot - t_ro, 4),
                    "tail_overhead_ms": round(t_tail - t_ro, 4),
                })
                print(
                    f"    [Hot vs Tail u={u_cmp:.2f}] RO={t_ro:.3f}ms | "
                    f"HotUpd={t_hot:.3f}ms (+{t_hot-t_ro:.3f}ms) | TailUpd={t_tail:.3f}ms (+{t_tail-t_ro:.3f}ms)",
                    flush=True,
                )
            hot_vs_tail_res[wname] = hvt

        eng_st.release()
        eng_mx.release()
        eng_d9.release()
        del eng_st, eng_mx, eng_d9
        gc.collect()
        torch.cuda.empty_cache()

        # Analytical Cost Model: G(H, u) = H * (Delta - C_inv(u)) - C_switch(k)
        delta_ms = per_u_meas[0.0]["t_state_ms"] - per_u_meas[0.0]["t_mixed_ms"]
        u_max = (delta_ms / c_promo_1_gpu_ms) if c_promo_1_gpu_ms > 0 else 0.0

        h_star_by_u = {}
        for u in u_grid:
            c_inv_u = u * c_promo_1_gpu_ms
            net_rate = delta_ms - c_inv_u
            h_star = (c_sw_gpu / net_rate) if net_rate > 1e-6 else None
            h_star_by_u[str(u)] = {
                "c_inv_analytical_ms": round(c_inv_u, 4),
                "c_inv_empirical_ms": round(per_u_meas[u]["t_mixed_ms"] - per_u_meas[0.0]["t_mixed_ms"], 4),
                "net_gain_per_batch_ms": round(net_rate, 4),
                "h_star_batches": round(h_star, 1) if h_star is not None else None,
            }

        # Build 36-cell 2D Policy Regime Map (H x u)
        grid_cells = []
        strict_matches = 0
        nontie_total = 0
        nontie_matches = 0

        for H in h_grid:
            for u in u_grid:
                m = per_u_meas[u]
                t_eff_st = m["t_state_ms"]
                t_eff_mx = m["t_mixed_ms"] + c_sw_gpu / float(H)
                t_eff_d9 = m["t_dedup_ms"] + c_sw_gpu / float(H)

                # Strict empirical winner
                cand = [("StateOnly", t_eff_st), ("Mixed", t_eff_mx), ("Dedup", t_eff_d9)]
                cand_sorted = sorted(cand, key=lambda kv: kv[1])
                emp_strict = cand_sorted[0][0]
                rel_gap_pct = 100.0 * (cand_sorted[1][1] - cand_sorted[0][1]) / cand_sorted[0][1]
                emp_label = "Tie" if rel_gap_pct < 0.5 else emp_strict

                # Analytical model prediction
                c_inv_u = u * c_promo_1_gpu_ms
                g_analytical = H * (delta_ms - c_inv_u) - c_sw_gpu
                ana_winner = "Mixed" if g_analytical > 0.0 else "StateOnly"

                match_strict = (ana_winner == emp_strict)
                if match_strict:
                    strict_matches += 1
                if emp_label != "Tie":
                    nontie_total += 1
                    if ana_winner == emp_label:
                        nontie_matches += 1

                grid_cells.append({
                    "H": H,
                    "u": u,
                    "t_eff_state_ms": round(t_eff_st, 4),
                    "t_eff_mixed_ms": round(t_eff_mx, 4),
                    "t_eff_dedup_ms": round(t_eff_d9, 4),
                    "empirical_winner_strict": emp_strict,
                    "empirical_winner_tie05": emp_label,
                    "rel_gap_pct": round(rel_gap_pct, 3),
                    "g_analytical_ms": round(g_analytical, 2),
                    "analytical_winner": ana_winner,
                    "match_strict": match_strict,
                })

        strict_acc = 100.0 * strict_matches / len(grid_cells)
        nontie_acc = 100.0 * nontie_matches / max(1, nontie_total)
        print(
            f"  [2D Map {wname}] Delta={delta_ms:.4f}ms | C_switch={c_sw_gpu:.2f}ms | u_max={u_max:.3f}/batch | "
            f"H*(0)={h_star_by_u['0.0']['h_star_batches']} | "
            f"Accuracy: strict={strict_matches}/{len(grid_cells)} ({strict_acc:.1f}%), "
            f"non-tie={nontie_matches}/{nontie_total} ({nontie_acc:.1f}%)",
            flush=True,
        )

        workload_maps[wname] = {
            "workload": wname,
            "cache_budget_gb": budget_gb,
            "k_hot": k_hot,
            "delta_ms": round(delta_ms, 4),
            "c_switch_gpu_ms": round(c_sw_gpu, 3),
            "c_switch_wall_ms": round(c_sw_wall, 3),
            "c_promo_1_gpu_ms": round(c_promo_1_gpu_ms, 4),
            "u_max_updates_per_batch": round(u_max, 4),
            "h_star_by_u": h_star_by_u,
            "per_u_measurements": [per_u_meas[u] for u in u_grid],
            "regime_classification_accuracy": {
                "total_cells": len(grid_cells),
                "strict_matches": strict_matches,
                "strict_accuracy_pct": round(strict_acc, 2),
                "nontie_cells": nontie_total,
                "nontie_matches": nontie_matches,
                "nontie_accuracy_pct": round(nontie_acc, 2),
            },
            "grid_36_cells": grid_cells,
        }

    # ------------------------------------------------------------------------
    # Live H100 End-to-End Replay Validation on 6 Representative Boundary Cells
    # ------------------------------------------------------------------------
    print("\n  --- Exp 9 Live H100 End-to-End Replay Validation on 6 Boundary (H, u) Cells ---", flush=True)
    replay_specs = [
        ("zipf_10k_a1.6", get_zipf_probs(10_000, 1.6), 4.0, 451, 50, 0.0),
        ("zipf_10k_a1.6", get_zipf_probs(10_000, 1.6), 4.0, 451, 200, 0.0),
        ("zipf_10k_a1.6", get_zipf_probs(10_000, 1.6), 4.0, 451, 500, 0.05),
        ("zipf_10k_a1.6", get_zipf_probs(10_000, 1.6), 4.0, 451, 500, 0.50),
        ("bimodal_100k_1.5gib", get_bimodal_probs_ranked(100_000, 100, 0.75, 1.0), 1.5, 145, 100, 0.0),
        ("bimodal_100k_1.5gib", get_bimodal_probs_ranked(100_000, 100, 0.75, 1.0), 1.5, 145, 500, 0.01),
    ]

    live_replays = []
    for idx, (wname, probs, budget_gb, k_hot, H, u) in enumerate(replay_specs):
        n_users = len(probs)
        batches = generate_batches_from_probs(probs, B, H, seed=9500 + idx)
        upd_sched = generate_update_schedule(H, u, list(range(k_hot)), seed=9600 + idx)

        eng_st = StateOnlyCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
        eng_mx = CostHybridCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, k_hot, x, k_caches, v_caches, kv_len)
        for _ in range(5):
            eng_st.step_timed(batches[0])
            eng_mx.step_timed(batches[0])

        # Replay StateOnly (0 switch cost + H batches)
        eng_st.reset_metadata()
        st_gpu_sum, st_wall_sum = 0.0, 0.0
        for i in range(H):
            _, _, _, _, _, g_ms, w_ms = eng_st.step_timed(batches[i], updated_uids=upd_sched[i])
            st_gpu_sum += g_ms
            st_wall_sum += w_ms

        # Replay Mixed(k_hot) (live C_switch(k_hot) cold-start materialization + H batches with live updates)
        eng_mx.reset_metadata()
        sw_gpu, sw_wall = eng_mx.materialize_hot_set_timed(n_hot=k_hot)
        mx_gpu_sum, mx_wall_sum = sw_gpu, sw_wall
        for i in range(H):
            r = eng_mx.step_timed(batches[i], updated_uids=upd_sched[i])
            mx_gpu_sum += r["total_ms"]
            mx_wall_sum += r["wall_ms"]

        eng_st.release()
        eng_mx.release()
        del eng_st, eng_mx
        gc.collect()
        torch.cuda.empty_cache()

        wm = workload_maps[wname]
        g_ana = H * (wm["delta_ms"] - u * wm["c_promo_1_gpu_ms"]) - wm["c_switch_gpu_ms"]
        ana_win = "Mixed" if g_ana > 0.0 else "StateOnly"
        live_win_gpu = "Mixed" if mx_gpu_sum < st_gpu_sum else "StateOnly"
        live_win_wall = "Mixed" if mx_wall_sum < st_wall_sum else "StateOnly"
        live_gain_gpu = st_gpu_sum - mx_gpu_sum
        live_gain_wall = st_wall_sum - mx_wall_sum

        rec = {
            "workload": wname,
            "k_hot": k_hot,
            "H": H,
            "u": u,
            "c_switch_live_gpu_ms": round(sw_gpu, 2),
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
            "match_gpu": (ana_win == live_win_gpu),
            "match_wall": (ana_win == live_win_wall),
        }
        live_replays.append(rec)
        print(
            f"    [{wname:<19} H={H:4d} u={u:4.2f}] St={st_gpu_sum:7.1f}ms Mx={mx_gpu_sum:7.1f}ms "
            f"(sw={sw_gpu:.1f}ms) | LiveGain={live_gain_gpu:+6.1f}ms AnaGain={g_ana:+6.1f}ms | "
            f"Ana={ana_win:<9} Live={live_win_gpu:<9} Match={rec['match_gpu']}",
            flush=True,
        )

    return {
        "microbench": {
            "c_promo_1_gpu_ms": round(c_promo_1_gpu_ms, 4),
            "c_promo_1_wall_ms": round(c_promo_1_wall_ms, 4),
            "c_switch_145_gpu_ms": round(c_switch_145_gpu, 3),
            "c_switch_145_wall_ms": round(c_switch_145_wall, 3),
            "c_switch_451_gpu_ms": round(c_switch_451_gpu, 3),
            "c_switch_451_wall_ms": round(c_switch_451_wall, 3),
        },
        "hot_vs_tail_update_comparison": hot_vs_tail_res,
        "workload_2d_regime_maps": workload_maps,
        "live_6cell_boundary_replay": {
            "total": len(live_replays),
            "matches_gpu": sum(1 for r in live_replays if r["match_gpu"]),
            "matches_wall": sum(1 for r in live_replays if r["match_wall"]),
            "cells": live_replays,
        },
    }


# ============================================================================
# Main Entrypoint
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kv-len", type=int, default=1024)
    parser.add_argument("--out", type=str, default="/tmp/m07v5/exp7_v5_and_exp9.json")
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
    print(f"Device: {gpu_name} | PyTorch: {torch.__version__} | Spec: {spec.name} (Exp 7-v5 + Exp 9)", flush=True)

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

    part1 = run_part1_e02_exact_capacity_dynamic(
        cal_data, spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len, seeds=[2026, 2027, 2028]
    )

    part2 = run_part2_v1dedup_and_bucket_boundary(
        cal_data, spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len
    )

    part3 = run_part3_exp9_update_aware_lifecycle(
        spec, backbone, head, device, dtype, x, k_caches, v_caches, kv_len
    )

    payload = {
        "device": gpu_name,
        "pytorch": torch.__version__,
        "wall_clock_sec": round(time.time() - t_start, 2),
        "spec": asdict(spec),
        "calibration": cal_data,
        "part1_e02_exact_capacity_dynamic": part1,
        "part2_v1dedup_and_bucket_boundary": part2,
        "part3_exp9_update_aware_lifecycle": part3,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Exp 7-v5 & Exp 9 results to {args.out} (elapsed={payload['wall_clock_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
