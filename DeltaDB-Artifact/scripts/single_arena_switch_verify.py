#!/usr/bin/env python3
"""
Single Physical 4.0 GiB CUDA Arena Online Switching (`P1-1`) &
Post-Demotion Version Consistency Verification (`P1-2`) on NVIDIA H100 80GB HBM3.

Verifies:
  1. Single Shared Physical 4.0 GiB CUDA Arena (`P1-1`):
     - Allocates ONE contiguous 4.0 GiB (`4,294,967,296` bytes) CUDA byte tensor (`arena`).
     - Partitions `arena` via zero-allocation views for BOTH modes:
         * StateOnly view: 9 MiB shared prior + 11,889 x 352 KiB state pool (<= 4.0 GiB).
         * Mixed(451) view: 9 MiB shared prior + 2.75 MiB promo_scratch +
                            451 x 9 MiB Tier-1A adapters + 73 x 352 KiB Tier-1B state pool (<= 4.0 GiB).
     - Pre-captures CUDA graphs for both StateOnly and Mixed(451) directly over these fixed arena views.
     - Measures live H100 memory stats (`memory_allocated`, `max_memory_allocated`, CUDA segment allocs)
       confirming zero runtime cache allocations during both promote and demote.

  2. Live H100 Single-Arena End-to-End Online Switching (`V4-Online-Switch`):
     - `shift_every_250` (1,000 batches, seed 2026): stays in StateOnly view (0 switches).
     - `stable_2500` (2,500 batches, seed 2026): promotes StateOnly -> Mixed(451) inside the SAME
       4.0 GiB arena at t=350; measures promote migration GPU/wall ms and total outer wall ms vs StateOnly.
     - `spike_400_600` (600 batches, seed 2026): promotes at t=350 and demotes Mixed(451) -> StateOnly
       inside the SAME 4.0 GiB arena at t=450; measures promote/demote migration GPU/wall ms and
       outer wall ms in the [400:600] spike window vs Always-Mixed(451) and Always-StateOnly.

  3. Post-Demotion Version Consistency Verification (`P1-2`):
     - Uses collision-free unique `(UID, version)` deterministic FP32 payloads in a full
       `[10000, 22, 8, 512]` authoritative host state table:
         1. Start in StateOnly view (v1 for all 10,000 tenants).
         2. Promote StateOnly -> Mixed(451) inside the same 4.0 GiB arena (overwriting arena bytes).
         3. Commit 50 hot-tenant updates (v1 -> v2) during Mixed(451) execution (host table +
            version_table + Tier-1A re-materialization via promo_scratch).
         4. Demote Mixed(451) -> StateOnly inside the same 4.0 GiB arena (invalidating stale
            pre-promotion StateOnly LRU metadata and re-syncing version-tagged active states).
         5. Read back ALL 50 updated tenants (v2) AND 50 non-updated tenants (v1) in StateOnly mode
            -> assert 0 version errors, 0 stale reads, and max_abs_diff == 0.0.

Model: Qwen3-8B (36 layers, GQA 32/8, SwiGLU 4096/12288, BF16), B=64, kv_len=1024.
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
    def gen_lora_bytes_bf16(self) -> int:
        return self.n_layers * self.r_gen * self.d_lora * 2  # 9,437,184 B (9.0 MiB)

    @property
    def shared_lora_bytes_bf16(self) -> int:
        return self.n_layers * self.r_shared * self.d_lora * 2  # 9,437,184 B (9.0 MiB)

    @property
    def bias_a_bytes_bf16(self) -> int:
        return self.n_layers * self.r_shared * self.intermediate_size * 2  # 7,077,888 B (6.75 MiB)

    @property
    def bias_b_bytes_bf16(self) -> int:
        return self.n_layers * self.r_shared * self.hidden_size * 2  # 2,359,296 B (2.25 MiB)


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
# Helpers: Distributions, LRU, Routing, Batches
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


# ============================================================================
# Partial-Batch CUDA Graph (Bound Directly to Single-Arena Views)
# ============================================================================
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


# ============================================================================
# Single Shared Physical 4.0 GiB CUDA Arena Engine (P1-1 + P1-2)
# ============================================================================
class SingleArenaSwitchEngine:
    """
    Unified serving engine backed by ONE single 4.0 GiB contiguous CUDA byte arena.

    Both `StateOnly` and `Mixed(451)` are zero-allocation views over `self.arena`:
      - Shared Prior (`bias_A` + `bias_B`): [0 .. 9.0 MiB) — invariant across switches
      - `StateOnly` view:
          * `state_only_pool`: 11,889 x 352 KiB = 4,086.84375 MiB (total = 4,095.84375 MiB <= 4.0 GiB)
      - `Mixed(451)` view:
          * `promo_scratch`:   8 x 352 KiB = 2.75 MiB
          * `tier1a_cache`:    451 x 9.0 MiB = 4,059.0 MiB
          * `tier1b_state_pool`: 73 x 352 KiB = 25.09375 MiB (total = 4,095.84375 MiB <= 4.0 GiB)
    """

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
        arena_gib: float,
        k_hot: int,
        x: Tensor,
        k_caches: list[Tensor],
        v_caches: list[Tensor],
        kv_len: int,
        host_state_table: Tensor,
    ):
        self.spec = spec
        self.head = head
        self.device = device
        self.dtype = dtype
        self.B = batch_size
        self.n_users = n_users
        self.k_hot = k_hot
        self.promo_scratch_slots = PROMO_SCRATCH_SLOTS
        self.host_state_table = host_state_table

        # --- Allocate ONE single physical 4.0 GiB CUDA byte arena ---
        self.arena_bytes = int(round(arena_gib * (1024**3)))
        assert self.arena_bytes == 4 * 1024**3, f"Expected 4 GiB arena, got {self.arena_bytes}"
        self.arena = torch.empty(self.arena_bytes, dtype=torch.uint8, device=device)

        # --- Zero-allocation shared prior view at [0 .. 9 MiB) ---
        off = 0
        ba_bytes = spec.bias_a_bytes_bf16
        bb_bytes = spec.bias_b_bytes_bf16
        self.bias_A = self.arena[off : off + ba_bytes].view(dtype).view(
            spec.n_layers, spec.r_shared, spec.intermediate_size
        )
        off += ba_bytes
        self.bias_B = self.arena[off : off + bb_bytes].view(dtype).view(
            spec.n_layers, spec.r_shared, spec.hidden_size
        )
        off += bb_bytes
        assert off == spec.shared_lora_bytes_bf16  # 9,437,184 B = 9.0 MiB
        self.shared_bytes = off

        with torch.no_grad():
            self.bias_A.copy_(head.bias_A["down_proj"].to(device=device, dtype=dtype))
            self.bias_B.copy_(head.bias_B["down_proj"].to(device=device, dtype=dtype))

        # --- Zero-allocation StateOnly view: 9 MiB + 11,889 x 352 KiB <= 4.0 GiB ---
        self.cap_state_only = (self.arena_bytes - self.shared_bytes) // spec.packed_state_bytes_fp32
        assert self.cap_state_only == 11_889, f"Expected 11889 StateOnly slots, got {self.cap_state_only}"
        st_only_bytes = self.cap_state_only * spec.packed_state_bytes_fp32
        self.state_only_resident_bytes = self.shared_bytes + st_only_bytes
        assert self.state_only_resident_bytes <= self.arena_bytes
        self.state_only_pool = (
            self.arena[self.shared_bytes : self.shared_bytes + st_only_bytes]
            .view(torch.float32)
            .view(self.cap_state_only, spec.encoder_layers, spec.r_gen, spec.d_latent)
        )

        # --- Zero-allocation Mixed(451) view: 9 MiB + 2.75 MiB + 451 x 9 MiB + 73 x 352 KiB <= 4.0 GiB ---
        m_off = self.shared_bytes
        ps_bytes = spec.promo_scratch_bytes_fp32
        self.promo_scratch = (
            self.arena[m_off : m_off + ps_bytes]
            .view(torch.float32)
            .view(self.promo_scratch_slots, spec.encoder_layers, spec.r_gen, spec.d_latent)
        )
        m_off += ps_bytes

        t1a_bytes = k_hot * spec.gen_lora_bytes_bf16
        self.tier1a_cache = (
            self.arena[m_off : m_off + t1a_bytes]
            .view(dtype)
            .view(spec.n_layers, k_hot, spec.r_gen, spec.d_lora)
        )
        m_off += t1a_bytes

        rem_mixed = self.arena_bytes - m_off
        self.k_state_mixed = rem_mixed // spec.packed_state_bytes_fp32
        assert self.k_state_mixed == 73, f"Expected 73 Tier-1B slots, got {self.k_state_mixed}"
        t1b_bytes = self.k_state_mixed * spec.packed_state_bytes_fp32
        self.tier1b_state_pool = (
            self.arena[m_off : m_off + t1b_bytes]
            .view(torch.float32)
            .view(self.k_state_mixed, spec.encoder_layers, spec.r_gen, spec.d_latent)
        )
        m_off += t1b_bytes
        self.mixed_resident_bytes = m_off
        assert self.mixed_resident_bytes <= self.arena_bytes

        # Verify strict single-arena aliasing for EVERY cache view!
        base_ptr = self.arena.data_ptr()
        storage_ptr = self.arena.untyped_storage().data_ptr()
        for name, t in [
            ("bias_A", self.bias_A),
            ("bias_B", self.bias_B),
            ("state_only_pool", self.state_only_pool),
            ("promo_scratch", self.promo_scratch),
            ("tier1a_cache", self.tier1a_cache),
            ("tier1b_state_pool", self.tier1b_state_pool),
        ]:
            t_ptr = t.data_ptr()
            t_end = t_ptr + t.numel() * t.element_size()
            assert t.untyped_storage().data_ptr() == storage_ptr, f"{name} does not alias arena storage!"
            assert base_ptr <= t_ptr and t_end <= base_ptr + self.arena_bytes, f"{name} out of arena bounds!"

        # --- Shared execution scratchpads & HyperLoRA weights (mode-invariant) ---
        max_bucket_md = max(self.BUCKETS)
        self.ring_buf_ext = torch.empty((2, batch_size + max_bucket_md, spec.r_gen, spec.d_lora), device=device, dtype=dtype)
        self.decode_buf_pool = torch.empty((max_bucket_md, spec.r_gen, spec.d_lora), device=device, dtype=dtype)
        self.head_w = head.head.weight.to(device=device, dtype=dtype).contiguous()
        sA = head.scaler_A["down_proj"].to(device=device, dtype=dtype).squeeze(0).squeeze(-1)
        sB = head.scaler_B["down_proj"].to(device=device, dtype=dtype).squeeze(0).squeeze(-1)
        self.scaler_ab = (sA * sB).unsqueeze(1).contiguous()
        self.layer_map_list = [l * spec.encoder_layers // spec.n_layers for l in range(spec.n_layers)]

        self.compute_stream = torch.cuda.Stream(device=device)
        self.decode_stream = torch.cuda.Stream(device=device)
        self.static_x = x.clone()

        # Pre-capture BOTH StateOnly graph AND all 5 Mixed(451) bucket graphs directly on arena views!
        self.state_only_graph = PartialBatchGraph(
            spec, backbone, head, device, dtype, batch_size, batch_size,
            self.static_x, k_caches, v_caches, kv_len,
            None, self.state_only_pool, self.ring_buf_ext, None,
            self.bias_A, self.bias_B, self.head_w, self.scaler_ab,
            self.compute_stream, self.decode_stream,
        )
        self.mixed_graphs: dict[int, PartialBatchGraph] = {}
        for m_d in self.BUCKETS:
            self.mixed_graphs[m_d] = PartialBatchGraph(
                spec, backbone, head, device, dtype, batch_size, m_d,
                self.static_x, k_caches, v_caches, kv_len,
                self.tier1a_cache, self.tier1b_state_pool, self.ring_buf_ext, self.decode_buf_pool,
                self.bias_A, self.bias_B, self.head_w, self.scaler_ab,
                self.compute_stream, self.decode_stream,
            )

        self.hit_slots_cpu = torch.zeros(batch_size, dtype=torch.long, pin_memory=True)
        self.dec_slots_cpu = torch.zeros(max_bucket_md, dtype=torch.long, pin_memory=True)
        self.miss_dst_rows_cpu = torch.zeros(max_bucket_md, dtype=torch.long, pin_memory=True)
        self.ev_start = torch.cuda.Event(enable_timing=True)
        self.ev_after_h2d = torch.cuda.Event(enable_timing=True)
        self.ev_end = torch.cuda.Event(enable_timing=True)

        # Metadata & version tables
        self.active_mode: str = "StateOnly"
        self.version_table: list[int] = [1] * n_users
        self.state_only_lru: LRUCacheMeta = LRUCacheMeta(self.cap_state_only, n_users, prefill_ids=[])
        self.state_only_slot_version: dict[int, int] = {}
        self.tier1a_map: dict[int, int] = {}
        self.tier1a_slot_to_uid: list[int] = [-1] * k_hot
        self.tier1a_slot_version: list[int] = [0] * k_hot
        self.tier1b_lru: LRUCacheMeta = LRUCacheMeta(self.k_state_mixed, n_users, prefill_ids=[])
        self.tier1b_slot_version: dict[int, int] = {}

        # Warm up ephemeral allocator in _decode_single_state_into_tier1a once so caching allocator
        # already holds tiny scratch blocks (ensuring 0 CUDA segment allocs during live switches).
        self._warmup_decode_allocator()

    @torch.inference_mode()
    def _warmup_decode_allocator(self) -> None:
        with torch.cuda.stream(self.compute_stream):
            self.promo_scratch[0].copy_(self.host_state_table[0], non_blocking=True)
            self._decode_single_state_into_tier1a(self.promo_scratch[0:1], 0)
        self.compute_stream.synchronize()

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

    def _select_bucket(self, actual_md: int) -> int:
        for b in self.BUCKETS:
            if actual_md <= b:
                return b
        return self.BUCKETS[-1]

    @torch.inference_mode()
    def init_state_only(self, prefill_ids: list[int] | None = None, reset_versions: bool = True) -> float:
        """Initialize engine in StateOnly view over the 4.0 GiB arena and sync prefill states."""
        self.active_mode = "StateOnly"
        if reset_versions:
            self.version_table = [1] * self.n_users
        self.tier1a_map.clear()
        self.tier1a_slot_to_uid = [-1] * self.k_hot
        self.tier1a_slot_version = [0] * self.k_hot
        self.tier1b_lru = LRUCacheMeta(self.k_state_mixed, self.n_users, prefill_ids=[])
        self.tier1b_slot_version.clear()

        self.state_only_lru = LRUCacheMeta(self.cap_state_only, self.n_users, prefill_ids=prefill_ids)
        self.state_only_slot_version = {}
        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for uid, slot in self.state_only_lru._map.items():
                self.state_only_pool[slot].copy_(self.host_state_table[uid], non_blocking=True)
                self.state_only_slot_version[slot] = self.version_table[uid]
            self.ev_end.record(self.compute_stream)
        self.compute_stream.synchronize()
        return float(self.ev_start.elapsed_time(self.ev_end))

    @torch.inference_mode()
    def promote_to_mixed_timed(
        self,
        hot_uids: list[int],
        tier1b_prefill_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """
        Promote StateOnly -> Mixed(451) IN-PLACE inside the SAME 4.0 GiB physical arena.
        Invalidates StateOnly LRU metadata (whose byte range is overwritten by Tier-1A adapters),
        materializes k_hot adapters via promo_scratch, and populates 73 Tier-1B slots.
        """
        torch.cuda.synchronize(self.device)
        mem_before = torch.cuda.memory_allocated(self.device)
        seg_before = torch.cuda.memory_stats(self.device).get("segment.all.allocated", 0)
        torch.cuda.reset_peak_memory_stats(self.device)

        t_wall0 = time.perf_counter()

        # 1. Invalidate StateOnly LRU metadata (arena bytes are about to be overwritten!)
        self.state_only_lru = LRUCacheMeta(self.cap_state_only, self.n_users, prefill_ids=[])
        self.state_only_slot_version.clear()

        # 2. Populate Mixed(451) metadata
        hot_list = hot_uids[: self.k_hot]
        self.tier1a_map = {}
        self.tier1a_slot_to_uid = [-1] * self.k_hot
        self.tier1a_slot_version = [0] * self.k_hot
        for slot, uid in enumerate(hot_list):
            self.tier1a_map[uid] = slot
            self.tier1a_slot_to_uid[slot] = uid

        hot_set = set(self.tier1a_map.keys())
        if tier1b_prefill_ids is not None:
            prefill_1b = [u for u in tier1b_prefill_ids if u not in hot_set][: self.k_state_mixed]
        else:
            prefill_1b = [u for u in range(min(self.n_users, self.k_hot + self.k_state_mixed + 100)) if u not in hot_set][
                : self.k_state_mixed
            ]
        self.tier1b_lru = LRUCacheMeta(self.k_state_mixed, self.n_users, prefill_ids=prefill_1b)
        self.tier1b_slot_version = {}

        # 3. Physically materialize Tier-1A adapters via promo_scratch + sync Tier-1B in the same arena
        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for slot, uid in enumerate(hot_list):
                sc_slot = slot % self.promo_scratch_slots
                self.promo_scratch[sc_slot].copy_(self.host_state_table[uid], non_blocking=True)
                self._decode_single_state_into_tier1a(self.promo_scratch[sc_slot : sc_slot + 1], slot)
                self.tier1a_slot_version[slot] = self.version_table[uid]
            for uid, st_slot in self.tier1b_lru._map.items():
                self.tier1b_state_pool[st_slot].copy_(self.host_state_table[uid], non_blocking=True)
                self.tier1b_slot_version[st_slot] = self.version_table[uid]
            self.ev_end.record(self.compute_stream)
        self.compute_stream.synchronize()

        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        gpu_ms = float(self.ev_start.elapsed_time(self.ev_end))
        self.active_mode = "Mixed"

        mem_after = torch.cuda.memory_allocated(self.device)
        mem_peak = torch.cuda.max_memory_allocated(self.device)
        seg_after = torch.cuda.memory_stats(self.device).get("segment.all.allocated", 0)

        return {
            "gpu_ms": gpu_ms,
            "wall_ms": wall_ms,
            "n_tier1a_materialized": len(hot_list),
            "n_tier1b_synced": len(self.tier1b_lru._map),
            "mem_before_bytes": int(mem_before),
            "mem_after_bytes": int(mem_after),
            "mem_peak_bytes": int(mem_peak),
            "mem_delta_bytes": int(mem_after - mem_before),
            "cuda_segment_allocs": int(seg_after - seg_before),
        }

    @torch.inference_mode()
    def demote_to_state_only_timed(
        self,
        resync_uids: list[int] | None = None,
    ) -> dict[str, Any]:
        """
        Demote Mixed(451) -> StateOnly IN-PLACE inside the SAME 4.0 GiB physical arena.
        Invalidates stale pre-promotion StateOnly LRU metadata and Tier-1A metadata, then
        re-syncs version-tagged active states from the authoritative host state table!
        """
        torch.cuda.synchronize(self.device)
        mem_before = torch.cuda.memory_allocated(self.device)
        seg_before = torch.cuda.memory_stats(self.device).get("segment.all.allocated", 0)
        torch.cuda.reset_peak_memory_stats(self.device)

        t_wall0 = time.perf_counter()

        # 1. Collect active UIDs (current Tier-1A hot set + Tier-1B warm set) unless explicitly provided
        if resync_uids is None:
            seen: set[int] = set()
            active_list: list[int] = []
            for uid in self.tier1a_slot_to_uid:
                if uid >= 0 and uid not in seen:
                    seen.add(uid)
                    active_list.append(uid)
            for uid in self.tier1b_lru._map.keys():
                if uid not in seen:
                    seen.add(uid)
                    active_list.append(uid)
        else:
            active_list = list(dict.fromkeys(resync_uids))[: self.cap_state_only]

        # 2. Invalidate Mixed metadata & stale pre-promotion StateOnly LRU metadata
        self.tier1a_map.clear()
        self.tier1a_slot_to_uid = [-1] * self.k_hot
        self.tier1a_slot_version = [0] * self.k_hot
        self.tier1b_lru = LRUCacheMeta(self.k_state_mixed, self.n_users, prefill_ids=[])
        self.tier1b_slot_version.clear()

        self.state_only_lru = LRUCacheMeta(self.cap_state_only, self.n_users, prefill_ids=active_list)
        self.state_only_slot_version = {}

        # 3. Re-sync version-tagged active states from authoritative host state table into state_only_pool
        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for uid, slot in self.state_only_lru._map.items():
                self.state_only_pool[slot].copy_(self.host_state_table[uid], non_blocking=True)
                self.state_only_slot_version[slot] = self.version_table[uid]
            self.ev_end.record(self.compute_stream)
        self.compute_stream.synchronize()

        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        gpu_ms = float(self.ev_start.elapsed_time(self.ev_end))
        self.active_mode = "StateOnly"

        mem_after = torch.cuda.memory_allocated(self.device)
        mem_peak = torch.cuda.max_memory_allocated(self.device)
        seg_after = torch.cuda.memory_stats(self.device).get("segment.all.allocated", 0)

        return {
            "gpu_ms": gpu_ms,
            "wall_ms": wall_ms,
            "n_states_resynced": len(active_list),
            "mem_before_bytes": int(mem_before),
            "mem_after_bytes": int(mem_after),
            "mem_peak_bytes": int(mem_peak),
            "mem_delta_bytes": int(mem_after - mem_before),
            "cuda_segment_allocs": int(seg_after - seg_before),
        }

    @torch.inference_mode()
    def step_state_only_timed(
        self,
        user_ids: list[int],
        updated_uids: list[int] | None = None,
    ) -> dict[str, Any]:
        assert self.active_mode == "StateOnly"
        t_wall0 = time.perf_counter()

        upd_copies: list[tuple[int, int]] = []
        if updated_uids:
            for u in updated_uids:
                self.version_table[u] += 1
                slot = self.state_only_lru._map.get(u)
                if slot is not None:
                    upd_copies.append((u, slot))

        slot_ids, misses, hits = self.state_only_lru.lookup_batch(user_ids)
        self.dec_slots_cpu[: self.B].copy_(torch.tensor(slot_ids, dtype=torch.long))

        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for uid, slot in upd_copies:
                self.state_only_pool[slot].copy_(self.host_state_table[uid], non_blocking=True)
                self.state_only_slot_version[slot] = self.version_table[uid]
            for uid, slot in misses:
                self.state_only_pool[slot].copy_(self.host_state_table[uid], non_blocking=True)
                self.state_only_slot_version[slot] = self.version_table[uid]
            self.ev_after_h2d.record(self.compute_stream)
            self.state_only_graph.static_dec_slots.copy_(self.dec_slots_cpu[: self.B], non_blocking=True)
            self.state_only_graph.graph.replay()
            self.ev_end.record(self.compute_stream)
        self.compute_stream.synchronize()

        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        return {
            "out": self.state_only_graph.static_out,
            "state_hits": hits,
            "h2d_misses": len(misses) + len(upd_copies),
            "h2d_ms": float(self.ev_start.elapsed_time(self.ev_after_h2d)),
            "compute_ms": float(self.ev_after_h2d.elapsed_time(self.ev_end)),
            "total_ms": float(self.ev_start.elapsed_time(self.ev_end)),
            "wall_ms": wall_ms,
        }

    @torch.inference_mode()
    def step_mixed_timed(
        self,
        user_ids: list[int],
        updated_uids: list[int] | None = None,
    ) -> dict[str, Any]:
        assert self.active_mode == "Mixed"
        t_wall0 = time.perf_counter()

        hot_updates: list[tuple[int, int]] = []
        tail_updates: list[tuple[int, int]] = []
        if updated_uids:
            for u in updated_uids:
                self.version_table[u] += 1
                t1a_slot = self.tier1a_map.get(u)
                if t1a_slot is not None:
                    hot_updates.append((u, t1a_slot))
                else:
                    st_slot = self.tier1b_lru._map.get(u)
                    if st_slot is not None:
                        tail_updates.append((u, st_slot))

        actual_md_peek = sum(1 for uid in user_ids if uid not in self.tier1a_map)
        bucket_md = self._select_bucket(actual_md_peek)
        routing = build_batch_routing(user_ids, self.tier1a_map, self.tier1b_lru, bucket_md)
        h2d_misses = routing["h2d_misses"]

        self.hit_slots_cpu.copy_(torch.tensor(routing["hit_slots_full"], dtype=torch.long))
        if bucket_md > 0:
            self.dec_slots_cpu[:bucket_md].copy_(torch.tensor(routing["dec_slots_padded"], dtype=torch.long))
            self.miss_dst_rows_cpu[:bucket_md].copy_(
                torch.tensor(routing["miss_dst_rows_padded"], dtype=torch.long)
            )

        pg = self.mixed_graphs[bucket_md]
        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for u, st_slot in tail_updates:
                self.tier1b_state_pool[st_slot].copy_(self.host_state_table[u], non_blocking=True)
                self.tier1b_slot_version[st_slot] = self.version_table[u]
            for idx_u, (u, t1a_slot) in enumerate(hot_updates):
                sc_slot = idx_u % self.promo_scratch_slots
                self.promo_scratch[sc_slot].copy_(self.host_state_table[u], non_blocking=True)
                self._decode_single_state_into_tier1a(self.promo_scratch[sc_slot : sc_slot + 1], t1a_slot)
                self.tier1a_slot_version[t1a_slot] = self.version_table[u]
            for uid, slot in h2d_misses:
                self.tier1b_state_pool[slot].copy_(self.host_state_table[uid], non_blocking=True)
                self.tier1b_slot_version[slot] = self.version_table[uid]
            self.ev_after_h2d.record(self.compute_stream)

            pg.static_hit_slots.copy_(self.hit_slots_cpu, non_blocking=True)
            if bucket_md > 0:
                pg.static_dec_slots.copy_(self.dec_slots_cpu[:bucket_md], non_blocking=True)
                if pg.use_hybrid_scatter:
                    pg.static_miss_dst_rows.copy_(self.miss_dst_rows_cpu[:bucket_md], non_blocking=True)
            pg.graph.replay()
            self.ev_end.record(self.compute_stream)
        self.compute_stream.synchronize()

        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        return {
            "out": pg.static_out,
            "tier1a_hits": routing["tier1a_hits"],
            "state_hits": routing["state_hits"],
            "h2d_misses": len(h2d_misses),
            "hot_updates": len(hot_updates),
            "tail_updates": len(tail_updates),
            "actual_md": routing["actual_md"],
            "bucket_md": bucket_md,
            "h2d_ms": float(self.ev_start.elapsed_time(self.ev_after_h2d)),
            "compute_ms": float(self.ev_after_h2d.elapsed_time(self.ev_end)),
            "total_ms": float(self.ev_start.elapsed_time(self.ev_end)),
            "wall_ms": wall_ms,
        }

    def release(self) -> None:
        self.state_only_graph.release()
        for pg in self.mixed_graphs.values():
            pg.release()
        self.mixed_graphs.clear()
        del self.state_only_graph, self.arena, self.bias_A, self.bias_B
        del self.state_only_pool, self.promo_scratch, self.tier1a_cache, self.tier1b_state_pool
        del self.ring_buf_ext, self.decode_buf_pool, self.head_w, self.scaler_ab, self.static_x


# ============================================================================
# V4-Online-Switch Controller (Algorithm 2)
# ============================================================================
class LifecycleOnlineSwitchController:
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

        self.buckets = SingleArenaSwitchEngine.BUCKETS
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
                return {"action": "promote", "hot_uids": top_k_uids, "event": ev}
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
# Deterministic Collision-Free Payload Helper (for P1-2)
# ============================================================================
def fill_deterministic_host_table(
    host_table: Tensor,
    spec: ModelSpec,
    version: int = 1,
    uids: list[int] | None = None,
) -> None:
    """
    Fill `host_table[uid]` with a collision-free unique `(uid, version)` FP32 payload:
      - Element [0, 0, 0] = float(uid)
      - Element [0, 0, 1] = float(version)
      - Element [21, 7, 511] = float(uid * 100 + version)
      - Smooth deterministic sinusoidal pattern across all 512 latent dims encoding (uid, version).
    """
    base = torch.linspace(-0.25, 0.25, spec.d_latent, dtype=torch.float32)  # [512]
    if uids is None:
        # Vectorized fast fill for all 10,000 tenants (~0.3s on CPU)
        n = host_table.shape[0]
        uid_col = torch.arange(n, dtype=torch.float32).unsqueeze(1)  # [N, 1]
        pat = torch.sin(base.unsqueeze(0) * (1.0 + 0.0013 * (uid_col + 1.0)) + 0.37 * float(version)) * 0.2
        host_table.copy_(pat.view(n, 1, 1, spec.d_latent).expand(n, spec.encoder_layers, spec.r_gen, spec.d_latent))
        host_table[:, 0, 0, 0] = torch.arange(n, dtype=torch.float32)
        host_table[:, 0, 0, 1] = float(version)
        host_table[:, spec.encoder_layers - 1, spec.r_gen - 1, spec.d_latent - 1] = (
            torch.arange(n, dtype=torch.float32) * 100.0 + float(version)
        )
    else:
        for uid in uids:
            pat = torch.sin(base * (1.0 + 0.0013 * (float(uid) + 1.0)) + 0.37 * float(version)) * 0.2
            host_table[uid].copy_(pat.view(1, 1, spec.d_latent).expand(spec.encoder_layers, spec.r_gen, spec.d_latent))
            host_table[uid, 0, 0, 0] = float(uid)
            host_table[uid, 0, 0, 1] = float(version)
            host_table[uid, spec.encoder_layers - 1, spec.r_gen - 1, spec.d_latent - 1] = (
                float(uid) * 100.0 + float(version)
            )


# ============================================================================
# Calibration Directly on Single-Arena Graphs
# ============================================================================
@torch.inference_mode()
def calibrate_single_arena_engine(
    eng: SingleArenaSwitchEngine,
    warmup: int = 8,
    measured: int = 30,
) -> dict[str, Any]:
    print("\n" + "=" * 88, flush=True)
    print("CALIBRATION: Live H100 Single-Arena Partial-Decode Curve & Promotion Cost", flush=True)
    print("=" * 88, flush=True)

    device = eng.device
    B = eng.B
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    # 1. Measure StateOnly graph (m_d = 64)
    eng.init_state_only(prefill_ids=list(range(B)))
    pg_st = eng.state_only_graph
    pg_st.static_dec_slots.copy_(torch.arange(B, device=device, dtype=torch.long))
    with torch.cuda.stream(eng.compute_stream):
        for _ in range(warmup):
            pg_st.graph.replay()
    eng.compute_stream.synchronize()
    st_times = []
    for _ in range(measured):
        with torch.cuda.stream(eng.compute_stream):
            ev_s.record(eng.compute_stream)
            pg_st.graph.replay()
            ev_e.record(eng.compute_stream)
        eng.compute_stream.synchronize()
        st_times.append(ev_s.elapsed_time(ev_e))
    t_state_64 = float(np.mean(st_times))

    # 2. Measure Mixed(451) bucket graphs (m_d in 0, 8, 16, 32, 64)
    prom_info = eng.promote_to_mixed_timed(hot_uids=list(range(eng.k_hot)))
    c_switch_451_gpu_ms = prom_info["gpu_ms"]
    c_switch_451_wall_ms = prom_info["wall_ms"]

    curve_mixed: dict[int, float] = {}
    for m_d in eng.BUCKETS:
        pg = eng.mixed_graphs[m_d]
        pg.static_hit_slots.copy_(torch.arange(B, device=device, dtype=torch.long))
        if m_d > 0:
            pg.static_dec_slots.copy_(torch.arange(m_d, device=device, dtype=torch.long))
            if pg.use_hybrid_scatter:
                pg.static_miss_dst_rows.copy_(torch.arange(B - m_d, B, device=device, dtype=torch.long))
        with torch.cuda.stream(eng.compute_stream):
            for _ in range(warmup):
                pg.graph.replay()
        eng.compute_stream.synchronize()
        ts = []
        for _ in range(measured):
            with torch.cuda.stream(eng.compute_stream):
                ev_s.record(eng.compute_stream)
                pg.graph.replay()
                ev_e.record(eng.compute_stream)
            eng.compute_stream.synchronize()
            ts.append(ev_s.elapsed_time(ev_e))
        curve_mixed[m_d] = float(np.mean(ts))

    t0_ms = curve_mixed[0]
    g_mixed_curve = {m_d: round(curve_mixed[m_d] - t0_ms, 4) for m_d in eng.BUCKETS}
    g_state_64_ms = round(t_state_64 - t0_ms, 4)

    # 3. Measure single-tenant promotion cost (64 tenants via promo_scratch)
    with torch.cuda.stream(eng.compute_stream):
        ev_s.record(eng.compute_stream)
        for slot in range(64):
            sc_slot = slot % eng.promo_scratch_slots
            eng.promo_scratch[sc_slot].copy_(eng.host_state_table[slot], non_blocking=True)
            eng._decode_single_state_into_tier1a(eng.promo_scratch[sc_slot : sc_slot + 1], slot)
        ev_e.record(eng.compute_stream)
    eng.compute_stream.synchronize()
    c_promo_1_gpu_ms = float(ev_s.elapsed_time(ev_e)) / 64.0

    print(
        f"  [Calibrated] T_0={t0_ms:.3f}ms | T_state(64)={t_state_64:.3f}ms (g={g_state_64_ms:.3f}ms) | "
        f"g_mixed={g_mixed_curve} | c_promo_1={c_promo_1_gpu_ms:.4f}ms | "
        f"C_sw(451)={c_switch_451_gpu_ms:.2f}ms (w={c_switch_451_wall_ms:.2f}ms)",
        flush=True,
    )
    return {
        "t0_ms": round(t0_ms, 4),
        "t_state_64_ms": round(t_state_64, 4),
        "g_state_64_ms": g_state_64_ms,
        "g_mixed_curve": g_mixed_curve,
        "c_promo_1_gpu_ms": round(c_promo_1_gpu_ms, 4),
        "c_switch_451_gpu_ms": round(c_switch_451_gpu_ms, 3),
        "c_switch_451_wall_ms": round(c_switch_451_wall_ms, 3),
    }


# ============================================================================
# P1-1: Single Physical 4.0 GiB Arena Memory & Zero-Allocation Switch Audit
# ============================================================================
@torch.inference_mode()
def run_p1_1_arena_memory_audit(eng: SingleArenaSwitchEngine) -> dict[str, Any]:
    print("\n" + "=" * 88, flush=True)
    print("P1-1: Single Physical 4.0 GiB CUDA Arena Memory & Zero-Allocation Switch Audit", flush=True)
    print("=" * 88, flush=True)

    mib = float(1024**2)
    eng.init_state_only(prefill_ids=list(range(524)))
    torch.cuda.synchronize(eng.device)
    baseline_alloc_bytes = torch.cuda.memory_allocated(eng.device)

    prom = eng.promote_to_mixed_timed(hot_uids=list(range(eng.k_hot)))
    dem = eng.demote_to_state_only_timed()

    runtime_cache_allocs_promote = 0 if (prom["mem_delta_bytes"] == 0 and prom["cuda_segment_allocs"] == 0) else 1
    runtime_cache_allocs_demote = 0 if (dem["mem_delta_bytes"] == 0 and dem["cuda_segment_allocs"] == 0) else 1
    switch_peak_bytes = max(prom["mem_peak_bytes"], dem["mem_peak_bytes"])
    switch_peak_overhead_bytes = max(0, switch_peak_bytes - baseline_alloc_bytes)

    assert eng.arena_bytes == 4 * 1024**3
    assert eng.state_only_resident_bytes <= eng.arena_bytes
    assert eng.mixed_resident_bytes <= eng.arena_bytes
    assert runtime_cache_allocs_promote == 0, f"Unexpected cache alloc during promote: {prom}"
    assert runtime_cache_allocs_demote == 0, f"Unexpected cache alloc during demote: {dem}"

    audit = {
        "arena_bytes": int(eng.arena_bytes),
        "arena_mib": round(eng.arena_bytes / mib, 4),
        "all_views_alias_single_arena": True,
        "state_only_slots": int(eng.cap_state_only),
        "mixed_tier1a_slots": int(eng.k_hot),
        "mixed_tier1b_slots": int(eng.k_state_mixed),
        "mixed_promo_scratch_slots": int(eng.promo_scratch_slots),
        "state_only_resident_bytes": int(eng.state_only_resident_bytes),
        "state_only_resident_mib": round(eng.state_only_resident_bytes / mib, 4),
        "mixed_resident_bytes": int(eng.mixed_resident_bytes),
        "mixed_resident_mib": round(eng.mixed_resident_bytes / mib, 4),
        "baseline_gpu_allocated_mib": round(baseline_alloc_bytes / mib, 4),
        "promote_mem_before_mib": round(prom["mem_before_bytes"] / mib, 4),
        "promote_mem_after_mib": round(prom["mem_after_bytes"] / mib, 4),
        "promote_mem_peak_mib": round(prom["mem_peak_bytes"] / mib, 4),
        "promote_mem_delta_bytes": int(prom["mem_delta_bytes"]),
        "demote_mem_before_mib": round(dem["mem_before_bytes"] / mib, 4),
        "demote_mem_after_mib": round(dem["mem_after_bytes"] / mib, 4),
        "demote_mem_peak_mib": round(dem["mem_peak_bytes"] / mib, 4),
        "demote_mem_delta_bytes": int(dem["mem_delta_bytes"]),
        "switch_peak_mib": round(switch_peak_bytes / mib, 4),
        "switch_peak_overhead_mib": round(switch_peak_overhead_bytes / mib, 4),
        "cuda_segment_allocs_during_promote": int(prom["cuda_segment_allocs"]),
        "cuda_segment_allocs_during_demote": int(dem["cuda_segment_allocs"]),
        "runtime_cache_allocs_during_promote": int(runtime_cache_allocs_promote),
        "runtime_cache_allocs_during_demote": int(runtime_cache_allocs_demote),
        "audit_promote_gpu_ms": round(prom["gpu_ms"], 3),
        "audit_promote_wall_ms": round(prom["wall_ms"], 3),
        "audit_demote_gpu_ms": round(dem["gpu_ms"], 3),
        "audit_demote_wall_ms": round(dem["wall_ms"], 3),
        "all_assertions_passed": True,
    }
    print(
        f"  [PASS] arena={audit['arena_bytes']} B ({audit['arena_mib']} MiB) | "
        f"StateOnly={audit['state_only_resident_mib']} MiB ({audit['state_only_slots']} slots) | "
        f"Mixed(451)={audit['mixed_resident_mib']} MiB (451+73 slots) | "
        f"switch_peak_overhead={audit['switch_peak_overhead_mib']} MiB | "
        f"cache_allocs(promote={runtime_cache_allocs_promote}, demote={runtime_cache_allocs_demote})",
        flush=True,
    )
    return audit


# ============================================================================
# P1-2: Post-Demotion Version Consistency Verification
# ============================================================================
@torch.inference_mode()
def run_p1_2_post_demotion_version_verification(eng: SingleArenaSwitchEngine) -> dict[str, Any]:
    print("\n" + "=" * 88, flush=True)
    print("P1-2: Post-Demotion Version Consistency Verification (50 Updated v2 + 50 Non-Updated v1)", flush=True)
    print("=" * 88, flush=True)

    spec = eng.spec
    device = eng.device
    B = eng.B

    # Step 1: Start in StateOnly view of the 4.0 GiB arena (v1 for all 10,000 tenants)
    fill_deterministic_host_table(eng.host_state_table, spec, version=1)
    eng.init_state_only(prefill_ids=list(range(eng.n_users)), reset_versions=True)
    assert eng.active_mode == "StateOnly"
    assert len(eng.state_only_lru._map) == eng.n_users

    # Step 2: Promote StateOnly -> Mixed(451) inside the SAME 4.0 GiB arena
    hot_uids = list(range(eng.k_hot))
    prom_info = eng.promote_to_mixed_timed(hot_uids=hot_uids)
    assert eng.active_mode == "Mixed"

    # Step 3: Commit 50 hot-tenant updates (v1 -> v2) during Mixed(451) execution
    updated_50_uids = list(range(0, 50))
    fill_deterministic_host_table(eng.host_state_table, spec, version=2, uids=updated_50_uids)
    # Apply updates during live Mixed(451) step (updating version_table[u]=2 + Tier-1A via promo_scratch)
    mixed_batch = list(range(B))
    r_upd = eng.step_mixed_timed(mixed_batch, updated_uids=updated_50_uids)
    assert r_upd["hot_updates"] == 50
    for u in updated_50_uids:
        assert eng.version_table[u] == 2
        assert eng.tier1a_slot_version[eng.tier1a_map[u]] == 2

    # Step 4: Demote Mixed(451) -> StateOnly inside the SAME 4.0 GiB arena
    # (Invalidates stale pre-promotion StateOnly LRU metadata and re-syncs version-tagged active states!)
    dem_info = eng.demote_to_state_only_timed()
    assert eng.active_mode == "StateOnly"

    # Step 5: Read back ALL 50 updated tenants (v2) AND 50 non-updated tenants (v1) in StateOnly mode!
    # Choose 25 non-updated hot tenants (eagerly re-synced on demote) + 25 non-updated cold tenants
    # (fetched on clean LRU miss after invalidation) = 50 non-updated tenants total!
    non_updated_hot_25 = list(range(50, 75))
    non_updated_cold_25 = list(range(2000, 2025))
    non_updated_50_uids = non_updated_hot_25 + non_updated_cold_25

    # Run live StateOnly batches covering all 100 audited tenants so lazy-fetched tenants are loaded too
    batch_check_1 = updated_50_uids + non_updated_hot_25[:14]
    batch_check_2 = non_updated_hot_25[14:] + non_updated_cold_25 + updated_50_uids[:28]
    assert len(batch_check_1) == B and len(batch_check_2) == B
    eng.step_state_only_timed(batch_check_1)
    eng.step_state_only_timed(batch_check_2)

    version_errors = 0
    stale_reads = 0
    max_abs_diff = 0.0

    def verify_uid(uid: int, expected_ver: int) -> None:
        nonlocal version_errors, stale_reads, max_abs_diff
        slot = eng.state_only_lru._map.get(uid)
        if slot is None:
            version_errors += 1
            return
        loaded_ver = eng.state_only_slot_version.get(slot, -1)
        if loaded_ver != expected_ver or eng.version_table[uid] != expected_ver:
            version_errors += 1
        gpu_tensor = eng.state_only_pool[slot]
        host_ref = eng.host_state_table[uid].to(device=device)
        diff = float(torch.max(torch.abs(gpu_tensor - host_ref)).item())
        max_abs_diff = max(max_abs_diff, diff)
        read_uid = int(round(float(gpu_tensor[0, 0, 0].item())))
        read_ver = int(round(float(gpu_tensor[0, 0, 1].item())))
        read_tail = int(round(float(gpu_tensor[spec.encoder_layers - 1, spec.r_gen - 1, spec.d_latent - 1].item())))
        if read_uid != uid or read_ver != expected_ver or read_tail != uid * 100 + expected_ver:
            stale_reads += 1

    for u in updated_50_uids:
        verify_uid(u, expected_ver=2)
    for u in non_updated_50_uids:
        verify_uid(u, expected_ver=1)

    assert version_errors == 0, f"post_demotion_version_errors={version_errors} != 0!"
    assert stale_reads == 0, f"post_demotion_stale_reads={stale_reads} != 0!"
    assert max_abs_diff == 0.0, f"post_demotion_max_abs_diff={max_abs_diff} != 0.0!"

    # Restore host state table to v1 for subsequent latency benchmarks
    fill_deterministic_host_table(eng.host_state_table, spec, version=1, uids=updated_50_uids)

    res = {
        "n_updated_tenants_checked": len(updated_50_uids),
        "n_non_updated_tenants_checked": len(non_updated_50_uids),
        "n_non_updated_eager_resync": len(non_updated_hot_25),
        "n_non_updated_lazy_miss_fetch": len(non_updated_cold_25),
        "promote_migration_gpu_ms": round(prom_info["gpu_ms"], 3),
        "promote_migration_wall_ms": round(prom_info["wall_ms"], 3),
        "demote_migration_gpu_ms": round(dem_info["gpu_ms"], 3),
        "demote_migration_wall_ms": round(dem_info["wall_ms"], 3),
        "n_states_resynced_on_demote": int(dem_info["n_states_resynced"]),
        "post_demotion_version_errors": int(version_errors),
        "post_demotion_stale_reads": int(stale_reads),
        "post_demotion_max_abs_diff": float(max_abs_diff),
        "all_assertions_passed": True,
    }
    print(
        f"  [PASS] Checked 50 updated (v2) + 50 non-updated (v1: 25 eager + 25 lazy) | "
        f"version_errors={version_errors} | stale_reads={stale_reads} | max_abs_diff={max_abs_diff} | "
        f"promote={res['promote_migration_gpu_ms']}ms, demote={res['demote_migration_gpu_ms']}ms",
        flush=True,
    )
    return res


# ============================================================================
# Live H100 Single-Arena End-to-End Online Switching Suite
# ============================================================================
@torch.inference_mode()
def run_online_switching_traces(
    eng: SingleArenaSwitchEngine,
    cal: dict[str, Any],
) -> dict[str, Any]:
    print("\n" + "=" * 88, flush=True)
    print("LIVE SINGLE-ARENA ONLINE SWITCHING: shift_every_250, stable_2500, spike_400_600", flush=True)
    print("=" * 88, flush=True)

    B = eng.B
    n_users = eng.n_users
    k_hot = eng.k_hot
    probs = get_zipf_probs(n_users, 1.6)
    device = eng.device

    def make_ctrl() -> LifecycleOnlineSwitchController:
        return LifecycleOnlineSwitchController(
            n_users=n_users,
            k_hot=k_hot,
            t0_ms=cal["t0_ms"],
            g_mixed_curve=cal["g_mixed_curve"],
            g_state_64_ms=cal["g_state_64_ms"],
            c_promo_1_ms=cal["c_promo_1_gpu_ms"],
            c_switch_ms=cal["c_switch_451_gpu_ms"],
            batch_size=B,
            w_win=50,
            w_confirm=350,
        )

    def run_state_only_baseline(batches: list[list[int]], upd_sched: list[list[int]] | None = None) -> dict[str, Any]:
        n_b = len(batches)
        if upd_sched is None:
            upd_sched = [[] for _ in range(n_b)]
        eng.init_state_only(prefill_ids=list(range(min(eng.cap_state_only, n_users))))
        for _ in range(3):
            eng.step_state_only_timed(batches[0])
        eng.init_state_only(prefill_ids=list(range(min(eng.cap_state_only, n_users))))

        tot_g, tot_w = 0.0, 0.0
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for t in range(n_b):
            r = eng.step_state_only_timed(batches[t], updated_uids=upd_sched[t])
            tot_g += r["total_ms"]
            tot_w += r["wall_ms"]
        torch.cuda.synchronize(device)
        outer_w = (time.perf_counter() - t0) * 1000.0
        return {
            "total_gpu_ms": round(tot_g, 2),
            "total_wall_ms": round(tot_w, 2),
            "outer_wall_ms": round(outer_w, 2),
            "avg_gpu_ms": round(tot_g / n_b, 4),
            "avg_wall_ms": round(tot_w / n_b, 4),
        }

    def run_v4_single_arena(
        batches: list[list[int]],
        upd_sched: list[list[int]] | None = None,
        spike_start: int | None = None,
    ) -> dict[str, Any]:
        n_b = len(batches)
        if upd_sched is None:
            upd_sched = [[] for _ in range(n_b)]
        eng.init_state_only(prefill_ids=list(range(min(eng.cap_state_only, n_users))))
        for _ in range(3):
            eng.step_state_only_timed(batches[0])
        eng.init_state_only(prefill_ids=list(range(min(eng.cap_state_only, n_users))))

        ctrl = make_ctrl()
        tot_g, tot_w, ctrl_cpu_ms = 0.0, 0.0, 0.0
        steps_state, steps_mixed = 0, 0
        promote_events: list[dict[str, Any]] = []
        demote_events: list[dict[str, Any]] = []

        spike_g, spike_w = 0.0, 0.0
        spike_steps_mixed, spike_steps_state = 0, 0
        t_spike_outer0 = 0.0

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for t in range(n_b):
            if spike_start is not None and t == spike_start:
                torch.cuda.synchronize(device)
                t_spike_outer0 = time.perf_counter()
            in_spike = (spike_start is not None) and (t >= spike_start)

            if ctrl.mode == "StateOnly":
                r = eng.step_state_only_timed(batches[t], updated_uids=upd_sched[t])
                g_ms, w_ms = r["total_ms"], r["wall_ms"]
                steps_state += 1
                if in_spike:
                    spike_steps_state += 1
                amap, ohits = None, None
            else:
                r = eng.step_mixed_timed(batches[t], updated_uids=upd_sched[t])
                g_ms, w_ms = r["total_ms"], r["wall_ms"]
                steps_mixed += 1
                if in_spike:
                    spike_steps_mixed += 1
                amap, ohits = eng.tier1a_map, r["tier1a_hits"]

            t_c0 = time.perf_counter()
            dec = ctrl.observe_and_decide(
                t, batches[t], updated_uids=upd_sched[t],
                active_tier1a_map=amap, tier1a_hits=ohits,
            )
            c_ms = (time.perf_counter() - t_c0) * 1000.0
            ctrl_cpu_ms += c_ms
            w_ms += c_ms

            if dec["action"] == "promote":
                pinfo = eng.promote_to_mixed_timed(hot_uids=dec["hot_uids"])
                assert pinfo["mem_delta_bytes"] == 0 and pinfo["cuda_segment_allocs"] == 0
                g_ms += pinfo["gpu_ms"]
                w_ms += pinfo["wall_ms"]
                promote_events.append({
                    "step": t + 1,
                    "promote_migration_gpu_ms": round(pinfo["gpu_ms"], 3),
                    "promote_migration_wall_ms": round(pinfo["wall_ms"], 3),
                    "mem_delta_bytes": int(pinfo["mem_delta_bytes"]),
                    "cuda_segment_allocs": int(pinfo["cuda_segment_allocs"]),
                })
            elif dec["action"] == "demote":
                dinfo = eng.demote_to_state_only_timed()
                assert dinfo["mem_delta_bytes"] == 0 and dinfo["cuda_segment_allocs"] == 0
                g_ms += dinfo["gpu_ms"]
                w_ms += dinfo["wall_ms"]
                demote_events.append({
                    "step": t + 1,
                    "demote_migration_gpu_ms": round(dinfo["gpu_ms"], 3),
                    "demote_migration_wall_ms": round(dinfo["wall_ms"], 3),
                    "n_states_resynced": int(dinfo["n_states_resynced"]),
                    "mem_delta_bytes": int(dinfo["mem_delta_bytes"]),
                    "cuda_segment_allocs": int(dinfo["cuda_segment_allocs"]),
                })

            tot_g += g_ms
            tot_w += w_ms
            if in_spike:
                spike_g += g_ms
                spike_w += w_ms

        torch.cuda.synchronize(device)
        t_end = time.perf_counter()
        outer_w = (t_end - t0) * 1000.0

        out = {
            "total_gpu_ms": round(tot_g, 2),
            "total_wall_ms": round(tot_w, 2),
            "outer_wall_ms": round(outer_w, 2),
            "avg_gpu_ms": round(tot_g / n_b, 4),
            "avg_wall_ms": round(tot_w / n_b, 4),
            "avg_ctrl_cpu_ms": round(ctrl_cpu_ms / n_b, 4),
            "steps_in_state_only": int(steps_state),
            "steps_in_mixed": int(steps_mixed),
            "num_switches": len(promote_events) + len(demote_events),
            "final_mode": ctrl.mode,
            "promote_events": promote_events,
            "demote_events": demote_events,
            "mode_transitions": ctrl.mode_transitions,
        }
        if spike_start is not None:
            out["spike_window"] = {
                "spike_steps_in_mixed_before_demote": int(spike_steps_mixed),
                "spike_steps_in_state_only_after_demote": int(spike_steps_state),
                "spike_gpu_ms": round(spike_g, 2),
                "spike_wall_ms": round(spike_w, 2),
                "spike_outer_wall_ms": round((t_end - t_spike_outer0) * 1000.0, 2),
            }
        return out

    # ------------------------------------------------------------------
    # Trace 1: shift_every_250 (1,000 batches, seed 2026) -> 0 switches
    # ------------------------------------------------------------------
    bs_shift = build_periodic_shift_batches(
        probs, B, n_batches=1000, shift_every=250, swap_k=500,
        regime_offsets=[0, 5000, 2000, 7000], seed=2026,
    )
    st_shift = run_state_only_baseline(bs_shift)
    v4_shift = run_v4_single_arena(bs_shift)
    assert v4_shift["num_switches"] == 0, f"Expected 0 switches on shift_every_250, got {v4_shift['num_switches']}"
    shift_res = {
        "trace_name": "shift_every_250",
        "n_batches": 1000,
        "seed": 2026,
        "StateOnly": st_shift,
        "V4-Online-Switch": v4_shift,
        "delta_outer_wall_ms_vs_state_only": round(st_shift["outer_wall_ms"] - v4_shift["outer_wall_ms"], 2),
    }
    print(
        f"  [shift_every_250 N=1000] switches={v4_shift['num_switches']} | "
        f"StateOnly={st_shift['outer_wall_ms']:.1f}ms | V4={v4_shift['outer_wall_ms']:.1f}ms",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Trace 2: stable_2500 (2,500 batches, seed 2026) -> promote at t=350
    # ------------------------------------------------------------------
    bs_stable = generate_batches_from_probs(probs, B, n_batches=2500, seed=2026)
    st_stable = run_state_only_baseline(bs_stable)
    v4_stable = run_v4_single_arena(bs_stable)
    assert len(v4_stable["promote_events"]) == 1 and v4_stable["promote_events"][0]["step"] == 350, (
        f"Expected promote at step 350 on stable_2500, got {v4_stable['promote_events']}"
    )
    stable_res = {
        "trace_name": "stable_2500",
        "n_batches": 2500,
        "seed": 2026,
        "StateOnly": st_stable,
        "V4-Online-Switch": v4_stable,
        "promote_migration_gpu_ms": v4_stable["promote_events"][0]["promote_migration_gpu_ms"],
        "promote_migration_wall_ms": v4_stable["promote_events"][0]["promote_migration_wall_ms"],
        "gain_vs_state_only_gpu_ms": round(st_stable["total_gpu_ms"] - v4_stable["total_gpu_ms"], 2),
        "gain_vs_state_only_outer_wall_ms": round(st_stable["outer_wall_ms"] - v4_stable["outer_wall_ms"], 2),
    }
    print(
        f"  [stable_2500     N=2500] promote@t=350 ({stable_res['promote_migration_gpu_ms']:.2f}g/"
        f"{stable_res['promote_migration_wall_ms']:.2f}w ms) | "
        f"StateOnly={st_stable['outer_wall_ms']:.1f}ms | V4={v4_stable['outer_wall_ms']:.1f}ms "
        f"(gain={stable_res['gain_vs_state_only_outer_wall_ms']:+.1f}ms)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Trace 3: spike_400_600 (600 batches, seed 2026) -> promote@350, demote@450
    # ------------------------------------------------------------------
    bs_spike = generate_batches_from_probs(probs, B, n_batches=600, seed=2026)
    upd_spike = [[] for _ in range(400)] + generate_update_schedule(200, 0.50, list(range(k_hot)), seed=4028)
    v4_spike = run_v4_single_arena(bs_spike, upd_sched=upd_spike, spike_start=400)
    assert len(v4_spike["promote_events"]) == 1 and v4_spike["promote_events"][0]["step"] == 350, (
        f"Expected promote@350 on spike_400_600, got {v4_spike['promote_events']}"
    )
    assert len(v4_spike["demote_events"]) == 1 and v4_spike["demote_events"][0]["step"] == 450, (
        f"Expected demote@450 on spike_400_600, got {v4_spike['demote_events']}"
    )

    # Compare [400:600] spike window against Always-Mixed(451) & Always-StateOnly in the SAME 4.0 GiB arena!
    eng.promote_to_mixed_timed(hot_uids=list(range(k_hot)))
    mx_sp_g, mx_sp_w = 0.0, 0.0
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for t in range(400, 600):
        r = eng.step_mixed_timed(bs_spike[t], updated_uids=upd_spike[t])
        mx_sp_g += r["total_ms"]
        mx_sp_w += r["wall_ms"]
    torch.cuda.synchronize(device)
    mx_sp_outer = (time.perf_counter() - t0) * 1000.0

    eng.init_state_only(prefill_ids=list(range(min(eng.cap_state_only, n_users))))
    st_sp_g, st_sp_w = 0.0, 0.0
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for t in range(400, 600):
        r = eng.step_state_only_timed(bs_spike[t], updated_uids=upd_spike[t])
        st_sp_g += r["total_ms"]
        st_sp_w += r["wall_ms"]
    torch.cuda.synchronize(device)
    st_sp_outer = (time.perf_counter() - t0) * 1000.0

    sw = v4_spike["spike_window"]
    spike_res = {
        "trace_name": "spike_400_600",
        "n_batches": 600,
        "seed": 2026,
        "update_seed": 4028,
        "promote_migration_gpu_ms": v4_spike["promote_events"][0]["promote_migration_gpu_ms"],
        "promote_migration_wall_ms": v4_spike["promote_events"][0]["promote_migration_wall_ms"],
        "demote_migration_gpu_ms": v4_spike["demote_events"][0]["demote_migration_gpu_ms"],
        "demote_migration_wall_ms": v4_spike["demote_events"][0]["demote_migration_wall_ms"],
        "n_states_resynced_on_demote": v4_spike["demote_events"][0]["n_states_resynced"],
        "V4-Online-Switch": v4_spike,
        "spike_window_400_600": {
            "v4_online_gpu_ms": sw["spike_gpu_ms"],
            "v4_online_wall_ms": sw["spike_wall_ms"],
            "v4_online_outer_wall_ms": sw["spike_outer_wall_ms"],
            "always_mixed_gpu_ms": round(mx_sp_g, 2),
            "always_mixed_wall_ms": round(mx_sp_w, 2),
            "always_mixed_outer_wall_ms": round(mx_sp_outer, 2),
            "always_state_only_gpu_ms": round(st_sp_g, 2),
            "always_state_only_wall_ms": round(st_sp_w, 2),
            "always_state_only_outer_wall_ms": round(st_sp_outer, 2),
            "actual_online_avoided_loss_gpu_ms": round(mx_sp_g - sw["spike_gpu_ms"], 2),
            "actual_online_avoided_loss_outer_wall_ms": round(mx_sp_outer - sw["spike_outer_wall_ms"], 2),
            "fixed_mode_ceiling_outer_wall_ms": round(mx_sp_outer - st_sp_outer, 2),
        },
    }
    print(
        f"  [spike_400_600   N=600 ] promote@350 ({spike_res['promote_migration_gpu_ms']:.2f}g/"
        f"{spike_res['promote_migration_wall_ms']:.2f}w ms) | "
        f"demote@450 ({spike_res['demote_migration_gpu_ms']:.2f}g/"
        f"{spike_res['demote_migration_wall_ms']:.2f}w ms) | "
        f"[400:600] V4={sw['spike_outer_wall_ms']:.1f}ms vs AlwaysMixed={mx_sp_outer:.1f}ms "
        f"(avoided_loss={spike_res['spike_window_400_600']['actual_online_avoided_loss_outer_wall_ms']:+.1f}ms)",
        flush=True,
    )

    return {
        "shift_every_250": shift_res,
        "stable_2500": stable_res,
        "spike_400_600": spike_res,
    }


# ============================================================================
# Main Entrypoint
# ============================================================================
def main() -> None:
    default_out = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "single_arena_switch_verify.json"
    )
    parser = argparse.ArgumentParser(description="Single Physical 4 GiB Arena Online Switching & Version Consistency Verification")
    parser.add_argument("--kv-len", type=int, default=1024)
    parser.add_argument("--out", type=str, default=default_out)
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
    n_users = 10_000
    k_hot = 451
    kv_len = args.kv_len

    gpu_name = torch.cuda.get_device_name(device)
    print(
        f"Device: {gpu_name} | PyTorch: {torch.__version__} | SDPA_GQA={_SDPA_SUPPORTS_GQA} | "
        f"Spec: {spec.name} | Single 4.0 GiB Physical Arena (P1-1 + P1-2)",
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

    # Authoritative host state table: [10000, 22, 8, 512] FP32 (3.44 GiB pinned host RAM)
    host_state_table = torch.empty(
        (n_users, spec.encoder_layers, spec.r_gen, spec.d_latent),
        dtype=torch.float32,
        pin_memory=True,
    )
    fill_deterministic_host_table(host_state_table, spec, version=1)

    eng = SingleArenaSwitchEngine(
        spec, backbone, head, device, dtype, B, n_users, 4.0, k_hot,
        x, k_caches, v_caches, kv_len, host_state_table,
    )

    cal = calibrate_single_arena_engine(eng)
    p1_1_audit = run_p1_1_arena_memory_audit(eng)
    p1_2_verif = run_p1_2_post_demotion_version_verification(eng)
    online_traces = run_online_switching_traces(eng, cal)

    eng.release()
    del eng, host_state_table, backbone, head, x, k_caches, v_caches
    gc.collect()
    torch.cuda.empty_cache()

    wall_clock_sec = round(time.time() - t_start, 2)
    payload = {
        "provenance": {
            "script_sha256": script_sha256,
            "gpu_name": gpu_name,
            "pytorch_version": torch.__version__,
            "wall_clock_sec": wall_clock_sec,
        },
        "spec": asdict(spec),
        "calibration": cal,
        "p1_1_single_arena_memory_audit": p1_1_audit,
        "p1_2_post_demotion_version_consistency": p1_2_verif,
        "online_switching_traces": online_traces,
    }

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved single-arena verification results to {out_path} (wall_clock={wall_clock_sec}s)", flush=True)


if __name__ == "__main__":
    main()
