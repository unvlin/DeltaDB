#!/usr/bin/env python3
"""CUDA-Graphed Multi-Tenant Parametric Memory Serving Benchmark (Qwen3-8B, 36 layers)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from memdelta._compiler.config import HeadConfig
from memdelta._compiler.head.hypernet_head import HyperLoRAHead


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


class LRUCacheMeta:
    """CPU-side LRU metadata tracker mapping user_id -> HBM slot index."""

    def __init__(self, capacity: int, n_users: int):
        self.capacity = capacity
        self.n_users = n_users
        self._map: OrderedDict[int, int] = OrderedDict()
        init_n = min(capacity, n_users)
        for uid in range(init_n):
            self._map[uid] = uid
        self._next_free = init_n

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


class TransformerLayer(nn.Module):
    """Production-style Qwen3-8B GQA Attention + SwiGLU MLP layer (fused QKV & GateUp, Flash-SDPA GQA)."""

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
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        kv_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Attention (native GQA Flash-SDPA, in-place KV slot write) + SwiGLU + base down_proj."""
        bs = x.shape[0]
        h = F.rms_norm(x, (x.shape[-1],), self.norm1_w, eps=1e-6)
        qkv = self.qkv_proj(h)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)

        q = q.view(bs, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bs, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bs, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # In-place static KV cache slot update (standard vLLM/CUDA-Graph decode pattern)
        k_cache[:, :, kv_len : kv_len + 1, :].copy_(k)
        v_cache[:, :, kv_len : kv_len + 1, :].copy_(v)

        attn_out = F.scaled_dot_product_attention(q, k_cache, v_cache, is_causal=False, enable_gqa=True)
        attn_out = attn_out.transpose(1, 2).reshape(bs, 1, self.q_dim)
        x_after_attn = x + self.o_proj(attn_out)

        h2 = F.rms_norm(x_after_attn, (x_after_attn.shape[-1],), self.norm2_w, eps=1e-6)
        gate_up = self.gate_up_proj(h2)
        gate, up = gate_up.split((self.intermediate_size, self.intermediate_size), dim=-1)
        mlp_act = (F.silu(gate) * up).squeeze(1)  # [B, d_in]
        base_down = self.down_proj(mlp_act)  # [B, d_out]
        return x_after_attn, mlp_act, base_down


class Qwen3Backbone(nn.Module):
    """36-layer Qwen3-8B Transformer backbone."""

    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.spec = spec
        self.layers = nn.ModuleList([TransformerLayer(spec) for _ in range(spec.n_layers)])


def build_hyper_head(spec: ModelSpec, device: torch.device, dtype: torch.dtype, seed: int = 123) -> HyperLoRAHead:
    torch.manual_seed(seed)
    cfg = HeadConfig(
        d_latent=spec.d_latent,
        n_layers=spec.n_layers,
        n_modules=1,
        r=spec.r_gen,
        num_pre_head_layers=spec.num_pre_head_layers,
        target_modules=["down_proj"],
        in_features={"down_proj": spec.intermediate_size},
        out_features={"down_proj": spec.hidden_size},
    )
    head = HyperLoRAHead(cfg)
    with torch.no_grad():
        head.scaler_A["down_proj"].fill_(0.05)
        head.scaler_B["down_proj"].fill_(0.05)
        head.bias_A["down_proj"].normal_(0.0, 0.01)
        head.bias_B["down_proj"].normal_(0.0, 0.01)
    return head.to(device=device, dtype=dtype).eval()


def generate_zipf_batches(
    n_users: int, alpha: float, batch_size: int, n_batches: int, seed: int = 42
) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, n_users + 1, dtype=np.float64)
    weights = np.power(ranks, -alpha)
    cdf = np.cumsum(weights)
    cdf /= cdf[-1]
    u = rng.random(n_batches * batch_size)
    uids = np.searchsorted(cdf, u, side="right")
    uids = np.clip(uids, 0, n_users - 1).tolist()
    return [uids[i * batch_size : (i + 1) * batch_size] for i in range(n_batches)]


def apply_batched_lora_16(
    mlp_act: torch.Tensor,
    flat_lora_l: torch.Tensor,
    d_in: int,
    scaling: float,
) -> torch.Tensor:
    A = flat_lora_l[:, :, :d_in]  # [B, 16, d_in]
    B_mat = flat_lora_l[:, :, d_in:]  # [B, 16, d_out]
    h = torch.bmm(A, mlp_act.unsqueeze(-1))  # [B, 16, 1]
    out = torch.bmm(B_mat.transpose(1, 2), h).squeeze(-1)  # [B, d_out]
    return out * scaling


@torch.inference_mode()
def decode_full_16rank_lora(
    head: HyperLoRAHead,
    packed_state: torch.Tensor,
    layer_map: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    B = packed_state.shape[0]
    emb_36 = packed_state[:, layer_map].unsqueeze(2).to(dtype)
    lora_dict = head(emb_36)
    A_gen = lora_dict["down_proj"]["A"].to(dtype)
    B_gen = lora_dict["down_proj"]["B"].to(dtype)
    flat_gen = torch.cat([A_gen, B_gen], dim=-1)

    bias_A = head.bias_A["down_proj"].to(dtype).unsqueeze(0).expand(B, -1, -1, -1)
    bias_B = head.bias_B["down_proj"].to(dtype).unsqueeze(0).expand(B, -1, -1, -1)
    flat_shared = torch.cat([bias_A, bias_B], dim=-1)

    return torch.cat([flat_gen, flat_shared], dim=2).contiguous()


class BaseQwen3CGEngine:
    """Reference Engine 0: Pure Qwen3-8B CUDA-Graphed decode (no LoRA)."""

    def __init__(
        self,
        spec: ModelSpec,
        backbone: Qwen3Backbone,
        device: torch.device,
        dtype: torch.dtype,
        x: torch.Tensor,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        kv_len: int,
    ):
        self.spec = spec
        self.backbone = backbone
        self.device = device
        self.dtype = dtype
        self.static_x = x.clone()
        self.k_caches = k_caches
        self.v_caches = v_caches
        self.kv_len = kv_len
        self.static_out = torch.empty_like(self.static_x)
        self.stream = torch.cuda.Stream(device=device)
        self.graph = torch.cuda.CUDAGraph()
        self._capture()

    @torch.inference_mode()
    def _forward(self) -> torch.Tensor:
        h = self.static_x
        for l, layer in enumerate(self.backbone.layers):
            x_attn, _, base_down = layer.forward_pre_lora(h, self.k_caches[l], self.v_caches[l], self.kv_len)
            h = x_attn + base_down.unsqueeze(1)
        return h

    @torch.inference_mode()
    def _capture(self) -> None:
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                out = self._forward()
                self.static_out.copy_(out)
        torch.cuda.synchronize(self.device)
        with torch.cuda.graph(self.graph, stream=self.stream):
            out = self._forward()
            self.static_out.copy_(out)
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

        times: list[float] = []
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
            "avg_compute_ms": round(avg_ms, 3),
            "p50_compute_ms": round(float(np.percentile(arr, 50)), 3),
            "p99_compute_ms": round(float(np.percentile(arr, 99)), 3),
            "throughput_rps": round((B * 1000.0) / avg_ms, 1),
        }

    def release(self) -> None:
        del self.graph, self.static_x, self.static_out


class SLoRAPagingCGEngine:
    """Engine 1: SLoRA-Paging (Real PCIe H2D 18.0 MiB/miss + CUDA-Graphed 16-rank LoRA decode)."""

    def __init__(
        self,
        spec: ModelSpec,
        backbone: Qwen3Backbone,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int,
        n_users: int,
        cache_budget_gb: float,
        x: torch.Tensor,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        kv_len: int,
    ):
        self.spec = spec
        self.backbone = backbone
        self.device = device
        self.dtype = dtype
        self.B = batch_size
        self.kv_len = kv_len
        self.k_caches = k_caches
        self.v_caches = v_caches
        self.cap = max(int((cache_budget_gb * (1024**3)) // spec.full_lora_bytes_bf16), batch_size)
        self.lru = LRUCacheMeta(self.cap, n_users)

        # HBM adapter cache: [cap, 36, 16, 16384] BF16
        self.hbm_cache = torch.empty(
            (self.cap, spec.n_layers, spec.r_total, spec.d_lora),
            device=device,
            dtype=dtype,
        )
        self.batch_lora = torch.empty(
            (batch_size, spec.n_layers, spec.r_total, spec.d_lora),
            device=device,
            dtype=dtype,
        )
        self.host_pool_size = batch_size * 2
        self.host_pool = torch.empty(
            (self.host_pool_size, spec.n_layers, spec.r_total, spec.d_lora),
            dtype=dtype,
            pin_memory=True,
        )
        self.peak_active_adapter_mib = self.batch_lora.nbytes / (1024**2)

        # Static graph IO tensors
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
    def _forward_graph_body(self) -> torch.Tensor:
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
                out = self._forward_graph_body()
                self.static_out.copy_(out)
        torch.cuda.synchronize(self.device)
        with torch.cuda.graph(self.graph, stream=self.compute_stream):
            out = self._forward_graph_body()
            self.static_out.copy_(out)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def step_timed(self, user_ids: list[int]) -> tuple[torch.Tensor, int, int, float, float, float]:
        slot_ids, misses, hits = self.lru.lookup_batch(user_ids)
        self.slot_ids_cpu.copy_(torch.tensor(slot_ids, dtype=torch.long))

        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for uid, slot in misses:
                src = self.host_pool[uid % self.host_pool_size]
                self.hbm_cache[slot].copy_(src, non_blocking=True)
            self.ev_after_h2d.record(self.compute_stream)

            self.static_slot_ids.copy_(self.slot_ids_cpu, non_blocking=True)
            self.graph.replay()
            self.ev_end.record(self.compute_stream)

        self.compute_stream.synchronize()
        h2d_ms = self.ev_start.elapsed_time(self.ev_after_h2d)
        compute_ms = self.ev_after_h2d.elapsed_time(self.ev_end)
        total_ms = self.ev_start.elapsed_time(self.ev_end)
        return self.static_out, hits, len(misses), h2d_ms, compute_ms, total_ms

    def release(self) -> None:
        del self.graph, self.hbm_cache, self.batch_lora, self.host_pool
        del self.static_x, self.static_out, self.static_slot_ids, self.slot_ids_cpu


class DeltaDBNaiveCGEngine:
    """Engine 2: DeltaDB-Naive-CG (352 KiB state pool + CUDA-Graphed sync 36-layer HyperLoRAHead)."""

    def __init__(
        self,
        spec: ModelSpec,
        backbone: Qwen3Backbone,
        head: HyperLoRAHead,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int,
        n_users: int,
        cache_budget_gb: float,
        x: torch.Tensor,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        kv_len: int,
    ):
        self.spec = spec
        self.backbone = backbone
        self.head = head
        self.device = device
        self.dtype = dtype
        self.B = batch_size
        self.kv_len = kv_len
        self.k_caches = k_caches
        self.v_caches = v_caches
        self.cap = max(int((cache_budget_gb * (1024**3)) // spec.packed_state_bytes_fp32), batch_size)
        self.lru = LRUCacheMeta(self.cap, n_users)

        self.layer_map = torch.arange(spec.n_layers, device=device) * spec.encoder_layers // spec.n_layers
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
        self.bias_A = head.bias_A["down_proj"].to(device=device, dtype=dtype).contiguous()
        self.bias_B = head.bias_B["down_proj"].to(device=device, dtype=dtype).contiguous()
        self.peak_active_adapter_mib = (
            batch_size * spec.gen_lora_bytes_bf16 + spec.shared_lora_bytes_bf16
        ) / (1024**2)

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
    def _forward_graph_body(self) -> torch.Tensor:
        packed_batch = torch.index_select(self.state_pool, 0, self.static_slot_ids)
        emb_36 = packed_batch[:, self.layer_map].unsqueeze(2).to(self.dtype)
        lora_dict = self.head(emb_36)
        A_gen_all = lora_dict["down_proj"]["A"].to(self.dtype)
        B_gen_all = lora_dict["down_proj"]["B"].to(self.dtype)

        h = self.static_x
        scaling = self.spec.lora_scaling
        for l, layer in enumerate(self.backbone.layers):
            x_attn, mlp_act, base_down = layer.forward_pre_lora(h, self.k_caches[l], self.v_caches[l], self.kv_len)
            shared_h = torch.matmul(mlp_act, self.bias_A[l].t())
            shared_out = torch.matmul(shared_h, self.bias_B[l])
            gen_h = torch.bmm(A_gen_all[:, l], mlp_act.unsqueeze(-1))
            gen_out = torch.bmm(B_gen_all[:, l].transpose(1, 2), gen_h).squeeze(-1)
            h = x_attn + (base_down + (gen_out + shared_out) * scaling).unsqueeze(1)
        return h

    @torch.inference_mode()
    def _capture(self) -> None:
        with torch.cuda.stream(self.compute_stream):
            for _ in range(3):
                out = self._forward_graph_body()
                self.static_out.copy_(out)
        torch.cuda.synchronize(self.device)
        with torch.cuda.graph(self.graph, stream=self.compute_stream):
            out = self._forward_graph_body()
            self.static_out.copy_(out)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def step_timed(self, user_ids: list[int]) -> tuple[torch.Tensor, int, int, float, float, float]:
        slot_ids, misses, hits = self.lru.lookup_batch(user_ids)
        self.slot_ids_cpu.copy_(torch.tensor(slot_ids, dtype=torch.long))

        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for uid, slot in misses:
                src = self.host_pool[uid % self.host_pool_size]
                self.state_pool[slot].copy_(src, non_blocking=True)
            self.ev_after_h2d.record(self.compute_stream)

            self.static_slot_ids.copy_(self.slot_ids_cpu, non_blocking=True)
            self.graph.replay()
            self.ev_end.record(self.compute_stream)

        self.compute_stream.synchronize()
        h2d_ms = self.ev_start.elapsed_time(self.ev_after_h2d)
        compute_ms = self.ev_after_h2d.elapsed_time(self.ev_end)
        total_ms = self.ev_start.elapsed_time(self.ev_end)
        return self.static_out, hits, len(misses), h2d_ms, compute_ms, total_ms

    def release(self) -> None:
        del self.graph, self.state_pool, self.host_pool, self.bias_A, self.bias_B
        del self.static_x, self.static_out, self.static_slot_ids, self.slot_ids_cpu


class DeltaDBPipelinedCGEngine:
    """Engine 3: DeltaDB-Pipelined-CG (CUDA-Graphed 22-block ResMLP + 2-Stream Double-Buffered Pipeline)."""

    def __init__(
        self,
        spec: ModelSpec,
        backbone: Qwen3Backbone,
        head: HyperLoRAHead,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int,
        n_users: int,
        cache_budget_gb: float,
        x: torch.Tensor,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        kv_len: int,
    ):
        self.spec = spec
        self.backbone = backbone
        self.head = head
        self.device = device
        self.dtype = dtype
        self.B = batch_size
        self.kv_len = kv_len
        self.k_caches = k_caches
        self.v_caches = v_caches
        self.cap = max(int((cache_budget_gb * (1024**3)) // spec.packed_state_bytes_fp32), batch_size)
        self.lru = LRUCacheMeta(self.cap, n_users)

        self.layer_map_list = [l * spec.encoder_layers // spec.n_layers for l in range(spec.n_layers)]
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
        self.bias_A = head.bias_A["down_proj"].to(device=device, dtype=dtype).contiguous()
        self.bias_B = head.bias_B["down_proj"].to(device=device, dtype=dtype).contiguous()
        self.head_w = head.head.weight.to(device=device, dtype=dtype).contiguous()
        sA = head.scaler_A["down_proj"].to(device=device, dtype=dtype).squeeze(0).squeeze(-1)
        sB = head.scaler_B["down_proj"].to(device=device, dtype=dtype).squeeze(0).squeeze(-1)
        self.scaler_ab = (sA * sB).unsqueeze(1).contiguous()

        # 2-layer double-buffered ring buffer: [2, B, 8, 16384] BF16
        self.ring_buf = torch.empty(
            (2, batch_size, spec.r_gen, spec.d_lora),
            device=device,
            dtype=dtype,
        )
        self.ring_buf_2d = self.ring_buf.view(2, batch_size * spec.r_gen, spec.d_lora)
        self.peak_active_adapter_mib = (
            self.ring_buf.nbytes + spec.shared_lora_bytes_bf16
        ) / (1024**2)

        self.static_x = x.clone()
        self.static_out = torch.empty_like(self.static_x)
        self.static_slot_ids = torch.zeros(batch_size, device=device, dtype=torch.long)
        self.slot_ids_cpu = torch.zeros(batch_size, dtype=torch.long, pin_memory=True)

        self.compute_stream = torch.cuda.Stream(device=device)
        self.decode_stream = torch.cuda.Stream(device=device)
        self.step_start_event = torch.cuda.Event()
        self.join_event = torch.cuda.Event()
        self.decoded_events = [torch.cuda.Event() for _ in range(2)]
        self.consumed_events = [torch.cuda.Event() for _ in range(2)]

        self.ev_start = torch.cuda.Event(enable_timing=True)
        self.ev_after_h2d = torch.cuda.Event(enable_timing=True)
        self.ev_end = torch.cuda.Event(enable_timing=True)

        self.graph = torch.cuda.CUDAGraph()
        self._capture()

    @torch.inference_mode()
    def _forward_graph_body(self) -> torch.Tensor:
        d_in = self.spec.intermediate_size
        scaling = self.spec.lora_scaling
        n_layers = self.spec.n_layers

        # Fork: decode_stream waits on compute_stream
        self.step_start_event.record(self.compute_stream)
        self.decode_stream.wait_event(self.step_start_event)

        # On decode_stream: gather -> 22-block deduplicated ResMLP -> L2 norm -> contiguous [22, B*8, 512] -> Layer 0 decode
        with torch.cuda.stream(self.decode_stream):
            packed_22 = torch.index_select(self.state_pool, 0, self.static_slot_ids).to(self.dtype)
            h_22 = self.head.layers(packed_22)
            h_22 = h_22 / torch.norm(h_22, dim=-1, keepdim=True)
            h_22_c = h_22.transpose(0, 1).contiguous().view(
                self.spec.encoder_layers, self.B * self.spec.r_gen, self.spec.d_latent
            )
            torch.mm(h_22_c[self.layer_map_list[0]], self.head_w[0], out=self.ring_buf_2d[0])
            self.decoded_events[0].record(self.decode_stream)

        h = self.static_x
        for l, layer in enumerate(self.backbone.layers):
            slot_cur = l & 1
            if l + 1 < n_layers:
                slot_next = (l + 1) & 1
                with torch.cuda.stream(self.decode_stream):
                    if l + 1 >= 2:
                        self.decode_stream.wait_event(self.consumed_events[slot_next])
                    torch.mm(
                        h_22_c[self.layer_map_list[l + 1]],
                        self.head_w[l + 1],
                        out=self.ring_buf_2d[slot_next],
                    )
                    self.decoded_events[slot_next].record(self.decode_stream)

            x_attn, mlp_act, base_down = layer.forward_pre_lora(h, self.k_caches[l], self.v_caches[l], self.kv_len)
            shared_h = torch.matmul(mlp_act, self.bias_A[l].t())
            shared_out = torch.matmul(shared_h, self.bias_B[l])

            self.compute_stream.wait_event(self.decoded_events[slot_cur])
            flat_gen_l = self.ring_buf[slot_cur]
            A_gen = flat_gen_l[:, :, :d_in]
            B_gen = flat_gen_l[:, :, d_in:]
            gen_h = torch.bmm(A_gen, mlp_act.unsqueeze(-1)).squeeze(-1) * self.scaler_ab[l]
            gen_out = torch.bmm(B_gen.transpose(1, 2), gen_h.unsqueeze(-1)).squeeze(-1)
            self.consumed_events[slot_cur].record(self.compute_stream)

            h = x_attn + (base_down + (gen_out + shared_out) * scaling).unsqueeze(1)

        # Join decode_stream back to compute_stream before exiting capture
        self.join_event.record(self.decode_stream)
        self.compute_stream.wait_event(self.join_event)
        return h

    @torch.inference_mode()
    def _capture(self) -> None:
        with torch.cuda.stream(self.compute_stream):
            for _ in range(3):
                out = self._forward_graph_body()
                self.static_out.copy_(out)
        torch.cuda.synchronize(self.device)
        with torch.cuda.graph(self.graph, stream=self.compute_stream):
            out = self._forward_graph_body()
            self.static_out.copy_(out)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def step_timed(self, user_ids: list[int]) -> tuple[torch.Tensor, int, int, float, float, float]:
        slot_ids, misses, hits = self.lru.lookup_batch(user_ids)
        self.slot_ids_cpu.copy_(torch.tensor(slot_ids, dtype=torch.long))

        with torch.cuda.stream(self.compute_stream):
            self.ev_start.record(self.compute_stream)
            for uid, slot in misses:
                src = self.host_pool[uid % self.host_pool_size]
                self.state_pool[slot].copy_(src, non_blocking=True)
            self.ev_after_h2d.record(self.compute_stream)

            self.static_slot_ids.copy_(self.slot_ids_cpu, non_blocking=True)
            self.graph.replay()
            self.ev_end.record(self.compute_stream)

        self.compute_stream.synchronize()
        h2d_ms = self.ev_start.elapsed_time(self.ev_after_h2d)
        compute_ms = self.ev_after_h2d.elapsed_time(self.ev_end)
        total_ms = self.ev_start.elapsed_time(self.ev_end)
        return self.static_out, hits, len(misses), h2d_ms, compute_ms, total_ms

    def release(self) -> None:
        del self.graph, self.state_pool, self.host_pool, self.bias_A, self.bias_B
        del self.head_w, self.scaler_ab, self.ring_buf
        del self.static_x, self.static_out, self.static_slot_ids, self.slot_ids_cpu


@torch.inference_mode()
def run_correctness_check(
    spec: ModelSpec,
    backbone: Qwen3Backbone,
    head: HyperLoRAHead,
    device: torch.device,
    dtype: torch.dtype,
    kv_len: int = 64,
) -> dict[str, Any]:
    B = 8
    n_users = 16
    torch.manual_seed(777)
    x = torch.randn((B, 1, spec.hidden_size), device=device, dtype=dtype) * 0.1
    k_caches = [
        torch.randn((B, spec.n_kv_heads, kv_len + 1, spec.head_dim), device=device, dtype=dtype) * 0.1
        for _ in range(spec.n_layers)
    ]
    v_caches = [
        torch.randn((B, spec.n_kv_heads, kv_len + 1, spec.head_dim), device=device, dtype=dtype) * 0.1
        for _ in range(spec.n_layers)
    ]
    states = (
        torch.randn((n_users, spec.encoder_layers, spec.r_gen, spec.d_latent), device=device, dtype=torch.float32) * 0.1
    )
    layer_map = torch.arange(spec.n_layers, device=device) * spec.encoder_layers // spec.n_layers
    full_loras = decode_full_16rank_lora(head, states, layer_map, dtype)

    slora = SLoRAPagingCGEngine(spec, backbone, device, dtype, B, n_users, 0.5, x, k_caches, v_caches, kv_len)
    slora.hbm_cache[:n_users].copy_(full_loras)

    naive = DeltaDBNaiveCGEngine(spec, backbone, head, device, dtype, B, n_users, 0.5, x, k_caches, v_caches, kv_len)
    naive.state_pool[:n_users].copy_(states)

    pipe = DeltaDBPipelinedCGEngine(spec, backbone, head, device, dtype, B, n_users, 0.5, x, k_caches, v_caches, kv_len)
    pipe.state_pool[:n_users].copy_(states)

    test_uids = [0, 3, 7, 15, 2, 2, 11, 5]
    out_slora = slora.step_timed(test_uids)[0].clone()
    out_naive = naive.step_timed(test_uids)[0].clone()
    out_pipe = pipe.step_timed(test_uids)[0].clone()
    torch.cuda.synchronize(device)

    diff_pipe_naive = (out_pipe.float() - out_naive.float()).abs().max().item()
    diff_pipe_slora = (out_pipe.float() - out_slora.float()).abs().max().item()
    diff_naive_slora = (out_naive.float() - out_slora.float()).abs().max().item()

    slora.release()
    naive.release()
    pipe.release()
    del k_caches, v_caches, states, full_loras, out_slora, out_naive, out_pipe
    gc.collect()
    torch.cuda.empty_cache()

    tol_pipe_naive = 1e-2
    tol_vs_slora = 1e-1
    passed = (diff_pipe_naive < tol_pipe_naive) and (diff_pipe_slora < tol_vs_slora)
    print(
        f"[Correctness Check (CUDA Graph)] "
        f"max_abs_diff(Pipelined-CG vs Naive-CG) = {diff_pipe_naive:.6e} (< {tol_pipe_naive:.0e}) | "
        f"max_abs_diff(Pipelined-CG vs SLoRA-CG) = {diff_pipe_slora:.6e} (< {tol_vs_slora:.0e}) | "
        f"max_abs_diff(Naive-CG vs SLoRA-CG) = {diff_naive_slora:.6e} -> "
        f"{'PASS' if passed else 'FAIL'}",
        flush=True,
    )
    assert passed, f"Correctness failed: pipe_vs_naive={diff_pipe_naive}, pipe_vs_slora={diff_pipe_slora}"
    return {
        "passed": passed,
        "max_abs_diff_pipelined_vs_naive": diff_pipe_naive,
        "max_abs_diff_pipelined_vs_slora": diff_pipe_slora,
        "max_abs_diff_naive_vs_slora": diff_naive_slora,
    }


@torch.inference_mode()
def benchmark_engine(
    engine: Any,
    engine_name: str,
    bytes_per_miss: int,
    batches: list[list[int]],
    warmup_batches: int,
) -> dict[str, Any]:
    B = len(batches[0])
    for i in range(warmup_batches):
        engine.step_timed(batches[i])

    total_times: list[float] = []
    h2d_times: list[float] = []
    compute_times: list[float] = []
    total_hits = 0
    total_reqs = 0
    total_misses_transferred = 0

    for i in range(warmup_batches, len(batches)):
        _, hits, n_miss_xfer, h2d_ms, compute_ms, total_ms = engine.step_timed(batches[i])
        h2d_times.append(h2d_ms)
        compute_times.append(compute_ms)
        total_times.append(total_ms)
        total_hits += hits
        total_reqs += B
        total_misses_transferred += n_miss_xfer

    arr_tot = np.array(total_times, dtype=np.float64)
    arr_h2d = np.array(h2d_times, dtype=np.float64)
    arr_cmp = np.array(compute_times, dtype=np.float64)

    avg_ms = float(np.mean(arr_tot))
    avg_h2d_ms = float(np.mean(arr_h2d))
    avg_compute_ms = float(np.mean(arr_cmp))
    throughput_rps = (B * 1000.0) / avg_ms
    hit_rate_pct = 100.0 * total_hits / max(1, total_reqs)
    avg_h2d_mib = (total_misses_transferred / len(total_times)) * bytes_per_miss / (1024**2)

    return {
        "engine": engine_name,
        "cache_capacity_users": engine.cap,
        "cache_hit_rate_pct": round(hit_rate_pct, 2),
        "avg_ms": round(avg_ms, 3),
        "p50_ms": round(float(np.percentile(arr_tot, 50)), 3),
        "p99_ms": round(float(np.percentile(arr_tot, 99)), 3),
        "avg_compute_ms": round(avg_compute_ms, 3),
        "p50_compute_ms": round(float(np.percentile(arr_cmp, 50)), 3),
        "p99_compute_ms": round(float(np.percentile(arr_cmp, 99)), 3),
        "avg_h2d_ms": round(avg_h2d_ms, 3),
        "p50_h2d_ms": round(float(np.percentile(arr_h2d, 50)), 3),
        "p99_h2d_ms": round(float(np.percentile(arr_h2d, 99)), 3),
        "throughput_rps": round(throughput_rps, 1),
        "avg_h2d_mib": round(avg_h2d_mib, 3),
        "peak_active_adapter_mib": round(engine.peak_active_adapter_mib, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--measured", type=int, default=100)
    parser.add_argument("--kv-len", type=int, default=1024)
    parser.add_argument("--out", type=str, default="/tmp/deltadb-work/exp1c_cudagraph.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.", file=sys.stderr)
        sys.exit(1)

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    spec = ModelSpec()
    kv_len = args.kv_len
    warmup = args.warmup
    measured = args.measured

    gpu_name = torch.cuda.get_device_name(device)
    print(f"Device: {gpu_name} | PyTorch: {torch.__version__} | Spec: {spec.name} (CUDA Graph)", flush=True)

    torch.manual_seed(42)
    backbone = Qwen3Backbone(spec).to(device=device, dtype=dtype).eval()
    head = build_hyper_head(spec, device=device, dtype=dtype, seed=123)

    correctness = run_correctness_check(spec, backbone, head, device, dtype, kv_len=64)

    sweep = [
        # B=32, kv_len=1024, budget=4.0 GiB
        (1_000, 1.0, 32, 4.0),
        (10_000, 0.8, 32, 4.0),
        (10_000, 1.0, 32, 4.0),
        (100_000, 1.0, 32, 4.0),
        # B=64, kv_len=1024, budget=4.0 GiB
        (1_000, 1.0, 64, 4.0),
        (10_000, 0.8, 64, 4.0),
        (10_000, 1.0, 64, 4.0),
        (100_000, 1.0, 64, 4.0),
        # Secondary budget 16.0 GiB at N=100K, alpha=1.0, B=64
        (100_000, 1.0, 64, 16.0),
    ]

    cached_kv: dict[int, tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]] = {}
    base_refs: dict[int, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for idx, (n_users, alpha, B, budget_gb) in enumerate(sweep):
        print(
            f"\n[{idx + 1}/{len(sweep)}] N_users={n_users:,} | alpha={alpha} | B={B} | budget={budget_gb} GiB",
            flush=True,
        )
        if B not in cached_kv:
            cached_kv.clear()
            gc.collect()
            torch.cuda.empty_cache()
            x = torch.randn((B, 1, spec.hidden_size), device=device, dtype=dtype) * 0.1
            k_caches = [
                torch.randn((B, spec.n_kv_heads, kv_len + 1, spec.head_dim), device=device, dtype=dtype) * 0.1
                for _ in range(spec.n_layers)
            ]
            v_caches = [
                torch.randn((B, spec.n_kv_heads, kv_len + 1, spec.head_dim), device=device, dtype=dtype) * 0.1
                for _ in range(spec.n_layers)
            ]
            cached_kv[B] = (x, k_caches, v_caches)

            # Reference Engine 0: Pure Qwen3-8B CUDA-Graphed backbone (no LoRA)
            eng_base = BaseQwen3CGEngine(spec, backbone, device, dtype, x, k_caches, v_caches, kv_len)
            base_refs[B] = eng_base.benchmark(warmup, measured)
            eng_base.release()
            del eng_base
            gc.collect()
            torch.cuda.empty_cache()
            br = base_refs[B]
            print(
                f"  [Base-Qwen3-CG B={B}] compute_avg={br['avg_compute_ms']:.3f}ms "
                f"p50={br['p50_compute_ms']:.3f}ms p99={br['p99_compute_ms']:.3f}ms | "
                f"tput={br['throughput_rps']:.1f} req/s",
                flush=True,
            )

        x, k_caches, v_caches = cached_kv[B]
        batches = generate_zipf_batches(n_users, alpha, B, warmup + measured, seed=42)

        # 1. SLoRA-Paging (CUDA-Graphed Compute + Real PCIe H2D Misses)
        eng_slora = SLoRAPagingCGEngine(spec, backbone, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
        res_slora = benchmark_engine(eng_slora, "SLoRA-Paging-CG", spec.full_lora_bytes_bf16, batches, warmup)
        eng_slora.release()
        del eng_slora
        gc.collect()
        torch.cuda.empty_cache()

        # 2. DeltaDB-Naive-CG (CUDA-Graphed)
        eng_naive = DeltaDBNaiveCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
        res_naive = benchmark_engine(eng_naive, "DeltaDB-Naive-CG", spec.packed_state_bytes_fp32, batches, warmup)
        eng_naive.release()
        del eng_naive
        gc.collect()
        torch.cuda.empty_cache()

        # 3. DeltaDB-Pipelined-CG (CUDA-Graphed 2-Stream Pipeline)
        eng_pipe = DeltaDBPipelinedCGEngine(spec, backbone, head, device, dtype, B, n_users, budget_gb, x, k_caches, v_caches, kv_len)
        res_pipe = benchmark_engine(eng_pipe, "DeltaDB-Pipelined-CG", spec.packed_state_bytes_fp32, batches, warmup)
        eng_pipe.release()
        del eng_pipe
        gc.collect()
        torch.cuda.empty_cache()

        sp_vs_slora = round(res_slora["avg_ms"] / res_pipe["avg_ms"], 3)
        sp_vs_naive = round(res_naive["avg_ms"] / res_pipe["avg_ms"], 3)
        sp_cmp_vs_naive = round(res_naive["avg_compute_ms"] / res_pipe["avg_compute_ms"], 3)

        entry = {
            "n_users": n_users,
            "alpha": alpha,
            "batch_size": B,
            "cache_budget_gb": budget_gb,
            "kv_len": kv_len,
            "base_qwen3_cg": base_refs[B],
            "slora_paging_cg": res_slora,
            "deltadb_naive_cg": res_naive,
            "deltadb_pipelined_cg": res_pipe,
            "speedup_pipelined_vs_slora": sp_vs_slora,
            "speedup_pipelined_vs_naive": sp_vs_naive,
            "compute_speedup_pipelined_vs_naive": sp_cmp_vs_naive,
        }
        results.append(entry)

        for r in (res_slora, res_naive, res_pipe):
            print(
                f"  {r['engine']:<20} | hit={r['cache_hit_rate_pct']:>6.2f}% | "
                f"tot={r['avg_ms']:>6.3f}ms (cmp={r['avg_compute_ms']:>6.3f} h2d={r['avg_h2d_ms']:>6.3f}) "
                f"p50={r['p50_ms']:>6.3f} p99={r['p99_ms']:>6.3f} | "
                f"tput={r['throughput_rps']:>7.1f} req/s | h2d={r['avg_h2d_mib']:>7.2f} MiB | "
                f"actHBM={r['peak_active_adapter_mib']:>6.1f} MiB",
                flush=True,
            )
        print(
            f"  => Speedup: Pipelined-CG vs SLoRA-CG = {sp_vs_slora:.2f}x | "
            f"Pipelined-CG vs Naive-CG = {sp_vs_naive:.2f}x (compute: {sp_cmp_vs_naive:.2f}x)",
            flush=True,
        )

    payload = {
        "device": gpu_name,
        "pytorch": torch.__version__,
        "spec": asdict(spec),
        "warmup_batches": warmup,
        "measured_batches": measured,
        "kv_len": kv_len,
        "correctness": correctness,
        "base_qwen3_cg_refs": {str(k): v for k, v in base_refs.items()},
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
