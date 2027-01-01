#!/usr/bin/env python3
"""Round 15 Focused Diagnostic Probe: Isolate exact root cause of r14_ordered's ~2.5% residual drift.

Part 1 (Pure Kernel-Level Bit-Exactness Check, <2s):
  Tests `_lora_shrink_ordered` directly across B=1 vs B=16 vs B=64, slot permutations,
  varied tokens-per-LoRA, and USE_GDC=False vs True, checking exact max_abs_diff == 0.0.
Part 2 (End-to-End vLLM Async Continuous Batching Isolation, ~6s per config):
  Runs s=1001 lam=25 native_A vs native_B (128 reqs) under:
    - ordered_nogdc_exp64 (SPLIT_K=16, USE_GDC=False, expand block_n=64, num_stages=2, CUDA Graph)
    - ordered_nogdc_k8    (SPLIT_K=8,  USE_GDC=False, expand block_n=64, num_stages=2, CUDA Graph)
    - ordered_nogdc_eager (SPLIT_K=16, USE_GDC=False, expand block_n=64, num_stages=2, enforce_eager=True)
  And compares exact match (X/128) + TPOT/P99 TTFT!
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch


def run_kernel_unit_test() -> None:
    """Direct kernel-level bit-exactness test for _lora_shrink_ordered across batch sizes & slot perms."""
    from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta
    import vllm.lora.punica_wrapper.punica_gpu as pg

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    max_loras = 16
    K, N = 12288, 16
    lora_a = torch.randn((max_loras, 1, N, K), dtype=torch.bfloat16, device=device) * 0.02
    x_all = torch.randn((64, K), dtype=torch.bfloat16, device=device)
    meta = LoRAKernelMeta.make(max_loras, 256, device=device)

    # Compute B=1 reference for each row i with slot (i % 8)
    refs = []
    for i in range(64):
        slot = i % 8
        xi = x_all[i:i+1].contiguous()
        yi = torch.zeros((1, 1, N), dtype=torch.float32, device=device)
        idx = torch.tensor([slot], dtype=torch.int32, device=device)
        meta.prepare_tensors(idx)
        pg.lora_shrink(xi, (lora_a,), yi, *meta.meta_args(1), 1.0)
        refs.append(yi[0, 0].clone())
    ref_mat = torch.stack(refs, dim=0)

    # Test B=16, B=32, B=47 (odd!), B=64 with permuted slots and mixed -1 (no-lora)
    for bsz in (16, 32, 47, 64):
        perm = list(range(bsz))
        random.Random(100 + bsz).shuffle(perm)
        xb = x_all[perm].contiguous()
        yb = torch.zeros((1, bsz, N), dtype=torch.float32, device=device)
        idx = torch.tensor([(p % 8) if (j % 7 != 0) else -1 for j, p in enumerate(perm)], dtype=torch.int32, device=device)
        meta.prepare_tensors(idx)
        pg.lora_shrink(xb, (lora_a,), yb, *meta.meta_args(bsz), 1.0)
        max_diff = 0.0
        for j, p in enumerate(perm):
            if idx[j].item() == -1:
                d = yb[0, j].abs().max().item()
            else:
                d = (yb[0, j] - ref_mat[p]).abs().max().item()
            if d > max_diff:
                max_diff = d
        print(f"[KERNEL UNIT TEST mode={os.environ.get('DELTADB_LORA_BI_MODE')}] B={bsz:2d} max_abs_diff={max_diff:.10f}", flush=True)


def make_zipf_trace(n_tenants: int, alpha: float, n_reqs: int, rate_rps: float, n_prompts: int, seed: int):
    rng = random.Random(seed)
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n_tenants)]
    tot = sum(weights)
    cdf, acc = [], 0.0
    for w in weights:
        acc += w / tot
        cdf.append(acc)
    cdf[-1] = 1.0
    trace, t_arr = [], 0.0
    for idx in range(n_reqs):
        if idx > 0:
            t_arr += rng.expovariate(rate_rps)
        u_r = rng.random()
        lo, hi = 0, n_tenants - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u_r:
                lo = mid + 1
            else:
                hi = mid
        ver = 2 if (lo < 8 and idx >= n_reqs // 2) else 1
        trace.append({"req_idx": idx, "arrival_sec": round(t_arr, 5), "uid": lo, "version": ver, "prompt_idx": rng.randrange(n_prompts)})
    return trace


async def run_vllm_diag(eager: bool) -> None:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    staged = json.loads(Path("/tmp/r15_nvme/staged_manifest.json").read_text(encoding="utf-8"))
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model="/tmp/r5_m12/assets/qwen3-8b", dtype="bfloat16", enable_lora=True,
        max_loras=16, max_cpu_loras=16, max_lora_rank=16,
        max_model_len=2048, gpu_memory_utilization=0.65,
        enable_prefix_caching=False, enforce_eager=eager,
    ))
    sp = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)

    async def gen(req_id, p_ids, lid, e):
        t0 = time.perf_counter()
        ft = lt = None
        toks = []
        async for o in engine.generate(TokensPrompt(prompt_token_ids=p_ids), sp, request_id=req_id, lora_request=LoRARequest(f"d_{lid}", lid, "deltadb-state://" + e["state_path"])):
            now = time.perf_counter()
            if o.outputs and len(o.outputs[0].token_ids) > 0:
                if ft is None:
                    ft = now
                lt = now
                toks = list(o.outputs[0].token_ids)
        t1 = lt or time.perf_counter()
        ft = ft or t1
        return {"toks": toks, "ttft_ms": (ft - t0) * 1000.0, "tpot_ms": ((t1 - ft) * 1000.0 / max(1, len(toks) - 1)), "e2e_ms": (t1 - t0) * 1000.0}

    # Quick warmup
    for bsz in (1, 8, 16, 32):
        await asyncio.gather(*[gen(f"wu_{bsz}_{j}", staged["prompts"][j % 4]["token_ids"], 900000 + (j % 16), staged["warmup_tenants"][j % 16]) for j in range(bsz)])

    trace = make_zipf_trace(64, 1.0, 128, 25.0, 4, 1001)
    runs = {}
    for rep, ns in (("A", 100000), ("B", 200000)):
        t0 = time.perf_counter()
        async def _d(ev):
            ws = (t0 + ev["arrival_sec"]) - time.perf_counter()
            if ws > 0:
                await asyncio.sleep(ws)
            e = staged["tenants_v2"][str(ev["uid"])] if ev["version"] == 2 else staged["tenants_v1"][ev["uid"]]
            return ev["req_idx"], await gen(f"diag_{rep}_{ev['req_idx']}", staged["prompts"][ev["prompt_idx"]]["token_ids"], ns + ev["uid"] + (100 if ev["version"] == 2 else 0), e)
        res = await asyncio.gather(*[_d(ev) for ev in trace])
        runs[rep] = dict(res)

    exact = sum(1 for i in range(128) if runs["A"][i]["toks"] == runs["B"][i]["toks"])
    ttfts = sorted(runs["A"][i]["ttft_ms"] for i in range(128))
    tpots = [runs["A"][i]["tpot_ms"] for i in range(128)]
    print(
        f"[VLLM DIAG mode={os.environ.get('DELTADB_LORA_BI_MODE')} splitk={os.environ.get('DELTADB_ORDERED_SPLIT_K')} gdc={os.environ.get('DELTADB_USE_GDC')} eager={eager}] "
        f"native_A_vs_B={exact}/128 ({100.0*exact/128:.2f}%) | TTFT_mean={statistics.mean(ttfts):.2f}ms P99={ttfts[int(0.99*127)]:.2f}ms | TPOT={statistics.mean(tpots):.2f}ms",
        flush=True,
    )
    try:
        engine.shutdown()
    except Exception:
        pass


if __name__ == "__main__":
    run_kernel_unit_test()
    eager = os.environ.get("DELTADB_DIAG_EAGER", "0") == "1"
    asyncio.run(run_vllm_diag(eager))
