#!/usr/bin/env python3
"""Quick H100 probe: verify R14 Fixed-K-Chunk (SPLIT_K=16) Ordered-Reduction BI-LoRA
achieves 100% batch-invariance (B=1 repeat, B=1 vs B=8, B=1 vs B=16, B=1 vs B=32) AND
measure decode TPOT / TTFT speedup vs R13 split_k=1 and Stock Default!"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"


async def main() -> None:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.layers.batch_invariant import vllm_is_batch_invariant

    mode = os.environ.get("DELTADB_R14_MODE", "ordered")
    staged = json.loads(Path("/tmp/r14_nvme/staged_manifest.json").read_text(encoding="utf-8"))
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model="/tmp/r5_m12/assets/qwen3-8b", dtype="bfloat16", enable_lora=True,
        max_loras=16, max_cpu_loras=16, max_lora_rank=16,
        max_model_len=2048, gpu_memory_utilization=0.62,
        enable_prefix_caching=False, enforce_eager=False,
    ))
    sp = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)

    async def gen(req_id, p_ids, uid):
        e = staged["tenants_v1"][uid]
        lr = LoRARequest(f"p_u{uid}", 100 + uid, "deltadb-state://" + e["state_path"])
        t0 = time.perf_counter()
        ft = lt = None
        toks = []
        async for o in engine.generate(TokensPrompt(prompt_token_ids=p_ids), sp, request_id=req_id, lora_request=lr):
            now = time.perf_counter()
            if o.outputs and len(o.outputs[0].token_ids) > 0:
                if ft is None:
                    ft = now
                lt = now
                toks = list(o.outputs[0].token_ids)
        t1 = lt or time.perf_counter()
        ft = ft or t1
        return {
            "toks": toks,
            "ttft_ms": (ft - t0) * 1000.0,
            "tpot_ms": ((t1 - ft) * 1000.0 / max(1, len(toks) - 1)),
            "e2e_ms": (t1 - t0) * 1000.0,
        }

    # Warmup
    await asyncio.gather(*[gen(f"wu_{i}", staged["prompts"][i % 4]["token_ids"], i % 8) for i in range(16)])

    # B=1 references for 16 (uid, prompt) pairs
    refs = []
    for i in range(16):
        r1 = await gen(f"b1a_{i}", staged["prompts"][i % 4]["token_ids"], i % 8)
        refs.append(r1["toks"])
    r_rep = await gen("b1b_0", staged["prompts"][0]["token_ids"], 0)
    b1_rep = (r_rep["toks"] == refs[0])

    # B=8, B=16, B=32 concurrent bursts
    out_summary = {"mode": mode, "vllm_bi": bool(vllm_is_batch_invariant()), "b1_repeat": b1_rep}
    for bsz in (8, 16, 32):
        t0 = time.perf_counter()
        res = await asyncio.gather(*[gen(f"b{bsz}_{i}", staged["prompts"][i % 4]["token_ids"], i % 8) for i in range(bsz)])
        wall = (time.perf_counter() - t0) * 1000.0
        matches = sum(1 for i in range(bsz) if res[i]["toks"] == refs[i % 16])
        out_summary[f"B{bsz}"] = {
            "exact_match": f"{matches}/{bsz}",
            "wall_ms": round(wall, 2),
            "ttft_mean_ms": round(statistics.mean(r["ttft_ms"] for r in res), 2),
            "tpot_mean_ms": round(statistics.mean(r["tpot_ms"] for r in res), 2),
            "e2e_mean_ms": round(statistics.mean(r["e2e_ms"] for r in res), 2),
        }
    print(f"[R14 PROBE {mode}] {json.dumps(out_summary)}", flush=True)
    try:
        engine.shutdown()
    except Exception:
        pass


if __name__ == "__main__":
    asyncio.run(main())
