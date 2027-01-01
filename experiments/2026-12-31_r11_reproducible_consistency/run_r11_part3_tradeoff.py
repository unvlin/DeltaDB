#!/usr/bin/env python3
"""Round 11 Part 3: Same-Offered-Load Tradeoff Study (Default Unconstrained Async vs. Synchronized-Wave B=8).

Reuses the already-staged 64 real MemDelta tenants + 16 warmup tenants in /tmp/r11_nvme/.
Runs 3 matched seeds [1001, 1002, 1003] x 128 Poisson requests (lambda=20 req/s, Zipf alpha=1.0,
64 adapters, max_loras=16, 32 decode tokens) under BOTH:
  - Default Unconstrained Async Continuous Batching (peft_r0/r1, native_r0/r1)
  - Synchronized-Wave B=8 Reproducibility Mode (peft_r0/r1, native_r0/r1), honestly charging
    wave-formation + barrier waiting time into user-perceived TTFT and E2E.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import math
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_CACHE_ROOT"] = "/tmp/r11_vllm_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/r11_inductor_cache"
os.environ["TRITON_CACHE_DIR"] = "/tmp/r11_triton_cache"

import torch

DIVERSE_PROMPTS = [
    ("p0_travel_meal_tools", "Based on what you remember about me, recommend a weekend trip, a meal option, and a developer tool setup tailored to my preferences."),
    ("p1_architecture_review", "I am designing a low-latency distributed key-value service for my team. Given my programming language and tooling preferences, suggest a concrete tech stack, editor workflow, and three reliability pitfalls to avoid."),
    ("p2_weekend_itinerary", "Plan a detailed Saturday itinerary starting from my morning coffee routine, including an outdoor activity near where I live and a safe dinner recommendation that respects my dietary needs."),
    ("p3_concise_profile", "Summarize my city, diet, primary programming language, preferred editor, coffee drink, and favorite weekend hobby in one structured bullet list."),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def summarize_dist(vals: List[float]) -> Dict[str, Any]:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return {"n": 0}
    mean = statistics.mean(s)
    sd = statistics.stdev(s) if n > 1 else 0.0

    def pct(p: float) -> float:
        idx = (n - 1) * p
        lo = int(math.floor(idx))
        hi = min(n - 1, lo + 1)
        return s[lo] + (idx - lo) * (s[hi] - s[lo])

    return {
        "n": n, "mean": round(mean, 4), "sd_ddof1": round(sd, 4),
        "p50": round(pct(0.50), 4), "p95": round(pct(0.95), 4), "p99": round(pct(0.99), 4),
        "min": round(s[0], 4), "max": round(s[-1], 4),
    }


def make_zipf_trace(n_tenants: int, alpha: float, n_reqs: int, rate_rps: float, n_prompts: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n_tenants)]
    tot = sum(weights)
    cdf = []
    acc = 0.0
    for w in weights:
        acc += w / tot
        cdf.append(acc)
    cdf[-1] = 1.0
    trace = []
    t_arr = 0.0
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
        trace.append({"req_idx": idx, "arrival_sec": round(t_arr, 5), "uid": lo, "prompt_idx": rng.randrange(n_prompts)})
    return trace


async def run_part3() -> Dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    base_dir = "/tmp/r5_m12/assets/qwen3-8b"
    nvme = Path("/tmp/r11_nvme")
    out_dir = Path("/tmp/r11_part3_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(base_dir)
    prompts = []
    for name, txt in DIVERSE_PROMPTS:
        enc = tok.apply_chat_template([{"role": "user", "content": txt}], add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
        ids = (enc[0] if isinstance(enc, torch.Tensor) else enc["input_ids"][0]).tolist()
        prompts.append({"name": name, "token_ids": ids})

    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=base_dir, dtype="bfloat16", enable_lora=True,
        max_loras=16, max_cpu_loras=16, max_lora_rank=16,
        max_model_len=2048, gpu_memory_utilization=0.68,
        enable_prefix_caching=False, enforce_eager=False,
    ))
    sp_32 = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)

    async def stream_one(req_id: str, prompt_ids: List[int], lora_req) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ft = lt = None
        toks: List[int] = []
        async for o in engine.generate(TokensPrompt(prompt_token_ids=prompt_ids), sp_32, request_id=req_id, lora_request=lora_req):
            now = time.perf_counter()
            if o.outputs and len(o.outputs[0].token_ids) > 0:
                if ft is None:
                    ft = now
                lt = now
                toks = list(o.outputs[0].token_ids)
        t1 = lt or time.perf_counter()
        ft = ft or t1
        return {
            "ttft_ms": round((ft - t0) * 1000.0, 4),
            "tpot_ms": round(((t1 - ft) * 1000.0 / max(1, len(toks) - 1)) if len(toks) > 1 else 0.0, 4),
            "e2e_ms": round((t1 - t0) * 1000.0, 4),
            "n_tokens": len(toks),
            "token_ids": toks,
        }

    def make_lr(loader: str, name: str, lid: int, tag: str) -> LoRARequest:
        if loader == "peft":
            return LoRARequest(name, lid, str(nvme / f"peft_{tag}"))
        return LoRARequest(name, lid, "deltadb-state://" + str(nvme / f"state_{tag}.bin"))

    # Comparable prewarm for both loaders
    print("[Part 3] Prewarming PEFT and Native on 16 warmup adapters...", flush=True)
    wu_trace = make_zipf_trace(16, 1.0, 16, 20.0, len(prompts), 999)
    for ci, loader in enumerate(("peft", "native")):
        async def _wu(ev):
            await asyncio.sleep(ev["arrival_sec"])
            return await stream_one(f"wu_{loader}_{ev['req_idx']}", prompts[ev["prompt_idx"]]["token_ids"], make_lr(loader, f"wu_{loader}_{ev['uid']}", 50000 + ci * 100 + ev["uid"], f"wu_{ev['uid']:02d}"))
        await asyncio.gather(*[_wu(ev) for ev in wu_trace])

    tradeoff_seeds = [1001, 1002, 1003]
    labels = ("async_peft_r0", "async_peft_r1", "async_native_r0", "async_native_r1", "wave8_peft_r0", "wave8_peft_r1", "wave8_native_r0", "wave8_native_r1")
    recs: Dict[str, List[Dict[str, Any]]] = {k: [] for k in labels}
    toks_map: Dict[str, Dict[Tuple[int, int], List[int]]] = {k: {} for k in labels}

    for s_idx, seed in enumerate(tradeoff_seeds):
        trace = make_zipf_trace(64, 1.0, 128, 20.0, len(prompts), seed)

        # (A) Default Unconstrained Async
        for ci, (label, loader) in enumerate((("async_peft_r0", "peft"), ("async_native_r0", "native"), ("async_peft_r1", "peft"), ("async_native_r1", "native"))):
            ns = 500000 + s_idx * 10000 + ci * 1000
            t0 = time.perf_counter()

            async def _da(ev):
                ws = (t0 + ev["arrival_sec"]) - time.perf_counter()
                if ws > 0:
                    await asyncio.sleep(ws)
                lr = make_lr(loader, f"tr_{label}_s{seed}_u{ev['uid']}", ns + ev["uid"], f"u{ev['uid']:03d}_v1")
                r = await stream_one(f"tr_{label}_s{seed}_r{ev['req_idx']}", prompts[ev["prompt_idx"]]["token_ids"], lr)
                return {**ev, **r}

            outs = await asyncio.gather(*[_da(ev) for ev in trace])
            wall = time.perf_counter() - t0
            for o in outs:
                toks_map[label][(seed, o["req_idx"])] = o["token_ids"]
            row = {
                "seed": seed, "mode": "default_async", "loader": loader,
                "wall_sec": round(wall, 3), "throughput_rps": round(128.0 / wall, 3),
                "ttft": summarize_dist([o["ttft_ms"] for o in outs]),
                "e2e": summarize_dist([o["e2e_ms"] for o in outs]),
            }
            recs[label].append(row)
            print(f"  [s={seed}] {label:16s} | wall={wall:5.2f}s | rps={row['throughput_rps']:5.2f} | TTFT={row['ttft']['mean']:6.2f}ms (p99={row['ttft']['p99']:7.2f}) | E2E={row['e2e']['mean']:6.2f}ms", flush=True)

        # (B) Synchronized-Wave B=8 Reproducibility Mode (at exact same offered load)
        for ci, (label, loader) in enumerate((("wave8_peft_r0", "peft"), ("wave8_native_r0", "native"), ("wave8_peft_r1", "peft"), ("wave8_native_r1", "native"))):
            ns = 600000 + s_idx * 10000 + ci * 1000
            t0 = time.perf_counter()
            all_outs = []
            for w_start in range(0, 128, 8):
                chunk = trace[w_start:w_start + 8]
                ws = (t0 + chunk[-1]["arrival_sec"]) - time.perf_counter()
                if ws > 0:
                    await asyncio.sleep(ws)
                t_sub = time.perf_counter()
                coros = []
                for ev in chunk:
                    lr = make_lr(loader, f"tr_{label}_s{seed}_u{ev['uid']}", ns + ev["uid"], f"u{ev['uid']:03d}_v1")
                    coros.append(stream_one(f"tr_{label}_s{seed}_r{ev['req_idx']}", prompts[ev["prompt_idx"]]["token_ids"], lr))
                w_outs = await asyncio.gather(*coros)
                for ev, r in zip(chunk, w_outs):
                    q_ms = max(0.0, (t_sub - (t0 + ev["arrival_sec"])) * 1000.0)
                    all_outs.append({**ev, **r, "queue_wait_ms": round(q_ms, 4), "user_ttft_ms": round(q_ms + r["ttft_ms"], 4), "user_e2e_ms": round(q_ms + r["e2e_ms"], 4)})
            wall = time.perf_counter() - t0
            for o in all_outs:
                toks_map[label][(seed, o["req_idx"])] = o["token_ids"]
            row = {
                "seed": seed, "mode": "sync_wave_B8", "loader": loader,
                "wall_sec": round(wall, 3), "throughput_rps": round(128.0 / wall, 3),
                "ttft": summarize_dist([o["user_ttft_ms"] for o in all_outs]),
                "exec_only_ttft": summarize_dist([o["ttft_ms"] for o in all_outs]),
                "e2e": summarize_dist([o["user_e2e_ms"] for o in all_outs]),
            }
            recs[label].append(row)
            print(f"  [s={seed}] {label:16s} | wall={wall:5.2f}s | rps={row['throughput_rps']:5.2f} | userTTFT={row['ttft']['mean']:6.2f}ms (p99={row['ttft']['p99']:7.2f}) | execTTFT={row['exec_only_ttft']['mean']:6.2f}ms | E2E={row['e2e']['mean']:6.2f}ms", flush=True)

    def _cmp(k1: str, k2: str) -> Dict[str, Any]:
        keys = sorted(toks_map[k1].keys())
        f1 = sum(1 for k in keys if toks_map[k1][k][0] == toks_map[k2][k][0])
        f32 = sum(1 for k in keys if toks_map[k1][k] == toks_map[k2][k])
        return {"first1": f1, "full32": f32, "total": len(keys), "full32_pct": round(100.0 * f32 / len(keys), 2)}

    cons = {
        "default_async_peft_r0_vs_r1": _cmp("async_peft_r0", "async_peft_r1"),
        "default_async_native_r0_vs_r1": _cmp("async_native_r0", "async_native_r1"),
        "default_async_native_r0_vs_peft_r0": _cmp("async_native_r0", "async_peft_r0"),
        "sync_wave8_peft_r0_vs_r1": _cmp("wave8_peft_r0", "wave8_peft_r1"),
        "sync_wave8_native_r0_vs_r1": _cmp("wave8_native_r0", "wave8_native_r1"),
        "sync_wave8_native_r0_vs_peft_r0": _cmp("wave8_native_r0", "wave8_peft_r0"),
    }
    print("\n[Part 3] CONSISTENCY (384 paired reqs):", flush=True)
    for k, v in cons.items():
        print(f"  {k:36s}: first1={v['first1']}/384, full32={v['full32']}/384 ({v['full32_pct']}%)", flush=True)

    payload = {
        "experiment": "r11_part3_same_offered_load_tradeoff",
        "run_utc_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "script_sha256": sha256_file(Path(__file__)),
        "seeds": tradeoff_seeds,
        "offered_load": "128 Poisson reqs/seed at lambda=20 req/s, Zipf alpha=1.0, 64 adapters, max_loras=16",
        "consistency_384_paired_reqs": cons,
        "per_trace_perf": recs,
    }
    out_p = out_dir / "r11_part3_tradeoff_results.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== R11 PART 3 COMPLETE -> {out_p} ===", flush=True)
    return payload


if __name__ == "__main__":
    asyncio.run(run_part3())
