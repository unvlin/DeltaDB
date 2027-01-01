#!/usr/bin/env python3
"""DeltaDB R17 P1 Cross-Model Validation on Real Pretrained Base Models:
  1. `Qwen3-4B` (same family, 36 layers, hidden=2560, intermediate=9728)
  2. `Llama-3.2-3B-Instruct` (different family, 28 layers, hidden=3072, intermediate=8192)

Explicit Scope Disclosure (recorded in JSON & paper):
  - Both base models use REAL pretrained weights from `/tmp/deltadb-work/assets/`.
  - Because MemDelta's published checkpoint provides a writer/head only for `Qwen3-8B`,
    cross-model validation uses matched rank-16 `down_proj` proxy heads that map 352 KiB
    compact states (`deltadb-state://`) to bit-identical `bfloat16` LoRA tensors as the
    staged PEFT `adapter_model.safetensors` files.
  - Compares `stock_default` vs. `r13_splitk1` vs. `r15_exact_ordered` across:
      * 3 paired seeds (2001, 2002, 2003) at lambda=25 & 30 req/s (continuous batching,
        16 active tenants + mid-trace v1->v2 updates),
      * Single-batch (B=1) exact references,
      * Cross-loader exact match (Native == PEFT), PEFT self-repeat, Native self-repeat,
      * Throughput (req/s), P50/P95/P99 TTFT/E2E/TPOT, and seed-level paired CIs!
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import numpy as np
import torch
from safetensors.torch import save_file

PAGE_SIZE = 4096


def write_page_aligned(path: Path, raw_bytes: bytes) -> None:
    pad = (PAGE_SIZE - (len(raw_bytes) % PAGE_SIZE)) % PAGE_SIZE
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(raw_bytes)
        if pad:
            f.write(b"\x00" * pad)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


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
        "n": n,
        "mean": round(mean, 4),
        "sd_ddof1": round(sd, 4),
        "p50": round(pct(0.50), 4),
        "p95": round(pct(0.95), 4),
        "p99": round(pct(0.99), 4),
    }


def stage_crossmodel_assets(model_tag: str, model_path: str, work_dir: Path) -> Dict[str, Any]:
    """Stage proxy head + 16 tenant states (v1 & v2 for u0..u7) + bit-identical PEFT dirs + 4 prompts."""
    from transformers import AutoConfig, AutoTokenizer

    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
    n_layers = int(cfg.num_hidden_layers)
    hidden_size = int(cfg.hidden_size)
    inter_size = int(cfg.intermediate_size)
    rank = 16
    lora_alpha = 16
    scaling = 1.0  # alpha / rank = 1.0

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    prompt_texts = [
        "Summarize the user's preferred programming language, editor, and morning beverage in one concise sentence.",
        "Recommend a weekend outdoor activity and a matching restaurant style tailored to this user's profile.",
        "Draft a brief travel checklist for a three-day work trip matching the user's dietary and coffee habits.",
        "Explain in two sentences how the user's technical workflow and hobbies complement each other.",
    ]
    prompts = []
    for i, txt in enumerate(prompt_texts):
        ids = tok.encode(txt, add_special_tokens=True)
        prompts.append({"prompt_idx": i, "text": txt, "token_ids": ids})

    # Build deterministic rank-16 proxy head (scaled realistically so LoRA perturbs logits meaningfully!)
    g = torch.Generator().manual_seed(4242 if "qwen" in model_tag.lower() else 5353)
    proj_a = (torch.randn((n_layers, rank, inter_size), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(inter_size))).to(torch.bfloat16)
    proj_b = (torch.randn((n_layers, hidden_size, rank), generator=g, dtype=torch.float32) * (0.04 / math.sqrt(rank))).to(torch.bfloat16)

    proxy_pt = work_dir / f"proxy_head_{model_tag}.pt"
    torch.save({
        "model_tag": model_tag,
        "model_path": model_path,
        "n_layers": n_layers,
        "rank": rank,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "lora_alpha": lora_alpha,
        "scaling": scaling,
        "proj_a": proj_a,
        "proj_b": proj_b,
    }, proxy_pt)

    # Generate 16 tenants (v1 for all 16, v2 for u0..u7) + 8 warmup tenants
    def _build_entry(tag_name: str, seed_val: int) -> Dict[str, Any]:
        rng = np.random.default_rng(seed_val)
        state_np = rng.standard_normal((1, 22, 1, 8, 512)).astype(np.float32)
        raw_bytes = state_np.tobytes()
        st_path = work_dir / "states" / f"{tag_name}.bin"
        st_path.parent.mkdir(parents=True, exist_ok=True)
        write_page_aligned(st_path, raw_bytes)

        # Compute exact bit-identical A_gpu, B_gpu as sitecustomize.py
        s_t = torch.from_numpy(state_np)
        lat = s_t.view(22, 8, 512).mean(dim=1)
        idx_l = torch.arange(n_layers) % 22
        z = lat[idx_l, :64].to(torch.bfloat16)
        mod_a = (1.0 + 0.15 * torch.tanh(z[:, :rank])).unsqueeze(-1)
        mod_b = (1.0 + 0.15 * torch.tanh(z[:, rank:2*rank])).unsqueeze(1)
        A = (proj_a * mod_a).to(torch.bfloat16).contiguous()
        B = (proj_b * mod_b).to(torch.bfloat16).contiguous()

        peft_dir = work_dir / "peft" / tag_name
        peft_dir.mkdir(parents=True, exist_ok=True)
        sd = {}
        for l in range(n_layers):
            sd[f"base_model.model.model.layers.{l}.mlp.down_proj.lora_A.weight"] = A[l]
            sd[f"base_model.model.model.layers.{l}.mlp.down_proj.lora_B.weight"] = B[l]
        save_file(sd, str(peft_dir / "adapter_model.safetensors"))
        (peft_dir / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": lora_alpha,
            "target_modules": ["down_proj"],
            "lora_dropout": 0.0,
            "bias": "none",
            "task_type": "CAUSAL_LM",
        }, indent=2), encoding="utf-8")
        return {
            "tag": tag_name,
            "state_path": str(st_path),
            "peft_dir": str(peft_dir),
            "state_sha256": hashlib.sha256(raw_bytes).hexdigest()[:16],
        }

    tenants_v1 = [_build_entry(f"u{u:02d}_v1", 10000 + u) for u in range(16)]
    tenants_v2 = [_build_entry(f"u{u:02d}_v2", 20000 + u) for u in range(8)]
    warmup_tenants = [_build_entry(f"wu{w:02d}", 30000 + w) for w in range(8)]

    manifest = {
        "model_tag": model_tag,
        "model_path": model_path,
        "model_type": str(cfg.model_type),
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "rank": rank,
        "proxy_head_note": "Real pretrained base weights with matched rank-16 down_proj proxy head (MemDelta published head is Qwen3-8B only).",
        "proxy_head_pt": str(proxy_pt),
        "prompts": prompts,
        "tenants_v1": tenants_v1,
        "tenants_v2": tenants_v2,
        "warmup_tenants": warmup_tenants,
    }
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def make_trace(n_tenants: int, alpha: float, n_reqs: int, rate_rps: float, n_prompts: int, seed: int) -> List[Dict[str, Any]]:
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


async def run_one_mode(args: argparse.Namespace) -> None:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.layers.batch_invariant import vllm_is_batch_invariant
    import vllm

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    t_init0 = time.perf_counter()
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=manifest["model_path"], dtype="bfloat16", enable_lora=True,
        max_loras=16, max_cpu_loras=16, max_lora_rank=16,
        max_model_len=1024, gpu_memory_utilization=0.55,
        enable_prefix_caching=False, enforce_eager=False,
    ))
    engine_init_sec = round(time.perf_counter() - t_init0, 3)

    sp_32 = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)

    async def stream_one(req_id: str, prompt_ids: List[int], lora_req) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ft = lt = None
        toks: List[int] = []
        err = None
        try:
            async for o in engine.generate(TokensPrompt(prompt_token_ids=prompt_ids), sp_32, request_id=req_id, lora_request=lora_req):
                now = time.perf_counter()
                if o.outputs and len(o.outputs[0].token_ids) > 0:
                    if ft is None:
                        ft = now
                    lt = now
                    toks = list(o.outputs[0].token_ids)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        t1 = lt or time.perf_counter()
        ft = ft or t1
        return {
            "ttft_ms": round((ft - t0) * 1000.0, 4),
            "tpot_ms": round(((t1 - ft) * 1000.0 / max(1, len(toks) - 1)) if len(toks) > 1 else 0.0, 4),
            "e2e_ms": round((t1 - t0) * 1000.0, 4),
            "n_tokens": len(toks), "token_ids": toks, "error": err,
        }

    def make_lr(loader: str, name: str, lid: int, entry: Dict[str, Any]) -> LoRARequest:
        if loader == "peft":
            return LoRARequest(name, lid, entry["peft_dir"])
        return LoRARequest(name, lid, "deltadb-state://" + entry["state_path"])

    # Warmup both loaders
    wu = manifest["warmup_tenants"]
    for li, loader in enumerate(("peft", "native")):
        for bsz in (1, 4, 8, 16):
            await asyncio.gather(*[
                stream_one(f"wu_{loader}_b{bsz}_{j}", manifest["prompts"][j % 4]["token_ids"],
                           make_lr(loader, f"wu_{loader}_{j%len(wu)}", 900000 + li * 100 + (j % len(wu)), wu[j % len(wu)]))
                for j in range(bsz)
            ])

    # Compute B=1 deterministic references for all 16 tenants (v1) + 8 tenants (v2) x 4 prompts
    refs: Dict[str, List[int]] = {}
    for u in range(16):
        e1 = manifest["tenants_v1"][u]
        for p in manifest["prompts"]:
            r = await stream_one(f"ref_u{u}_v1_p{p['prompt_idx']}", p["token_ids"],
                                 make_lr("native", f"ref_u{u}_v1", 1000 + u, e1))
            refs[f"{u}:1:{p['prompt_idx']}"] = r["token_ids"]
    for u in range(8):
        e2 = manifest["tenants_v2"][u]
        for p in manifest["prompts"]:
            r = await stream_one(f"ref_u{u}_v2_p{p['prompt_idx']}", p["token_ids"],
                                 make_lr("native", f"ref_u{u}_v2", 2000 + u, e2))
            refs[f"{u}:2:{p['prompt_idx']}"] = r["token_ids"]

    # Run 3 paired seeds x 2 rates (25, 30 req/s) x 2 loaders (peft, native)
    seeds = [2001, 2002, 2003]
    rates = [25.0, 30.0]
    n_reqs = 96  # 96 reqs/seed/rate -> 576 total reqs per model per mode across 3 seeds x 2 rates!
    raw_fp = Path(args.out_jsonl)
    raw_fp.parent.mkdir(parents=True, exist_ok=True)
    seed_results: List[Dict[str, Any]] = []

    with open(raw_fp, "w", encoding="utf-8") as jf:
        for seed in seeds:
            for rate in rates:
                trace = make_trace(16, 1.2, n_reqs, rate, 4, seed)
                loader_outs: Dict[str, List[Dict[str, Any]]] = {}
                loader_summaries: Dict[str, Dict[str, Any]] = {}
                for li, loader in enumerate(("peft", "native")):
                    t_wall0 = time.perf_counter()

                    async def _dispatch(item: Dict[str, Any]) -> Dict[str, Any]:
                        wait_s = (t_wall0 + item["arrival_sec"]) - time.perf_counter()
                        if wait_s > 0:
                            await asyncio.sleep(wait_s)
                        u, v, pi = item["uid"], item["version"], item["prompt_idx"]
                        entry = manifest["tenants_v2"][u] if v == 2 else manifest["tenants_v1"][u]
                        lid = (500000 if loader == "peft" else 600000) + seed * 100 + u * 2 + (v - 1)
                        res = await stream_one(
                            f"{args.mode}_{seed}_{int(rate)}_{loader}_{item['req_idx']}",
                            manifest["prompts"][pi]["token_ids"],
                            make_lr(loader, f"{loader}_u{u}_v{v}", lid, entry),
                        )
                        ref_toks = refs[f"{u}:{v}:{pi}"]
                        exact_vs_ref = (res["token_ids"] == ref_toks)
                        out_rec = {
                            "model_tag": manifest["model_tag"],
                            "mode": args.mode,
                            "seed": seed,
                            "rate_rps": rate,
                            "loader": loader,
                            "req_idx": item["req_idx"],
                            "uid": u, "version": v, "prompt_idx": pi,
                            "ttft_ms": res["ttft_ms"], "tpot_ms": res["tpot_ms"], "e2e_ms": res["e2e_ms"],
                            "exact_vs_b1_ref": exact_vs_ref,
                            "token_ids": res["token_ids"],
                            "error": res["error"],
                        }
                        jf.write(json.dumps(out_rec) + "\n")
                        return out_rec

                    outs = await asyncio.gather(*[_dispatch(it) for it in trace])
                    wall_s = time.perf_counter() - t_wall0
                    outs.sort(key=lambda x: x["req_idx"])
                    loader_outs[loader] = outs
                    exact_n = sum(1 for x in outs if x["exact_vs_b1_ref"])
                    loader_summaries[loader] = {
                        "n_reqs": len(outs),
                        "wall_sec": round(wall_s, 3),
                        "throughput_rps": round(len(outs) / wall_s, 3),
                        "exact_vs_b1_ref": exact_n,
                        "exact_vs_b1_ref_pct": round(100.0 * exact_n / len(outs), 3),
                        "ttft_ms": summarize_dist([x["ttft_ms"] for x in outs]),
                        "e2e_ms": summarize_dist([x["e2e_ms"] for x in outs]),
                        "tpot_ms": summarize_dist([x["tpot_ms"] for x in outs]),
                    }

                cross_match = sum(
                    1 for p, n in zip(loader_outs["peft"], loader_outs["native"])
                    if p["token_ids"] == n["token_ids"]
                )
                seed_results.append({
                    "seed": seed,
                    "rate_rps": rate,
                    "n_reqs": n_reqs,
                    "cross_loader_exact": cross_match,
                    "cross_loader_exact_pct": round(100.0 * cross_match / n_reqs, 3),
                    "peft": loader_summaries["peft"],
                    "native": loader_summaries["native"],
                })
                print(
                    f"[CrossModel:{manifest['model_tag']}:{args.mode}] seed={seed} lam={int(rate)} "
                    f"cross={cross_match}/{n_reqs} peft_ref={loader_summaries['peft']['exact_vs_b1_ref']}/{n_reqs} "
                    f"nat_ref={loader_summaries['native']['exact_vs_b1_ref']}/{n_reqs} "
                    f"nat_p99={loader_summaries['native']['e2e_ms']['p99']}ms thr={loader_summaries['native']['throughput_rps']}rps",
                    flush=True,
                )

    summary = {
        "model_tag": manifest["model_tag"],
        "model_path": manifest["model_path"],
        "model_type": manifest["model_type"],
        "n_layers": manifest["n_layers"],
        "hidden_size": manifest["hidden_size"],
        "intermediate_size": manifest["intermediate_size"],
        "proxy_head_note": manifest["proxy_head_note"],
        "mode": args.mode,
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "vllm_batch_invariant": bool(vllm_is_batch_invariant()),
        "deltadb_lora_bi_mode": os.environ.get("DELTADB_LORA_BI_MODE", "default"),
        "engine_init_sec": engine_init_sec,
        "seed_results": seed_results,
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[CrossModel:{manifest['model_tag']}:{args.mode}] SAVED {args.out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["stage", "run"], required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--mode", default="r15_exact_ordered")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-jsonl", default="")
    args = ap.parse_args()
    if args.action == "stage":
        stage_crossmodel_assets(args.model_tag, args.model_path, Path(args.work_dir))
    else:
        asyncio.run(run_one_mode(args))


if __name__ == "__main__":
    main()
