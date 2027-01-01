#!/usr/bin/env python3
"""Round 12: Low-Overhead Fixed-Tile split_k=1 Batch-Invariant LoRA Mode & Sustained >=3-Min High-Concurrency Stress Test.

Eliminates the +797.6 ms barrier-wave TTFT penalty of R11 by combining vLLM 0.12.0's built-in
VLLM_BATCH_INVARIANT=1 (FLASH_ATTN) with our 15-line isolated `get_lora_op_configs` overlay
enforcing constant tile sizes and `split_k=1` (eliminating tl.atomic_add across SMs and
batch-dependent tiling) symmetrically on ALL loaders with ZERO global drain and ZERO artificial delay.

Suites:
  Part 1: In-worker `.clone()` all-64 adapter x 36-layer loaded-tensor audit under BI-LoRA mode.
  Part 2: Unconstrained Async Continuous Batching at lambda=20 req/s (6 matched R8/R10 seeds 1001..1006,
          128 Poisson reqs/trace, 64 adapters + 8 v1->v2 churn, 4 conditions: peft_A/B, native_A/B = 3,072 reqs)
          AND higher offered rate lambda=30 req/s (3 seeds 1001..1003, 4 conditions = 1,536 reqs).
          Measures exact first-token & full-32 agreement, top-2 margins on any divergence, TTFT/P99/E2E/rps,
          and df=5 trace-level paired CIs.
  Part 3: Sustained >= 185-second real-wall-time high-concurrency stress test (NO warmup counted!) at
          lambda=25 req/s (~4,625 real async requests) under BI-LoRA Native mode with live v1->v2
          version flips at t=60s and t=120s, verifying 0 errors, 0 stale version reads, flat memory,
          and windowed 30-second tail-latency trends.
"""

from __future__ import annotations

import asyncio
import datetime
import gc
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_BATCH_INVARIANT"] = "1"
os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
os.environ["VLLM_CACHE_ROOT"] = "/tmp/r12_vllm_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/r12_inductor_cache"
os.environ["TRITON_CACHE_DIR"] = "/tmp/r12_triton_cache"

import numpy as np
import torch
from safetensors.torch import save_file

PAGE_SIZE = 4096
DIVERSE_PROMPTS = [
    ("p0_travel_meal_tools", "Based on what you remember about me, recommend a weekend trip, a meal option, and a developer tool setup tailored to my preferences."),
    ("p1_architecture_review", "I am designing a low-latency distributed key-value service for my team. Given my programming language and tooling preferences, suggest a concrete tech stack, editor workflow, and three reliability pitfalls to avoid."),
    ("p2_weekend_itinerary", "Plan a detailed Saturday itinerary starting from my morning coffee routine, including an outdoor activity near where I live and a safe dinner recommendation that respects my dietary needs."),
    ("p3_concise_profile", "Summarize my city, diet, primary programming language, preferred editor, coffee drink, and favorite weekend hobby in one structured bullet list."),
]
TENANT_PROFILES = [
    ("Zurich", "strict vegetarian with peanut allergy", "Rust", "Neovim", "Ethiopian V60 pour-over", "alpine hiking"),
    ("Kyoto", "pescatarian", "C++", "Emacs", "ceremonial matcha latte", "road cycling"),
    ("Seattle", "vegan", "Python", "VS Code", "double espresso", "sea kayaking"),
    ("Munich", "Mediterranean", "Go", "Helix", "oat flat white", "indoor bouldering"),
    ("Toronto", "gluten-free", "TypeScript", "Zed", "nitro cold brew", "marathon running"),
    ("Singapore", "spicy Sichuan", "Java", "IntelliJ", "kopi-o kosong", "lap swimming"),
    ("Austin", "Tex-Mex vegetarian", "Zig", "Vim", "Colombian pour-over", "trail running"),
    ("Stockholm", "Nordic pescatarian", "Scala", "Sublime", "light-roast drip coffee", "cross-country skiing"),
    ("London", "dairy-free", "OCaml", "Neovim", "cortado", "rowing"),
    ("Tokyo", "low-carb", "Rust", "VS Code", "hand-drip siphon coffee", "day hiking"),
    ("Paris", "vegetarian", "Python", "Emacs", "espresso lungo", "urban sketching"),
    ("Sydney", "high-protein", "Go", "Zed", "long black", "coastal surfing"),
    ("Berlin", "vegan", "C++", "Helix", "aeropress", "gravel cycling"),
    ("Boston", "shellfish-free", "TypeScript", "VS Code", "iced americano", "sailing"),
    ("Vancouver", "vegetarian", "Rust", "Neovim", "cappuccino", "backcountry skiing"),
    ("Seoul", "pescatarian", "Python", "IntelliJ", "iced Americano", "mountain hiking"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_page_aligned(path: Path, raw_bytes: bytes) -> int:
    orig_len = len(raw_bytes)
    pad = (PAGE_SIZE - (orig_len % PAGE_SIZE)) % PAGE_SIZE
    with open(path, "wb") as f:
        f.write(raw_bytes)
        if pad:
            f.write(b"\x00" * pad)
        f.flush()
        os.fsync(f.fileno())
    return orig_len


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


def paired_ci(a: List[float], b: List[float], seed: int = 2026) -> Dict[str, Any]:
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 0 else 0.0
    t_map = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706}
    t_crit = t_map.get(n - 1, 1.96)
    t_lo, t_hi = mean_d - t_crit * se_d, mean_d + t_crit * se_d
    rng = random.Random(seed)
    boots = sorted(statistics.mean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(10000))
    b_lo, b_hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]
    return {
        "n_pairs": n, "df": n - 1, "mean_diff_a_minus_b": round(mean_d, 4), "sd_diff_ddof1": round(sd_d, 4),
        "t_ci_95": [round(t_lo, 4), round(t_hi, 4)], "bootstrap_ci_95": [round(b_lo, 4), round(b_hi, 4)],
        "ci_excludes_zero_t": bool(t_lo > 0 or t_hi < 0), "ci_excludes_zero_boot": bool(b_lo > 0 or b_hi < 0),
    }


def export_peft_dir(peft_dir: Path, A_bf16_cpu: torch.Tensor, B_bf16_cpu: torch.Tensor, base_dir: str) -> None:
    peft_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA", "auto_mapping": None, "base_model_name_or_path": base_dir,
        "revision": None, "task_type": "CAUSAL_LM", "inference_mode": True,
        "r": 16, "target_modules": ["down_proj"], "lora_alpha": 512,
        "lora_dropout": 0.0, "fan_in_fan_out": False, "bias": "none",
        "use_rslora": False, "modules_to_save": None, "init_lora_weights": True,
    }
    (peft_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tensors = {}
    for layer in range(int(A_bf16_cpu.shape[1])):
        pref = f"base_model.model.model.layers.{layer}.mlp.down_proj"
        tensors[f"{pref}.lora_A.weight"] = A_bf16_cpu[0, layer].contiguous()
        tensors[f"{pref}.lora_B.weight"] = B_bf16_cpu[0, layer].transpose(0, 1).contiguous()
    st_path = peft_dir / "adapter_model.safetensors"
    save_file(tensors, str(st_path))
    fd = os.open(str(st_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@torch.no_grad()
def prepare_tenants(stage_dir: Path, nvme_dir: Path) -> Dict[str, Any]:
    repo_dir = stage_dir / "repo"
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from memdelta._compiler import CompilerModel
    from memdelta._compiler.lora.merger import combine_lora
    from memdelta.checkpoint import load_writer
    from memdelta.state import pack_state, unpack_state

    assets = stage_dir / "assets"
    base_dir, mb_dir = assets / "qwen3-8b", assets / "modernbert"
    comp_path = assets / "compiler" / "pytorch_model.bin"
    writer_path = stage_dir / "ckpt" / "writer.safetensors"
    device = torch.device("cuda:0")
    compiler_sha = sha256_file(comp_path)
    writer_sha = sha256_file(writer_path)

    print("[Stage] Building 64 v1 + 8 v2 + 16 warmup real MemDelta tenants...", flush=True)
    writer, _, _ = load_writer(writer_path, compiler_sha256=compiler_sha, device=device)
    writer.eval()
    compiler = CompilerModel.from_checkpoint(
        str(comp_path), device=str(device), use_flash_attn=False,
        base_model_path=str(base_dir), ctx_encoder_path=str(mb_dir),
    )
    tokenizer = compiler.get_tokenizer()
    param = next(compiler.head.parameters())
    lora_bias_gpu = compiler.head.get_head_bias() if compiler.config.head.use_bias else None

    prompts = []
    for pname, ptxt in DIVERSE_PROMPTS:
        enc = tokenizer.apply_chat_template([{"role": "user", "content": ptxt}], add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
        ids = (enc[0] if isinstance(enc, torch.Tensor) else enc["input_ids"][0]).tolist()
        prompts.append({"name": pname, "token_ids": ids})

    nvme_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "head": compiler.head.cpu().eval(),
        "bias": {m: {k: v.cpu() for k, v in d.items()} for m, d in lora_bias_gpu.items()} if lora_bias_gpu else None,
        "n_layers": 36, "rank": 16, "lora_alpha": 512,
    }, str(nvme_dir / "hyperlora_head_only.pt"))
    compiler.head.to(device).eval()

    def _stage_one(tag: str, h_t: torch.Tensor) -> Dict[str, Any]:
        h_p = pack_state(h_t.detach().cpu().float(), 22).contiguous()
        l_priv = compiler.head(unpack_state(h_p.to(device), 36).to(device=param.device, dtype=param.dtype))
        l_comb = combine_lora(l_priv, torch.tensor([1], device=device), lora_bias=lora_bias_gpu)
        A_cpu = l_comb["down_proj"]["A"].to(torch.bfloat16).cpu()
        B_cpu = l_comb["down_proj"]["B"].to(torch.bfloat16).cpu()
        sp = nvme_dir / f"state_{tag}.bin"
        slen = write_page_aligned(sp, h_p.numpy().tobytes())
        pdir = nvme_dir / f"peft_{tag}"
        export_peft_dir(pdir, A_cpu, B_cpu, str(base_dir))
        return {"tag": tag, "state_path": str(sp), "state_len": slen, "peft_dir": str(pdir)}

    tenants_v1, tenants_v2, warmup_tenants = [], {}, []
    for idx in range(80):
        city, diet, lang, editor, coffee, hobby = TENANT_PROFILES[idx % 16]
        is_wu = idx >= 64
        tag = f"wu_{idx - 64:02d}" if is_wu else f"u{idx:03d}_v1"
        sess = f"[Session | id={tag}:s01]\n[User] I live in {city} (user {idx}), follow a {diet} diet, build systems in {lang} with {editor}, drink {coffee}, and enjoy {hobby} on weekends.\n[Assistant] Noted preferences for user {idx} in {city}."
        h1 = writer.update(None, compiler.encode_session(sess))
        e1 = _stage_one(tag, h1)
        e1["uid"] = idx if not is_wu else idx - 64
        if is_wu:
            warmup_tenants.append(e1)
        else:
            tenants_v1.append(e1)
            if idx < 8:
                s2 = f"[Session | id=u{idx:03d}:s02]\n[User] Update for user {idx}: I relocated to Lisbon, switched to Elixir and Helix, and now prefer espresso with pastel de nata and coastal surfing.\n[Assistant] Updated profile for user {idx} to Lisbon/Elixir/surfing."
                h2 = writer.update(h1, compiler.encode_session(s2))
                e2 = _stage_one(f"u{idx:03d}_v2", h2)
                e2["uid"] = idx
                tenants_v2[idx] = e2

    del compiler, writer
    gc.collect()
    torch.cuda.empty_cache()
    return {"prompts": prompts, "tenants_v1": tenants_v1, "tenants_v2": tenants_v2, "warmup_tenants": warmup_tenants, "compiler_sha256": compiler_sha, "writer_sha256": writer_sha}


def make_zipf_trace(n_tenants: int, alpha: float, n_reqs: int, rate_rps: float, n_prompts: int, seed: int) -> List[Dict[str, Any]]:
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


def extract_top2_margin(lp_dict) -> float:
    if not lp_dict:
        return 0.0
    items = sorted(lp_dict.values(), key=lambda x: x.logprob, reverse=True)
    return round(float(items[0].logprob - items[1].logprob), 6) if len(items) >= 2 else 0.0


async def run_r12(staged: Dict[str, Any], stage_dir: Path, out_dir: Path) -> Dict[str, Any]:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.layers.batch_invariant import vllm_is_batch_invariant

    tel_file = out_dir / "worker_loader_telemetry.jsonl"
    audit64_file = out_dir / "worker_all64_cloned_audit.jsonl"
    for fp in (tel_file, audit64_file):
        if fp.exists():
            fp.unlink()

    def read_jsonl(fp: Path) -> List[Dict[str, Any]]:
        if not fp.exists():
            return []
        return [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]

    print(f"[Engine] Initializing vLLM 0.12.0 AsyncLLMEngine (vllm_is_batch_invariant={vllm_is_batch_invariant()}, DELTADB_LORA_BATCH_INVARIANT={os.environ.get('DELTADB_LORA_BATCH_INVARIANT')})...", flush=True)
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=str(stage_dir / "assets" / "qwen3-8b"), dtype="bfloat16", enable_lora=True,
        max_loras=16, max_cpu_loras=16, max_lora_rank=16,
        max_model_len=2048, gpu_memory_utilization=0.68,
        enable_prefix_caching=False, enforce_eager=False,
    ))
    sp_32_lp = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True, logprobs=2)
    sp_32 = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    async def stream_one(req_id: str, prompt_ids: List[int], sp, lora_req) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ft = lt = None
        toks: List[int] = []
        lps = None
        async for o in engine.generate(TokensPrompt(prompt_token_ids=prompt_ids), sp, request_id=req_id, lora_request=lora_req):
            now = time.perf_counter()
            if o.outputs and len(o.outputs[0].token_ids) > 0:
                if ft is None:
                    ft = now
                lt = now
                toks = list(o.outputs[0].token_ids)
                lps = o.outputs[0].logprobs
        t1 = lt or time.perf_counter()
        ft = ft or t1
        margins = [extract_top2_margin(step) for step in lps] if lps else []
        return {
            "ttft_ms": round((ft - t0) * 1000.0, 4),
            "tpot_ms": round(((t1 - ft) * 1000.0 / max(1, len(toks) - 1)) if len(toks) > 1 else 0.0, 4),
            "e2e_ms": round((t1 - t0) * 1000.0, 4),
            "n_tokens": len(toks),
            "token_ids": toks,
            "top2_margins": margins,
        }

    def make_lr(loader: str, name: str, lid: int, entry: Dict[str, Any]) -> LoRARequest:
        if loader == "peft":
            return LoRARequest(name, lid, entry["peft_dir"])
        return LoRARequest(name, lid, "deltadb-state://" + entry["state_path"])

    # =========================================================================
    # PART 1: In-Worker `.clone()` All-64 Adapter x 36-Layer Audit
    # =========================================================================
    print("[Part 1] Running in-worker .clone() all-64 adapter x 36-layer audit under BI-LoRA mode...", flush=True)
    lid_c = 100
    for uid in range(64):
        e = staged["tenants_v1"][uid]
        for loader, tag in (("peft", f"audit64_peft_u{uid}"), ("native", f"audit64_native_u{uid}")):
            lid_c += 1
            await stream_one(f"a64_{tag}", staged["prompts"][0]["token_ids"], sp_1, make_lr(loader, tag, lid_c, e))
    a64 = read_jsonl(audit64_file)
    part1_audit = {
        "n_adapters": len(a64),
        "max_abs_diff_A": max(r["max_abs_diff_A"] for r in a64),
        "max_abs_diff_B_effective": max(r["max_abs_diff_B_effective"] for r in a64),
        "adapters_36_of_36_zero_diff": sum(1 for r in a64 if r["zero_diff_eff_layers"] == 36),
    }
    print(f"[Part 1] ALL-64 CLONED AUDIT: {part1_audit}", flush=True)

    # Prewarm both loaders
    wu_trace = make_zipf_trace(16, 1.0, 16, 20.0, len(staged["prompts"]), 999)
    for ci, loader in enumerate(("peft", "native")):
        async def _wu(ev):
            await asyncio.sleep(ev["arrival_sec"])
            return await stream_one(f"wu_{loader}_{ev['req_idx']}", staged["prompts"][ev["prompt_idx"]]["token_ids"], sp_32, make_lr(loader, f"wu_{loader}_{ev['uid']}", 50000 + ci * 100 + ev["uid"], staged["warmup_tenants"][ev["uid"]]))
        await asyncio.gather(*[_wu(ev) for ev in wu_trace])

    # =========================================================================
    # PART 2: Unconstrained Async CB under Fixed-Tile split_k=1 BI-LoRA Mode
    #   (A) lambda=20 req/s: 6 matched R8/R10 seeds [1001..1006] x 128 reqs x 4 conds = 3,072 reqs
    #   (B) lambda=30 req/s: 3 matched seeds [1001..1003] x 128 reqs x 4 conds = 1,536 reqs
    # =========================================================================
    async def run_rate_suite(rate_rps: float, seeds: List[int], ns_offset: int, out_jsonl: Path) -> Dict[str, Any]:
        conds = ("peft_A", "peft_B", "native_A", "native_B")
        orders = [list(conds[i % 4:] + conds[:i % 4]) for i in range(len(seeds))]
        per_trace: Dict[str, List[Dict[str, Any]]] = {c: [] for c in conds}
        recs_map: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {c: {} for c in conds}
        all_rows = []

        print(f"[Part 2] Running BI-LoRA Unconstrained Async CB at lambda={rate_rps} req/s ({len(seeds)} seeds x 4 conds x 128 reqs = {len(seeds)*4*128} reqs)...", flush=True)
        for s_idx, (seed, order) in enumerate(zip(seeds, orders)):
            trace = make_zipf_trace(64, 1.0, 128, rate_rps, len(staged["prompts"]), seed)
            for pos, cond in enumerate(order):
                loader = "peft" if cond.startswith("peft") else "native"
                c_idx = conds.index(cond)
                ns = ns_offset + s_idx * 10000 + c_idx * 1000
                tel_b = len(read_jsonl(tel_file))
                inf = {"cur": 0, "max": 0}
                t0 = time.perf_counter()

                async def _d(ev):
                    sched = t0 + ev["arrival_sec"]
                    ws = sched - time.perf_counter()
                    if ws > 0:
                        await asyncio.sleep(ws)
                    t_sub = time.perf_counter()
                    lag_ms = max(0.0, (t_sub - sched) * 1000.0)
                    inf["cur"] += 1
                    inf["max"] = max(inf["max"], inf["cur"])
                    e = staged["tenants_v2"][ev["uid"]] if ev["version"] == 2 else staged["tenants_v1"][ev["uid"]]
                    lid = ns + ev["uid"] + (100 if ev["version"] == 2 else 0)
                    try:
                        r = await stream_one(f"bi_{int(rate_rps)}_s{seed}_{cond}_r{ev['req_idx']}", staged["prompts"][ev["prompt_idx"]]["token_ids"], sp_32_lp, make_lr(loader, f"bi_{int(rate_rps)}_s{seed}_{cond}_u{ev['uid']}_v{ev['version']}", lid, e))
                    finally:
                        inf["cur"] -= 1
                    return {
                        "rate_rps": rate_rps, "seed": seed, "condition": cond, "req_idx": ev["req_idx"],
                        "uid": ev["uid"], "version": ev["version"], "prompt_idx": ev["prompt_idx"],
                        "submit_lag_ms": round(lag_ms, 4),
                        "user_ttft_ms": round(lag_ms + r["ttft_ms"], 4),
                        "user_e2e_ms": round(lag_ms + r["e2e_ms"], 4),
                        **r,
                    }

                outs = await asyncio.gather(*[_d(ev) for ev in trace])
                wall = time.perf_counter() - t0
                cold = len(read_jsonl(tel_file)) - tel_b
                outs.sort(key=lambda x: x["req_idx"])
                for r in outs:
                    recs_map[cond][(seed, r["req_idx"])] = r
                    all_rows.append(r)

                tm = {
                    "seed": seed, "pos": pos, "condition": cond, "wall_sec": round(wall, 3),
                    "throughput_rps": round(128.0 / wall, 3), "cold_loads": cold, "inflight_max": inf["max"],
                    "failures": sum(1 for r in outs if r["n_tokens"] != 32),
                    "ttft": summarize_dist([r["user_ttft_ms"] for r in outs]),
                    "tpot": summarize_dist([r["tpot_ms"] for r in outs]),
                    "e2e": summarize_dist([r["user_e2e_ms"] for r in outs]),
                }
                per_trace[cond].append(tm)
                print(f"  [BI lam={int(rate_rps)} s={seed}] {cond:9s} | rps={tm['throughput_rps']:5.2f} | TTFT={tm['ttft']['mean']:6.2f}ms (p99={tm['ttft']['p99']:7.2f}) | E2E={tm['e2e']['mean']:6.2f}ms | inf={inf['max']:2d}", flush=True)

        with open(out_jsonl, "w", encoding="utf-8") as f:
            for r in all_rows:
                f.write(json.dumps(r) + "\n")

        def _cmp_pair(c1: str, c2: str) -> Dict[str, Any]:
            keys = sorted(recs_map[c1].keys())
            f1 = sum(1 for k in keys if recs_map[c1][k]["token_ids"][0] == recs_map[c2][k]["token_ids"][0])
            f32 = sum(1 for k in keys if recs_map[c1][k]["token_ids"] == recs_map[c2][k]["token_ids"])
            v2_keys = [k for k in keys if recs_map[c1][k]["version"] == 2]
            v2_f32 = sum(1 for k in v2_keys if recs_map[c1][k]["token_ids"] == recs_map[c2][k]["token_ids"])
            divs = []
            for k in keys:
                ta, tb = recs_map[c1][k]["token_ids"], recs_map[c2][k]["token_ids"]
                if ta != tb:
                    td = next(i for i in range(len(ta)) if ta[i] != tb[i])
                    ma = recs_map[c1][k]["top2_margins"][td] if td < len(recs_map[c1][k]["top2_margins"]) else 0.0
                    mb = recs_map[c2][k]["top2_margins"][td] if td < len(recs_map[c2][k]["top2_margins"]) else 0.0
                    divs.append({"seed": k[0], "req_idx": k[1], "t_div": td, "margin_a": ma, "margin_b": mb})
            return {
                "n_pairs": len(keys), "first1": f1, "first1_pct": round(100.0 * f1 / len(keys), 2),
                "full32": f32, "full32_pct": round(100.0 * f32 / len(keys), 2),
                "v2_churn_full32": v2_f32, "v2_churn_total": len(v2_keys),
                "n_divergent": len(divs), "sample_divergences": divs[:10],
            }

        cons = {
            "peft_A_vs_peft_B": _cmp_pair("peft_A", "peft_B"),
            "native_A_vs_native_B": _cmp_pair("native_A", "native_B"),
            "native_A_vs_peft_A": _cmp_pair("native_A", "peft_A"),
            "native_B_vs_peft_A": _cmp_pair("native_B", "peft_A"),
        }
        print(f"  [BI lam={int(rate_rps)} CONSISTENCY]:", flush=True)
        for k, v in cons.items():
            print(f"    {k:22s}: first1={v['first1']}/{v['n_pairs']} ({v['first1_pct']}%), full32={v['full32']}/{v['n_pairs']} ({v['full32_pct']}%), v2={v['v2_churn_full32']}/{v['v2_churn_total']}", flush=True)

        paired = {}
        for mname, ext in (("ttft_mean_ms", lambda x: x["ttft"]["mean"]), ("ttft_p50_ms", lambda x: x["ttft"]["p50"]), ("ttft_p99_ms", lambda x: x["ttft"]["p99"]), ("tpot_mean_ms", lambda x: x["tpot"]["mean"]), ("e2e_mean_ms", lambda x: x["e2e"]["mean"]), ("throughput_rps", lambda x: x["throughput_rps"])):
            nat_s = [0.5 * (ext(per_trace["native_A"][i]) + ext(per_trace["native_B"][i])) for i in range(len(seeds))]
            peft_s = [0.5 * (ext(per_trace["peft_A"][i]) + ext(per_trace["peft_B"][i])) for i in range(len(seeds))]
            paired[f"native_minus_peft_{mname}"] = paired_ci(nat_s, peft_s)

        return {"rate_rps": rate_rps, "seeds": seeds, "consistency": cons, "per_trace": per_trace, "paired_ci_native_minus_peft": paired}

    suite_20 = await run_rate_suite(20.0, [1001, 1002, 1003, 1004, 1005, 1006], 100000, out_dir / "r12_part2_bi_lam20_per_request.jsonl")
    suite_30 = await run_rate_suite(30.0, [1001, 1002, 1003], 300000, out_dir / "r12_part2_bi_lam30_per_request.jsonl")

    # =========================================================================
    # PART 3: Sustained >= 185-Second High-Concurrency Stress Test (NO Warmup Counted!)
    #   Target: >= 185s real wall time at lambda=25 req/s (~4,625 requests) under BI-LoRA Native mode
    #   Live v1 -> v2 version flips at t=60s (uid 0..3) and t=120s (uid 4..7); verify 0 stale reads & 0 errors!
    # =========================================================================
    print("[Part 3] Recording exact v1 & v2 reference tokens for uid 0..7 before sustained stress test...", flush=True)
    ref_v1: Dict[Tuple[int, int], List[int]] = {}
    ref_v2: Dict[Tuple[int, int], List[int]] = {}
    for uid in range(8):
        for pi in range(len(staged["prompts"])):
            r1 = await stream_one(f"ref_v1_{uid}_{pi}", staged["prompts"][pi]["token_ids"], sp_32, make_lr("native", f"ref_v1_{uid}", 700000 + uid, staged["tenants_v1"][uid]))
            r2 = await stream_one(f"ref_v2_{uid}_{pi}", staged["prompts"][pi]["token_ids"], sp_32, make_lr("native", f"ref_v2_{uid}", 700100 + uid, staged["tenants_v2"][uid]))
            ref_v1[(uid, pi)] = r1["token_ids"]
            ref_v2[(uid, pi)] = r2["token_ids"]

    target_duration_sec = 185.0
    stress_rate = 25.0
    # Generate Poisson arrivals covering 185.0s (~4,625 requests)
    rng_s = random.Random(20261231)
    weights = [1.0 / ((i + 1) ** 1.0) for i in range(64)]
    tot_w = sum(weights)
    cdf, acc = [], 0.0
    for w in weights:
        acc += w / tot_w
        cdf.append(acc)
    cdf[-1] = 1.0
    stress_events = []
    t_arr = 0.0
    r_idx = 0
    while t_arr < target_duration_sec:
        if r_idx > 0:
            t_arr += rng_s.expovariate(stress_rate)
        if t_arr >= target_duration_sec:
            break
        u_r = rng_s.random()
        lo, hi = 0, 63
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u_r:
                lo = mid + 1
            else:
                hi = mid
        # Live version flip schedule: uid 0..3 flip to v2 at t=60s; uid 4..7 flip to v2 at t=120s
        ver = 1
        if lo < 4 and t_arr >= 60.0:
            ver = 2
        elif 4 <= lo < 8 and t_arr >= 120.0:
            ver = 2
        stress_events.append({"req_idx": r_idx, "arrival_sec": round(t_arr, 5), "uid": lo, "version": ver, "prompt_idx": rng_s.randrange(len(staged["prompts"]))})
        r_idx += 1

    print(f"[Part 3] Starting SUSTAINED {target_duration_sec:.0f}s stress test ({len(stress_events)} Poisson reqs at lambda={stress_rate} req/s, NO warmup counted)...", flush=True)
    tel_stress_start = len(read_jsonl(tel_file))
    stress_t0 = time.perf_counter()
    stress_inf = {"cur": 0, "max": 0}

    async def _disp_stress(ev):
        sched = stress_t0 + ev["arrival_sec"]
        ws = sched - time.perf_counter()
        if ws > 0:
            await asyncio.sleep(ws)
        t_sub = time.perf_counter()
        lag_ms = max(0.0, (t_sub - sched) * 1000.0)
        stress_inf["cur"] += 1
        stress_inf["max"] = max(stress_inf["max"], stress_inf["cur"])
        e = staged["tenants_v2"][ev["uid"]] if ev["version"] == 2 else staged["tenants_v1"][ev["uid"]]
        lid = 800000 + ev["uid"] + (100 if ev["version"] == 2 else 0)
        try:
            r = await stream_one(f"st_{ev['req_idx']}", staged["prompts"][ev["prompt_idx"]]["token_ids"], sp_32, make_lr("native", f"st_u{ev['uid']}_v{ev['version']}", lid, e))
        finally:
            stress_inf["cur"] -= 1
        stale_v1_match = False
        exact_v2_match = None
        if ev["uid"] < 8 and ev["version"] == 2:
            exact_v2_match = (r["token_ids"] == ref_v2[(ev["uid"], ev["prompt_idx"])])
            stale_v1_match = (r["token_ids"] == ref_v1[(ev["uid"], ev["prompt_idx"])] and ref_v1[(ev["uid"], ev["prompt_idx"])] != ref_v2[(ev["uid"], ev["prompt_idx"])])
        return {
            "req_idx": ev["req_idx"], "arrival_sec": ev["arrival_sec"], "uid": ev["uid"], "version": ev["version"],
            "prompt_idx": ev["prompt_idx"], "submit_lag_ms": round(lag_ms, 4),
            "user_ttft_ms": round(lag_ms + r["ttft_ms"], 4), "user_e2e_ms": round(lag_ms + r["e2e_ms"], 4),
            "tpot_ms": r["tpot_ms"], "n_tokens": r["n_tokens"],
            "exact_v2_match": exact_v2_match, "stale_v1_read": stale_v1_match,
        }

    stress_outs = await asyncio.gather(*[_disp_stress(ev) for ev in stress_events])
    stress_wall = time.perf_counter() - stress_t0
    stress_tel = read_jsonl(tel_file)[tel_stress_start:]
    stress_outs.sort(key=lambda x: x["req_idx"])

    # Windowed 30s trend buckets
    windows = []
    for w_i in range(6):
        lo_t, hi_t = w_i * 30.0, (w_i + 1) * 30.0 if w_i < 5 else 200.0
        sub = [r for r in stress_outs if lo_t <= r["arrival_sec"] < hi_t]
        windows.append({
            "window": f"{int(lo_t)}-{int(min(hi_t, stress_wall))}s",
            "n_reqs": len(sub),
            "ttft_mean_ms": round(statistics.mean(r["user_ttft_ms"] for r in sub), 2) if sub else 0,
            "ttft_p99_ms": summarize_dist([r["user_ttft_ms"] for r in sub])["p99"] if sub else 0,
            "e2e_mean_ms": round(statistics.mean(r["user_e2e_ms"] for r in sub), 2) if sub else 0,
        })

    v2_checked = [r for r in stress_outs if r["exact_v2_match"] is not None]
    stress_summary = {
        "real_wall_duration_sec": round(stress_wall, 2),
        "offered_rate_rps": stress_rate,
        "total_requests": len(stress_outs),
        "achieved_throughput_rps": round(len(stress_outs) / stress_wall, 3),
        "error_count": sum(1 for r in stress_outs if r["n_tokens"] != 32),
        "max_concurrent_inflight": stress_inf["max"],
        "cold_adapter_loads": len(stress_tel),
        "v2_version_checked_requests": len(v2_checked),
        "v2_exact_match_count": sum(1 for r in v2_checked if r["exact_v2_match"]),
        "stale_v1_read_count": sum(1 for r in v2_checked if r["stale_v1_read"]),
        "ttft_ms": summarize_dist([r["user_ttft_ms"] for r in stress_outs]),
        "tpot_ms": summarize_dist([r["tpot_ms"] for r in stress_outs]),
        "e2e_ms": summarize_dist([r["user_e2e_ms"] for r in stress_outs]),
        "worker_cuda_allocated_gib_range": [
            min(r["worker_cuda_allocated_gib"] for r in stress_tel) if stress_tel else None,
            max(r["worker_cuda_allocated_gib"] for r in stress_tel) if stress_tel else None,
        ],
        "device_mem_used_gib_range": [
            min(r["device_mem_used_gib"] for r in stress_tel) if stress_tel else None,
            max(r["device_mem_used_gib"] for r in stress_tel) if stress_tel else None,
        ],
        "windowed_30s_trend": windows,
    }
    print(f"[Part 3] SUSTAINED STRESS COMPLETE: wall={stress_summary['real_wall_duration_sec']}s | reqs={stress_summary['total_requests']} | rps={stress_summary['achieved_throughput_rps']} | errs={stress_summary['error_count']} | v2_exact={stress_summary['v2_exact_match_count']}/{stress_summary['v2_version_checked_requests']} | stale={stress_summary['stale_v1_read_count']} | TTFT={stress_summary['ttft_ms']['mean']}ms (p99={stress_summary['ttft_ms']['p99']}ms)", flush=True)

    return {
        "mechanism": "vLLM 0.12.0 built-in VLLM_BATCH_INVARIANT=1 (FLASH_ATTN) + isolated 15-line get_lora_op_configs fixed-tile split_k=1 overlay applied symmetrically to all loaders (zero global drain, zero barrier wait, zero venv edits; NOT zero-copy; NOT S-LoRA).",
        "part1_all64_cloned_audit": part1_audit,
        "part2a_bi_async_lam20_6seeds": suite_20,
        "part2b_bi_async_lam30_3seeds": suite_30,
        "part3_sustained_3min_stress_lam25": stress_summary,
    }


def main() -> None:
    t0 = time.perf_counter()
    stage_dir, nvme_dir, out_dir = Path("/tmp/r5_m12"), Path("/tmp/r12_nvme"), Path("/tmp/r12_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    import vllm
    print(f"=== ROUND 12 LOW-OVERHEAD BI-LoRA MODE & SUSTAINED 3-MIN STRESS | {torch.cuda.get_device_name(0)} | vLLM {vllm.__version__} ===", flush=True)
    staged = prepare_tenants(stage_dir, nvme_dir)
    res = asyncio.run(run_r12(staged, stage_dir, out_dir))
    payload = {
        "experiment": "r12_fixed_tile_splitk1_bi_lora_and_3min_stress",
        "run_utc_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "script_sha256": sha256_file(Path(__file__)),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        **res,
    }
    out_p = out_dir / "r12_low_overhead_repro_and_stress_results.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== ROUND 12 COMPLETE in {payload['total_wall_sec']:.1f}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
