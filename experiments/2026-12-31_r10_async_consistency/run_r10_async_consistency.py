#!/usr/bin/env python3
"""Round 10: Experimental Resolution of Asynchronous Output Consistency under Real vLLM 0.12.0 Continuous Batching.

Five-part H100 diagnostic & benchmark suite:
  Part 1: Full 64/64 adapter x 36-layer loaded-tensor audit inside EngineCore_DP0 (2,304 layer pairs).
  Part 2: Separate controlled fixed-batch diagnostic (B=8, B=16 simultaneous batches with logprobs=5;
          explicitly NOT claimed to represent unconstrained async).
  Part 3: Comparable untimed overlapping prewarm for all loaders (16 async reqs on dedicated warmup IDs).
  Part 4: Matched real vLLM 0.12.0 async continuous batching across 6 R8 seeds (1001..1006) x 128 reqs/trace
          x 6 conditions in counterbalanced order:
            (peft_A, peft_B, peft_C, native_A, native_B, mat18m)
          = 36 traces / 4,608 real async requests with fresh unique lora_int_id namespaces and logprobs=5!
          Gives 3 independent PEFT repetitions/seed (18 paired PEFT-vs-PEFT traces = 2,304 paired reqs)
          and within-Native repeatability (native_A vs native_B = 768 paired reqs).
  Part 5: Complete mismatch forensics (zero mismatches discarded): first divergent token index histogram,
          top-2 logprob margins at divergence under identical prefixes, rank-swap rate (runner-up token),
          plus isolated identical-prefix 1-step logprob check on any divergence with margin >= 0.05!
"""

from __future__ import annotations

import asyncio
import ctypes
import datetime
import gc
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_CACHE_ROOT"] = "/tmp/r10_vllm_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/r10_inductor_cache"
os.environ["TRITON_CACHE_DIR"] = "/tmp/r10_triton_cache"

import numpy as np
import torch
from safetensors.torch import save_file

PAGE_SIZE = 4096
_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
POSIX_FADV_DONTNEED = 4

DIVERSE_PROMPTS = [
    (
        "p0_travel_meal_tools",
        "Based on what you remember about me, recommend a weekend trip, a meal option, "
        "and a developer tool setup tailored to my preferences.",
    ),
    (
        "p1_architecture_review",
        "I am designing a low-latency distributed key-value service for my team. Given my "
        "programming language and tooling preferences, suggest a concrete tech stack, editor "
        "workflow, and three reliability pitfalls to avoid.",
    ),
    (
        "p2_weekend_itinerary",
        "Plan a detailed Saturday itinerary starting from my morning coffee routine, including "
        "an outdoor activity near where I live and a safe dinner recommendation that respects "
        "my dietary needs.",
    ),
    (
        "p3_concise_profile",
        "Summarize my city, diet, primary programming language, preferred editor, coffee drink, "
        "and favorite weekend hobby in one structured bullet list.",
    ),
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
        while True:
            b = f.read(1 << 20)
            if not b:
                break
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
        "n": n,
        "mean": round(mean, 4),
        "sd_ddof1": round(sd, 4),
        "p50": round(pct(0.50), 4),
        "p90": round(pct(0.90), 4),
        "p95": round(pct(0.95), 4),
        "p99": round(pct(0.99), 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }


def paired_ci(a: List[float], b: List[float], seed: int = 2026) -> Dict[str, Any]:
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 0 else 0.0
    t_crit_map = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469}
    t_crit = t_crit_map.get(n - 1, 1.96)
    t_lo = mean_d - t_crit * se_d
    t_hi = mean_d + t_crit * se_d

    rng = random.Random(seed)
    boots = sorted(statistics.mean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(10000))
    b_lo = boots[int(0.025 * len(boots))]
    b_hi = boots[int(0.975 * len(boots))]
    return {
        "n_pairs": n,
        "df": n - 1,
        "t_crit_95": t_crit,
        "mean_diff_a_minus_b": round(mean_d, 4),
        "sd_diff_ddof1": round(sd_d, 4),
        "t_ci_95": [round(t_lo, 4), round(t_hi, 4)],
        "bootstrap_ci_95": [round(b_lo, 4), round(b_hi, 4)],
        "ci_excludes_zero_t": bool(t_lo > 0 or t_hi < 0),
        "ci_excludes_zero_boot": bool(b_lo > 0 or b_hi < 0),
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
    n_layers = int(A_bf16_cpu.shape[1])
    tensors = {}
    for layer in range(n_layers):
        prefix = f"base_model.model.model.layers.{layer}.mlp.down_proj"
        tensors[f"{prefix}.lora_A.weight"] = A_bf16_cpu[0, layer].contiguous()
        tensors[f"{prefix}.lora_B.weight"] = B_bf16_cpu[0, layer].transpose(0, 1).contiguous()
    st_path = peft_dir / "adapter_model.safetensors"
    save_file(tensors, str(st_path))
    fd = os.open(str(st_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def pack_mat18m_flat(A_bf16_cpu: torch.Tensor, B_bf16_cpu: torch.Tensor) -> bytes:
    a_u8 = A_bf16_cpu[0].contiguous().view(torch.uint8).numpy().tobytes()
    b_t_u8 = B_bf16_cpu[0].transpose(1, 2).contiguous().view(torch.uint8).numpy().tobytes()
    return a_u8 + b_t_u8


@torch.no_grad()
def prepare_tenants_and_head(stage_dir: Path, nvme_dir: Path, n_tenants: int = 64, n_warmup: int = 16) -> Dict[str, Any]:
    repo_dir = stage_dir / "repo"
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from memdelta._compiler import CompilerModel
    from memdelta._compiler.lora.merger import combine_lora
    from memdelta.checkpoint import load_writer
    from memdelta.state import pack_state, unpack_state

    assets = stage_dir / "assets"
    base_dir = assets / "qwen3-8b"
    mb_dir = assets / "modernbert"
    comp_path = assets / "compiler" / "pytorch_model.bin"
    writer_path = stage_dir / "ckpt" / "writer.safetensors"
    device = torch.device("cuda:0")
    compiler_sha = sha256_file(comp_path)
    writer_sha = sha256_file(writer_path)

    print(f"[Stage] Loading pretrained Qwen3-8B + ModernBERT + MemDelta to build {n_tenants} + {n_warmup} warmup tenants...", flush=True)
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
        enc = tokenizer.apply_chat_template(
            [{"role": "user", "content": ptxt}],
            add_generation_prompt=True, return_tensors="pt", enable_thinking=False,
        )
        ids = (enc[0] if isinstance(enc, torch.Tensor) else enc["input_ids"][0]).tolist()
        prompts.append({"name": pname, "text": ptxt, "token_ids": ids, "len": len(ids)})

    med_txt = (
        "You are assisting me with planning my upcoming quarter. Based on my city, dietary restrictions, "
        "favorite coffee, programming languages, editor setup, and weekend outdoor hobbies, please produce "
        "a concise three-part plan covering: (1) a productive workstation and daily coding routine, "
        "(2) two nearby weekend outdoor trips reachable without long flights, and (3) three safe restaurant "
        "or home-cooked meal ideas that strictly respect my food preferences and allergies."
    )
    enc_m = tokenizer.apply_chat_template(
        [{"role": "user", "content": med_txt}],
        add_generation_prompt=True, return_tensors="pt", enable_thinking=False,
    )
    ids_m = (enc_m[0] if isinstance(enc_m, torch.Tensor) else enc_m["input_ids"][0]).tolist()
    prompts.append({"name": "p4_medium_quarter_plan", "text": med_txt, "token_ids": ids_m, "len": len(ids_m)})

    nvme_dir.mkdir(parents=True, exist_ok=True)
    head_bundle = {
        "head": compiler.head.cpu().eval(),
        "bias": {m: {k: v.cpu() for k, v in d.items()} for m, d in lora_bias_gpu.items()} if lora_bias_gpu else None,
        "n_layers": 36, "rank": 16, "lora_alpha": 512,
    }
    head_bundle_path = nvme_dir / "hyperlora_head_only.pt"
    torch.save(head_bundle, str(head_bundle_path))
    compiler.head.to(device).eval()

    total_to_build = n_tenants + n_warmup
    all_entries = []
    for idx in range(total_to_build):
        city, diet, lang, editor, coffee, hobby = TENANT_PROFILES[idx % len(TENANT_PROFILES)]
        is_warmup = idx >= n_tenants
        tag = f"wu_{idx - n_tenants:02d}" if is_warmup else f"u{idx:03d}"
        sess = (
            f"[Session | id={tag}:s01]\n"
            f"[User] I live in {city} (user {idx}), follow a {diet} diet, build systems in {lang} "
            f"with {editor}, drink {coffee}, and enjoy {hobby} on weekends.\n"
            f"[Assistant] Noted preferences for user {idx} in {city}."
        )
        emb = compiler.encode_session(sess)
        h_u = writer.update(None, emb)
        h_packed = pack_state(h_u.detach().cpu().float(), 22).contiguous()

        h_unp = unpack_state(h_packed.to(device), 36)
        l_priv = compiler.head(h_unp.to(device=param.device, dtype=param.dtype))
        l_comb = combine_lora(l_priv, torch.tensor([1], device=device), lora_bias=lora_bias_gpu)
        A_cpu = l_comb["down_proj"]["A"].to(torch.bfloat16).cpu()
        B_cpu = l_comb["down_proj"]["B"].to(torch.bfloat16).cpu()

        state_path = nvme_dir / f"state_{tag}.bin"
        state_len = write_page_aligned(state_path, h_packed.numpy().tobytes())
        mat18m_path = nvme_dir / f"mat18m_{tag}.bin"
        mat18m_len = write_page_aligned(mat18m_path, pack_mat18m_flat(A_cpu, B_cpu))
        peft_dir = nvme_dir / f"peft_{tag}"
        export_peft_dir(peft_dir, A_cpu, B_cpu, str(base_dir))

        all_entries.append({
            "idx": idx, "tag": tag, "is_warmup": is_warmup,
            "state_path": str(state_path), "state_len": state_len,
            "mat18m_path": str(mat18m_path), "mat18m_len": mat18m_len,
            "peft_dir": str(peft_dir),
        })

    del compiler, writer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "prompts": prompts,
        "tenants": all_entries[:n_tenants],
        "warmup_tenants": all_entries[n_tenants:],
        "compiler_sha256": compiler_sha,
        "writer_sha256": writer_sha,
        "state_bytes": all_entries[0]["state_len"],
        "mat18m_bytes": all_entries[0]["mat18m_len"],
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
        trace.append({
            "req_idx": idx,
            "arrival_sec": round(t_arr, 5),
            "uid": lo,
            "prompt_idx": rng.randrange(n_prompts),
        })
    return trace


def extract_step_top2(step_lp_dict) -> Tuple[List[int], float]:
    """Return (top5_token_ids, top2_margin_lp0_minus_lp1) from a vLLM step logprobs dict."""
    if not step_lp_dict:
        return ([], 0.0)
    items = sorted(step_lp_dict.items(), key=lambda kv: kv[1].logprob, reverse=True)
    top5_ids = [int(k) for k, _ in items[:5]]
    margin = float(items[0][1].logprob - items[1][1].logprob) if len(items) >= 2 else 0.0
    return (top5_ids, round(margin, 6))


def analyze_pair_forensics(
    recs_a: Dict[Tuple[int, int], Dict[str, Any]],
    recs_b: Dict[Tuple[int, int], Dict[str, Any]],
    label: str,
) -> Dict[str, Any]:
    keys = sorted(recs_a.keys())
    n_total = len(keys)
    first1_match = 0
    full32_match = 0
    div_steps: List[int] = []
    div_margins_a: List[float] = []
    div_margins_b: List[float] = []
    div_margins_min: List[float] = []
    match_margins_sample: List[float] = []
    b_in_a_top2 = 0
    a_in_b_top2 = 0
    either_top2_swap = 0
    b_in_a_top5 = 0
    per_seed = {}
    div_cases = []

    for key in keys:
        seed, ridx = key
        ra, rb = recs_a[key], recs_b[key]
        ta, tb = ra["token_ids"], rb["token_ids"]
        ma, mb = ra["top2_margins"], rb["top2_margins"]
        t5a, t5b = ra["top5_ids"], rb["top5_ids"]

        if seed not in per_seed:
            per_seed[seed] = {"n": 0, "first1": 0, "full32": 0}
        per_seed[seed]["n"] += 1

        f1 = (ta[0] == tb[0])
        f32 = (ta == tb)
        first1_match += int(f1)
        full32_match += int(f32)
        per_seed[seed]["first1"] += int(f1)
        per_seed[seed]["full32"] += int(f32)

        if f32:
            if ma:
                match_margins_sample.append(ma[0])
        else:
            t_div = next(i for i in range(len(ta)) if ta[i] != tb[i])
            div_steps.append(t_div)
            m_a = ma[t_div] if t_div < len(ma) else 0.0
            m_b = mb[t_div] if t_div < len(mb) else 0.0
            div_margins_a.append(m_a)
            div_margins_b.append(m_b)
            div_margins_min.append(min(m_a, m_b))

            in_a2 = (t_div < len(t5a) and len(t5a[t_div]) >= 2 and tb[t_div] == t5a[t_div][1])
            in_b2 = (t_div < len(t5b) and len(t5b[t_div]) >= 2 and ta[t_div] == t5b[t_div][1])
            in_a5 = (t_div < len(t5a) and tb[t_div] in t5a[t_div])
            b_in_a_top2 += int(in_a2)
            a_in_b_top2 += int(in_b2)
            either_top2_swap += int(in_a2 or in_b2)
            b_in_a_top5 += int(in_a5)

            div_cases.append({
                "seed": seed, "req_idx": ridx, "uid": ra["uid"], "prompt_idx": ra["prompt_idx"],
                "t_div": t_div, "tok_a": ta[t_div], "tok_b": tb[t_div],
                "margin_a": m_a, "margin_b": m_b,
                "b_is_a_rank2": in_a2, "a_is_b_rank2": in_b2, "b_in_a_top5": in_a5,
                "inflight_a": ra["in_flight_at_submit"], "inflight_b": rb["in_flight_at_submit"],
                "shared_prefix": ta[:t_div],
            })

    n_div = len(div_steps)
    step_hist = {str(k): int(v) for k, v in sorted(Counter(div_steps).items())}
    div_cases_sorted = sorted(div_cases, key=lambda x: max(x["margin_a"], x["margin_b"]), reverse=True)

    return {
        "pair_label": label,
        "n_pairs": n_total,
        "first1_match": first1_match,
        "first1_rate_pct": round(100.0 * first1_match / max(1, n_total), 2),
        "full32_match": full32_match,
        "full32_rate_pct": round(100.0 * full32_match / max(1, n_total), 2),
        "n_divergent": n_div,
        "first_div_step_dist": summarize_dist([float(x) for x in div_steps]) if n_div else {"n": 0},
        "first_div_step_histogram": step_hist,
        "margin_at_div_lhs": summarize_dist(div_margins_a) if n_div else {"n": 0},
        "margin_at_div_rhs": summarize_dist(div_margins_b) if n_div else {"n": 0},
        "margin_at_div_min": summarize_dist(div_margins_min) if n_div else {"n": 0},
        "matched_step0_margin_ref": summarize_dist(match_margins_sample),
        "runner_up_swap_rate": {
            "b_is_a_rank2": b_in_a_top2,
            "a_is_b_rank2": a_in_b_top2,
            "either_rank2_swap": either_top2_swap,
            "either_rank2_swap_pct": round(100.0 * either_top2_swap / max(1, n_div), 2) if n_div else 100.0,
            "b_in_a_top5": b_in_a_top5,
            "b_in_a_top5_pct": round(100.0 * b_in_a_top5 / max(1, n_div), 2) if n_div else 100.0,
        },
        "per_seed": {str(k): v for k, v in sorted(per_seed.items())},
        "top_10_largest_margin_divergences": [
            {k: v for k, v in c.items() if k != "shared_prefix"} for c in div_cases_sorted[:10]
        ],
        "_all_div_cases_internal": div_cases_sorted,
    }


async def run_async_experiments(staged: Dict[str, Any], stage_dir: Path, out_dir: Path) -> Dict[str, Any]:
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    tel_file = out_dir / "worker_loader_telemetry.jsonl"
    audit64_file = out_dir / "worker_all64_tensor_audit.jsonl"
    batch_file = out_dir / "worker_batch_schedule.jsonl"
    for fp in (tel_file, audit64_file, batch_file):
        if fp.exists():
            fp.unlink()

    def read_jsonl(fp: Path) -> List[Dict[str, Any]]:
        if not fp.exists():
            return []
        return [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]

    base_dir = str(stage_dir / "assets" / "qwen3-8b")
    print(f"[AsyncEngine] Initializing vLLM {vllm.__version__} AsyncLLMEngine (max_loras=16, max_cpu_loras=16)...", flush=True)
    engine_args = AsyncEngineArgs(
        model=base_dir, dtype="bfloat16", enable_lora=True,
        max_loras=16, max_cpu_loras=16, max_lora_rank=16,
        max_model_len=2048, gpu_memory_utilization=0.68,
        enable_prefix_caching=False, enforce_eager=False,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    sp_32_lp = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True, logprobs=5)
    sp_1_lp = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, logprobs=5)

    async def stream_one(req_id: str, prompt_ids: List[int], sp, lora_req) -> Dict[str, Any]:
        t_submit = time.perf_counter()
        first_tok_t: Optional[float] = None
        last_tok_t: Optional[float] = None
        final_tokens: List[int] = []
        final_logprobs = None
        async for out in engine.generate(
            TokensPrompt(prompt_token_ids=prompt_ids), sp,
            request_id=req_id, lora_request=lora_req,
        ):
            now = time.perf_counter()
            if out.outputs and len(out.outputs[0].token_ids) > 0:
                if first_tok_t is None:
                    first_tok_t = now
                last_tok_t = now
                final_tokens = list(out.outputs[0].token_ids)
                final_logprobs = out.outputs[0].logprobs
        t_end = last_tok_t or time.perf_counter()
        ft = first_tok_t or t_end
        n_tok = len(final_tokens)
        top5_ids_all: List[List[int]] = []
        margins_all: List[float] = []
        if final_logprobs:
            for step_lp in final_logprobs:
                t5, mg = extract_step_top2(step_lp)
                top5_ids_all.append(t5)
                margins_all.append(mg)
        return {
            "req_id": req_id,
            "ttft_ms": round((ft - t_submit) * 1000.0, 4),
            "tpot_ms": round(((t_end - ft) * 1000.0 / max(1, n_tok - 1)) if n_tok > 1 else 0.0, 4),
            "e2e_ms": round((t_end - t_submit) * 1000.0, 4),
            "n_tokens": n_tok,
            "token_ids": final_tokens,
            "top2_margins": margins_all,
            "top5_ids": top5_ids_all,
            "wall_utc_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

    # =========================================================================
    # PART 1: Full 64/64 Adapter x 36-Layer Loaded-Tensor Audit inside Worker
    # =========================================================================
    print("[Part 1] Auditing ALL 64/64 adapters x 36 layers inside EngineCore_DP0...", flush=True)
    lid_cursor = 100
    for uid in range(64):
        tinfo = staged["tenants"][uid]
        for lname, path in (
            (f"audit64_peft_u{uid}", tinfo["peft_dir"]),
            (f"audit64_mat18m_u{uid}", "deltadb-mat18m://" + tinfo["mat18m_path"]),
            (f"audit64_native_u{uid}", "deltadb-state://" + tinfo["state_path"]),
        ):
            lid_cursor += 1
            await stream_one(f"req_{lname}", staged["prompts"][0]["token_ids"], sp_1_lp, LoRARequest(lname, lid_cursor, path))
    audit64_rows = read_jsonl(audit64_file)
    nat_rows = [r for r in audit64_rows if r["loader"] == "deltadb_native_gpu_state"]
    mat_rows = [r for r in audit64_rows if r["loader"] == "vllm_mem_mat18m_nvme"]
    part1_summary = {
        "n_adapters_audited": len(nat_rows),
        "total_layer_pairs_per_loader": sum(r["n_layers"] for r in nat_rows),
        "native_vs_peft": {
            "n_adapters": len(nat_rows),
            "max_abs_diff_A_across_all64": max(r["max_abs_diff_A"] for r in nat_rows),
            "max_abs_diff_B_eff_across_all64": max(r["max_abs_diff_B_effective"] for r in nat_rows),
            "adapters_with_36_of_36_zero_diff": sum(1 for r in nat_rows if r["zero_diff_eff_layers"] == 36),
        },
        "mat18m_vs_peft": {
            "n_adapters": len(mat_rows),
            "max_abs_diff_A_across_all64": max(r["max_abs_diff_A"] for r in mat_rows),
            "max_abs_diff_B_eff_across_all64": max(r["max_abs_diff_B_effective"] for r in mat_rows),
            "adapters_with_36_of_36_zero_diff": sum(1 for r in mat_rows if r["zero_diff_eff_layers"] == 36),
        },
    }
    print(f"[Part 1] ALL-64 TENSOR AUDIT: {part1_summary}", flush=True)

    # =========================================================================
    # PART 2: Separate Controlled Fixed-Batch Diagnostic (B=8, B=16 simultaneous)
    # =========================================================================
    print("[Part 2] Running separate controlled fixed-batch diagnostic (B=8, B=16; NOT unconstrained async)...", flush=True)
    fixed_batch_results = {}
    fb_lid = 20000
    for B in (8, 16):
        fb_out = {}
        for cond in ("peft_A", "peft_B", "mat18m", "native"):
            fb_lid += 100
            coros = []
            for i in range(B):
                tinfo = staged["tenants"][i]
                pr = staged["prompts"][i % len(staged["prompts"])]
                lid = fb_lid + i
                if cond.startswith("peft"):
                    lr = LoRARequest(f"fb_B{B}_{cond}_{i}", lid, tinfo["peft_dir"])
                elif cond == "mat18m":
                    lr = LoRARequest(f"fb_B{B}_{cond}_{i}", lid, "deltadb-mat18m://" + tinfo["mat18m_path"])
                else:
                    lr = LoRARequest(f"fb_B{B}_{cond}_{i}", lid, "deltadb-state://" + tinfo["state_path"])
                coros.append(stream_one(f"fb_B{B}_{cond}_{i}", pr["token_ids"], sp_32_lp, lr))
            fb_out[cond] = await asyncio.gather(*coros)

        def _fb_cmp(c1, c2):
            f1 = sum(1 for a, b in zip(fb_out[c1], fb_out[c2]) if a["token_ids"][0] == b["token_ids"][0])
            f32 = sum(1 for a, b in zip(fb_out[c1], fb_out[c2]) if a["token_ids"] == b["token_ids"])
            return {"first1": f1, "full32": f32, "total": B}

        fixed_batch_results[f"B={B}"] = {
            "peftB_vs_peftA": _fb_cmp("peft_B", "peft_A"),
            "native_vs_peftA": _fb_cmp("native", "peft_A"),
            "mat18m_vs_peftA": _fb_cmp("mat18m", "peft_A"),
            "native_vs_mat18m": _fb_cmp("native", "mat18m"),
        }
    print(f"[Part 2] FIXED-BATCH DIAGNOSTIC: {fixed_batch_results}", flush=True)

    # =========================================================================
    # PART 3: Comparable Untimed Overlapping Prewarm for All 3 Loaders
    # =========================================================================
    print("[Part 3] Prewarming all 3 loaders with comparable untimed overlapping batches (16 reqs, fresh IDs)...", flush=True)
    wu_trace = make_zipf_trace(n_tenants=16, alpha=1.0, n_reqs=16, rate_rps=20.0, n_prompts=len(staged["prompts"]), seed=999)
    warmup_summary = {}
    wu_lid_base = 50000
    for c_idx, cond in enumerate(("vllm_peft_nvme", "vllm_mem_mat18m_nvme", "deltadb_native_gpu_state")):
        t0 = time.perf_counter()

        async def _wu_one(ev):
            await asyncio.sleep(ev["arrival_sec"])
            w = staged["warmup_tenants"][ev["uid"]]
            lid = wu_lid_base + c_idx * 100 + ev["uid"]
            if cond == "vllm_peft_nvme":
                lr = LoRARequest(f"wu_{cond}_{ev['uid']}", lid, w["peft_dir"])
            elif cond == "vllm_mem_mat18m_nvme":
                lr = LoRARequest(f"wu_{cond}_{ev['uid']}", lid, "deltadb-mat18m://" + w["mat18m_path"])
            else:
                lr = LoRARequest(f"wu_{cond}_{ev['uid']}", lid, "deltadb-state://" + w["state_path"])
            return await stream_one(f"wu_{cond}_{ev['req_idx']}", staged["prompts"][ev["prompt_idx"]]["token_ids"], sp_32_lp, lr)

        wu_res = await asyncio.gather(*[_wu_one(ev) for ev in wu_trace])
        warmup_summary[cond] = {"n_reqs": len(wu_res), "wall_sec": round(time.perf_counter() - t0, 3), "ttft_mean_ms": round(statistics.mean(r["ttft_ms"] for r in wu_res), 2)}
        print(f"  [Warmup] {cond:26s} | ttft={warmup_summary[cond]['ttft_mean_ms']:.2f}ms", flush=True)

    # =========================================================================
    # PART 4: Matched Real Async CB — 6 Seeds x 6 Conditions (PEFT-A/B/C, Native-A/B, Mat18M) x 128 Reqs = 4,608 Reqs
    # =========================================================================
    conds_6 = ("peft_A", "peft_B", "peft_C", "native_A", "native_B", "mat18m")
    seeds = [1001, 1002, 1003, 1004, 1005, 1006]
    # Counterbalanced Latin-square rotation across the 6 seeds so each condition appears once at every position 0..5!
    orders_per_seed = [
        list(conds_6[i:] + conds_6[:i]) for i in range(6)
    ]
    n_reqs_per_trace = 128
    rate_rps = 20.0
    zipf_alpha = 1.0

    print(f"[Part 4] Running 6 seeds x 6 conditions (PEFT-A/B/C, Native-A/B, Mat18M) x {n_reqs_per_trace} reqs = {6*6*n_reqs_per_trace} real async reqs...", flush=True)
    per_trace_metrics: Dict[str, List[Dict[str, Any]]] = {c: [] for c in conds_6}
    recs_by_cond: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {c: {} for c in conds_6}
    all_cb_rows: List[Dict[str, Any]] = []

    for s_idx, (seed, order) in enumerate(zip(seeds, orders_per_seed)):
        trace = make_zipf_trace(n_tenants=64, alpha=zipf_alpha, n_reqs=n_reqs_per_trace, rate_rps=rate_rps, n_prompts=len(staged["prompts"]), seed=seed)

        for pos, cond in enumerate(order):
            c_idx = conds_6.index(cond)
            lid_ns_base = 100000 + s_idx * 10000 + c_idx * 1000
            tel_before = len(read_jsonl(tel_file))
            inflight = {"cur": 0, "max": 0, "samples": []}
            t_start = time.perf_counter()

            async def _disp(ev: Dict[str, Any]) -> Dict[str, Any]:
                sched_abs = t_start + ev["arrival_sec"]
                wait_s = sched_abs - time.perf_counter()
                if wait_s > 0:
                    await asyncio.sleep(wait_s)
                t_sub = time.perf_counter()
                lag_ms = (t_sub - sched_abs) * 1000.0
                inflight["cur"] += 1
                cur_inf = inflight["cur"]
                if cur_inf > inflight["max"]:
                    inflight["max"] = cur_inf
                inflight["samples"].append(cur_inf)

                tinfo = staged["tenants"][ev["uid"]]
                lid = lid_ns_base + ev["uid"]
                if cond.startswith("peft"):
                    lr = LoRARequest(f"cb_s{seed}_{cond}_u{ev['uid']}", lid, tinfo["peft_dir"])
                elif cond == "mat18m":
                    lr = LoRARequest(f"cb_s{seed}_{cond}_u{ev['uid']}", lid, "deltadb-mat18m://" + tinfo["mat18m_path"])
                else:
                    lr = LoRARequest(f"cb_s{seed}_{cond}_u{ev['uid']}", lid, "deltadb-state://" + tinfo["state_path"])

                try:
                    res = await stream_one(
                        f"cb_s{seed}_{cond}_r{ev['req_idx']}",
                        staged["prompts"][ev["prompt_idx"]]["token_ids"],
                        sp_32_lp, lr,
                    )
                finally:
                    inflight["cur"] -= 1

                return {
                    "seed": seed, "s_idx": s_idx, "pos": pos, "condition": cond,
                    "req_idx": ev["req_idx"], "uid": ev["uid"], "lora_int_id": lid,
                    "prompt_idx": ev["prompt_idx"],
                    "scheduled_offset_ms": round(ev["arrival_sec"] * 1000.0, 3),
                    "actual_submit_offset_ms": round((t_sub - t_start) * 1000.0, 3),
                    "submit_lag_ms": round(lag_ms, 4),
                    "in_flight_at_submit": cur_inf,
                    **res,
                }

            outs = await asyncio.gather(*[_disp(ev) for ev in trace])
            wall_s = time.perf_counter() - t_start
            tel_all = read_jsonl(tel_file)
            trace_tel = tel_all[tel_before:]
            cold_loads = len(trace_tel)

            outs.sort(key=lambda x: x["req_idx"])
            for r in outs:
                recs_by_cond[cond][(seed, r["req_idx"])] = r
                all_cb_rows.append(r)

            tm = {
                "seed": seed, "s_idx": s_idx, "pos": pos, "condition": cond,
                "n_requests": len(outs),
                "failures": sum(1 for r in outs if r["n_tokens"] != 32),
                "cold_adapter_loads": cold_loads,
                "cache_hit_rate_pct": round((1.0 - cold_loads / max(1, len(outs))) * 100.0, 2),
                "trace_wall_sec": round(wall_s, 4),
                "throughput_req_per_sec": round(len(outs) / wall_s, 3),
                "max_concurrent_inflight": inflight["max"],
                "mean_concurrent_inflight": round(statistics.mean(inflight["samples"]), 3),
                "submit_lag_ms": summarize_dist([r["submit_lag_ms"] for r in outs]),
                "ttft_ms": summarize_dist([r["ttft_ms"] for r in outs]),
                "tpot_ms": summarize_dist([r["tpot_ms"] for r in outs]),
                "e2e_ms": summarize_dist([r["e2e_ms"] for r in outs]),
                "worker_cuda_allocated_gib_max": max((r["worker_cuda_allocated_gib"] for r in trace_tel), default=None),
                "device_mem_used_gib_max": max((r["device_mem_used_gib"] for r in trace_tel), default=None),
            }
            per_trace_metrics[cond].append(tm)
            print(
                f"  [CB s={seed} pos={pos}] {cond:9s} | TTFT={tm['ttft_ms']['mean']:6.2f}ms (p99={tm['ttft_ms']['p99']:7.2f}) | "
                f"E2E={tm['e2e_ms']['mean']:6.2f}ms | inf={tm['max_concurrent_inflight']:2d} | cold={cold_loads:2d}",
                flush=True,
            )

    # Save full per-request JSONL (4,608 rows, compact top5_ids omitted from per-req JSONL if bulky -> keep full token_ids & top2_margins!)
    per_req_path = out_dir / "r10_async_per_request.jsonl"
    with open(per_req_path, "w", encoding="utf-8") as f:
        for r in all_cb_rows:
            rec_out = {k: v for k, v in r.items() if k != "top5_ids"}
            f.write(json.dumps(rec_out) + "\n")

    # =========================================================================
    # PART 5: Complete Mismatch Forensics + Isolated Identical-Prefix Re-Check
    # =========================================================================
    print("[Part 5] Running complete mismatch forensics (zero mismatches discarded)...", flush=True)
    pair_specs = [
        ("peft_A_vs_peft_B", "peft_A", "peft_B"),
        ("peft_A_vs_peft_C", "peft_A", "peft_C"),
        ("peft_B_vs_peft_C", "peft_B", "peft_C"),
        ("native_A_vs_native_B", "native_A", "native_B"),
        ("native_A_vs_peft_A", "native_A", "peft_A"),
        ("native_B_vs_peft_A", "native_B", "peft_A"),
        ("mat18m_vs_peft_A", "mat18m", "peft_A"),
        ("native_A_vs_mat18m", "native_A", "mat18m"),
    ]
    forensics = {}
    native_peft_div_cases = []
    for label, c1, c2 in pair_specs:
        res_f = analyze_pair_forensics(recs_by_cond[c1], recs_by_cond[c2], label)
        if label == "native_A_vs_peft_A":
            native_peft_div_cases = res_f.pop("_all_div_cases_internal")
        else:
            res_f.pop("_all_div_cases_internal")
        forensics[label] = res_f
        print(
            f"  [Forensics] {label:22s} | first1={res_f['first1_match']:3d}/768 ({res_f['first1_rate_pct']:5.2f}%) | "
            f"full32={res_f['full32_match']:3d}/768 ({res_f['full32_rate_pct']:5.2f}%) | "
            f"div_margin_p50={res_f['margin_at_div_min'].get('p50', 0):.4f} | "
            f"rank2_swap={res_f['runner_up_swap_rate']['either_rank2_swap_pct']:5.1f}%",
            flush=True,
        )

    # Isolated identical-prefix 1-step logprob check on up to 20 largest-margin native_A_vs_peft_A divergences!
    probe_cases = native_peft_div_cases[:20]
    print(f"[Part 5B] Running isolated identical-prefix 1-step logprob check on top {len(probe_cases)} largest-margin native_A_vs_peft_A divergences...", flush=True)
    iso_lid = 900000
    iso_results = []
    iso_exact_top1 = 0
    for idx_c, c in enumerate(probe_cases):
        uid = c["uid"]
        tinfo = staged["tenants"][uid]
        full_prefix = staged["prompts"][c["prompt_idx"]]["token_ids"] + c["shared_prefix"]
        iso_lid += 4
        r_pA = await stream_one(f"iso_pA_{idx_c}", full_prefix, sp_1_lp, LoRARequest(f"iso_pA_{idx_c}", iso_lid, tinfo["peft_dir"]))
        r_pB = await stream_one(f"iso_pB_{idx_c}", full_prefix, sp_1_lp, LoRARequest(f"iso_pB_{idx_c}", iso_lid + 1, tinfo["peft_dir"]))
        r_nat = await stream_one(f"iso_nat_{idx_c}", full_prefix, sp_1_lp, LoRARequest(f"iso_nat_{idx_c}", iso_lid + 2, "deltadb-state://" + tinfo["state_path"]))
        r_mat = await stream_one(f"iso_mat_{idx_c}", full_prefix, sp_1_lp, LoRARequest(f"iso_mat_{idx_c}", iso_lid + 3, "deltadb-mat18m://" + tinfo["mat18m_path"]))
        nat_eq_peft = (r_nat["token_ids"][0] == r_pA["token_ids"][0])
        peft_eq_peft = (r_pB["token_ids"][0] == r_pA["token_ids"][0])
        iso_exact_top1 += int(nat_eq_peft)
        iso_results.append({
            "seed": c["seed"], "req_idx": c["req_idx"], "uid": uid, "t_div": c["t_div"],
            "async_margin_a": c["margin_a"], "async_margin_b": c["margin_b"],
            "iso_peftA_tok": r_pA["token_ids"][0], "iso_peftB_tok": r_pB["token_ids"][0],
            "iso_native_tok": r_nat["token_ids"][0], "iso_mat18m_tok": r_mat["token_ids"][0],
            "iso_peftA_margin": r_pA["top2_margins"][0] if r_pA["top2_margins"] else None,
            "iso_native_margin": r_nat["top2_margins"][0] if r_nat["top2_margins"] else None,
            "iso_native_eq_peftA": nat_eq_peft,
            "iso_peftB_eq_peftA": peft_eq_peft,
        })
    print(f"[Part 5B] ISOLATED IDENTICAL-PREFIX CHECK: {iso_exact_top1}/{len(probe_cases)} native==peftA (peftB==peftA: {sum(r['iso_peftB_eq_peftA'] for r in iso_results)}/{len(probe_cases)})", flush=True)

    # Performance summaries & 6-trace paired CIs (df=5) using mean of PEFT-A/B/C and Native-A/B per seed
    perf_summary = {}
    for c in conds_6:
        rows = per_trace_metrics[c]
        perf_summary[c] = {
            "n_traces": len(rows),
            "ttft_mean_ms": summarize_dist([r["ttft_ms"]["mean"] for r in rows]),
            "ttft_p50_ms": summarize_dist([r["ttft_ms"]["p50"] for r in rows]),
            "ttft_p99_ms": summarize_dist([r["ttft_ms"]["p99"] for r in rows]),
            "tpot_mean_ms": summarize_dist([r["tpot_ms"]["mean"] for r in rows]),
            "e2e_mean_ms": summarize_dist([r["e2e_ms"]["mean"] for r in rows]),
            "throughput_req_per_sec": summarize_dist([r["throughput_req_per_sec"] for r in rows]),
        }

    # Per-seed pooled means (average of 3 PEFT reps vs average of 2 Native reps vs Mat18M) for clean df=5 paired CIs
    paired_df5 = {}
    for metric_name, ext in (
        ("ttft_mean_ms", lambda r: r["ttft_ms"]["mean"]),
        ("ttft_p50_ms", lambda r: r["ttft_ms"]["p50"]),
        ("ttft_p99_ms", lambda r: r["ttft_ms"]["p99"]),
        ("tpot_mean_ms", lambda r: r["tpot_ms"]["mean"]),
        ("e2e_mean_ms", lambda r: r["e2e_ms"]["mean"]),
        ("throughput_req_per_sec", lambda r: r["throughput_req_per_sec"]),
    ):
        nat_seed = [0.5 * (ext(per_trace_metrics["native_A"][i]) + ext(per_trace_metrics["native_B"][i])) for i in range(6)]
        peft_seed = [(ext(per_trace_metrics["peft_A"][i]) + ext(per_trace_metrics["peft_B"][i]) + ext(per_trace_metrics["peft_C"][i])) / 3.0 for i in range(6)]
        mat_seed = [ext(per_trace_metrics["mat18m"][i]) for i in range(6)]
        paired_df5[f"native_minus_peft_{metric_name}"] = paired_ci(nat_seed, peft_seed)
        paired_df5[f"native_minus_mat18m_{metric_name}"] = paired_ci(nat_seed, mat_seed)

    tel_all = read_jsonl(tel_file)
    batch_rows = read_jsonl(batch_file)

    return {
        "part1_all64_loaded_tensor_audit": part1_summary,
        "part2_controlled_fixed_batch_diagnostic": {
            "note": "Separate controlled fixed-batch diagnostic; NOT claimed to represent unconstrained async continuous batching.",
            "results": fixed_batch_results,
        },
        "part3_comparable_prewarm": warmup_summary,
        "part4_async_cb_config": {
            "seeds": seeds,
            "conditions": list(conds_6),
            "orders_per_seed": orders_per_seed,
            "n_reqs_per_trace": n_reqs_per_trace,
            "total_measured_requests": len(all_cb_rows),
            "max_loras": 16,
            "max_cpu_loras": 16,
            "logprobs_k": 5,
            "worker_batch_steps_logged": len(batch_rows),
            "worker_active_loras_per_step": summarize_dist([float(r["n_active"]) for r in batch_rows]) if batch_rows else {"n": 0},
            "worker_cuda_allocated_gib_range": [
                min(r["worker_cuda_allocated_gib"] for r in tel_all),
                max(r["worker_cuda_allocated_gib"] for r in tel_all),
            ],
            "device_mem_used_gib_range": [
                min(r["device_mem_used_gib"] for r in tel_all),
                max(r["device_mem_used_gib"] for r in tel_all),
            ],
        },
        "part4_performance_summary": perf_summary,
        "part4_per_trace_metrics": per_trace_metrics,
        "part4_paired_df5_ci_per_seed_mean": paired_df5,
        "part5_async_mismatch_forensics": forensics,
        "part5b_isolated_identical_prefix_recheck": {
            "n_probed_largest_margin_divergences": len(probe_cases),
            "iso_native_eq_peftA": iso_exact_top1,
            "iso_peftB_eq_peftA": sum(r["iso_peftB_eq_peftA"] for r in iso_results),
            "cases": iso_results,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    stage_dir = Path("/tmp/r5_m12")
    nvme_dir = Path("/tmp/r10_nvme")
    out_dir = Path("/tmp/r10_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    import vllm
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"=== ROUND 10 ASYNC OUTPUT CONSISTENCY & REPEATED-CONTROL RESOLUTION | {gpu_name} ({gpu_mem_gib} GiB) | vLLM {vllm.__version__} ===", flush=True)

    staged = prepare_tenants_and_head(stage_dir, nvme_dir, n_tenants=64, n_warmup=16)
    res = asyncio.run(run_async_experiments(staged, stage_dir, out_dir))

    payload = {
        "experiment": "r10_vllm_async_consistency_resolution",
        "run_utc_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_memory_gib": gpu_mem_gib,
            "torch_version": torch.__version__,
            "vllm_version": vllm.__version__,
        },
        "engine_label": "vLLM 0.12.0 Multi-LoRA AsyncLLMEngine with isolated WorkerLoRAManager overlay (NOT S-LoRA; NOT zero-copy; zero edits to installed venv)",
        "script_sha256": sha256_file(Path(__file__)),
        "compiler_sha256": staged["compiler_sha256"],
        "writer_sha256": staged["writer_sha256"],
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        **res,
    }
    out_json = out_dir / "r10_async_consistency_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== ROUND 10 COMPLETE in {payload['total_wall_sec']:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
