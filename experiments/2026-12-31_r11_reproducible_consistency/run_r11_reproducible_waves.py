#!/usr/bin/env python3
"""Round 11: Reproducible Synchronized-Wave Execution Mode, All-64 Cloned In-Worker Audit, and Same-Load Tradeoff Study.

Having empirically verified that vLLM 0.12.0's built-in VLLM_BATCH_INVARIANT=1 does NOT cover
vllm/lora Punica kernels (B=1 vs B=8: 0/4; B=1 vs B=16: 1/8), Round 11 implements and evaluates
an achievable, explicitly scoped Reproducible Synchronized-Wave Mode:

  Part 1: Exact In-Worker `.clone()` All-64 Adapter x 36-Layer Loaded-Tensor Audit (2,304 layer pairs)
          inside EngineCore_DP0 (fixing R10's uncloned CPU view aliasing).
  Part 2: Controlled Deterministic Synchronized-Wave Reproducibility Suite (explicitly distinguished
          from unconstrained continuous batching; NOT claiming invariance across arbitrary batch shapes):
            - Covers ALL 64 real MemDelta adapters + 8 version-updated (v1 -> v2) adapters + evictions
              (64+8=72 unique adapters >> max_loras=16).
            - Wave sizes B in {1, 4, 8, 16}: 32x1 + 16x4 + 12x8 + 8x16 = 320 matched requests/pass
              (>256 matched pairs per condition).
            - 3 independent repetitions per condition (peft_r0/r1/r2, native_r0/r1/r2, mat18m_r0/r1/r2)
              = 9 passes x 320 = 2,880 requests with fresh unique lora_int_id namespaces and logprobs=5.
            - Records exact wave schedule & membership, strict first-token & full-32 agreement,
              per-token top-2 margins, and v1->v2 version-churn non-staleness.
  Part 3: Same-Offered-Load Tradeoff Study (3 matched seeds [1001, 1002, 1003], 128 Poisson reqs at
          lambda=20 req/s, Zipf alpha=1.0, 64 adapters, max_loras=16):
            - Default Unconstrained Async Continuous Batching vs. Synchronized-Wave Reproducibility Mode
              (fixed B=8 barrier waves accumulating arrivals into deterministic B=8 waves).
            - Compares BOTH output consistency (PEFT-r0 vs PEFT-r1, Native-r0 vs Native-r1, Native vs PEFT)
              AND throughput / TTFT mean / TTFT P99 / E2E cost at the exact same offered load.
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
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_CACHE_ROOT"] = "/tmp/r11_vllm_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/r11_inductor_cache"
os.environ["TRITON_CACHE_DIR"] = "/tmp/r11_triton_cache"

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
        "n": n, "mean": round(mean, 4), "sd_ddof1": round(sd, 4),
        "p50": round(pct(0.50), 4), "p95": round(pct(0.95), 4), "p99": round(pct(0.99), 4),
        "min": round(s[0], 4), "max": round(s[-1], 4),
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
    return (
        A_bf16_cpu[0].contiguous().view(torch.uint8).numpy().tobytes()
        + B_bf16_cpu[0].transpose(1, 2).contiguous().view(torch.uint8).numpy().tobytes()
    )


@torch.no_grad()
def prepare_tenants_v1_v2(stage_dir: Path, nvme_dir: Path) -> Dict[str, Any]:
    """Build 64 real MemDelta v1 tenants + 8 version-updated v2 tenants + 16 warmup tenants."""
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

    print("[Stage] Building 64 v1 + 8 v2 (version churn) + 16 warmup real MemDelta tenants...", flush=True)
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

    nvme_dir.mkdir(parents=True, exist_ok=True)
    head_bundle = {
        "head": compiler.head.cpu().eval(),
        "bias": {m: {k: v.cpu() for k, v in d.items()} for m, d in lora_bias_gpu.items()} if lora_bias_gpu else None,
        "n_layers": 36, "rank": 16, "lora_alpha": 512,
    }
    torch.save(head_bundle, str(nvme_dir / "hyperlora_head_only.pt"))
    compiler.head.to(device).eval()

    def _stage_one(tag: str, h_tensor: torch.Tensor) -> Dict[str, Any]:
        h_packed = pack_state(h_tensor.detach().cpu().float(), 22).contiguous()
        h_unp = unpack_state(h_packed.to(device), 36)
        l_priv = compiler.head(h_unp.to(device=param.device, dtype=param.dtype))
        l_comb = combine_lora(l_priv, torch.tensor([1], device=device), lora_bias=lora_bias_gpu)
        A_cpu = l_comb["down_proj"]["A"].to(torch.bfloat16).cpu()
        B_cpu = l_comb["down_proj"]["B"].to(torch.bfloat16).cpu()
        sp = nvme_dir / f"state_{tag}.bin"
        slen = write_page_aligned(sp, h_packed.numpy().tobytes())
        mp = nvme_dir / f"mat18m_{tag}.bin"
        mlen = write_page_aligned(mp, pack_mat18m_flat(A_cpu, B_cpu))
        pdir = nvme_dir / f"peft_{tag}"
        export_peft_dir(pdir, A_cpu, B_cpu, str(base_dir))
        return {"tag": tag, "state_path": str(sp), "state_len": slen, "mat18m_path": str(mp), "mat18m_len": mlen, "peft_dir": str(pdir)}

    tenants_v1 = []
    tenants_v2: Dict[int, Dict[str, Any]] = {}
    warmup_tenants = []

    for idx in range(80):
        city, diet, lang, editor, coffee, hobby = TENANT_PROFILES[idx % 16]
        is_wu = idx >= 64
        tag = f"wu_{idx - 64:02d}" if is_wu else f"u{idx:03d}_v1"
        sess = (
            f"[Session | id={tag}:s01]\n"
            f"[User] I live in {city} (user {idx}), follow a {diet} diet, build systems in {lang} "
            f"with {editor}, drink {coffee}, and enjoy {hobby} on weekends.\n"
            f"[Assistant] Noted preferences for user {idx} in {city}."
        )
        h_v1 = writer.update(None, compiler.encode_session(sess))
        entry = _stage_one(tag, h_v1)
        entry["uid"] = idx if not is_wu else idx - 64
        entry["version"] = 1
        if is_wu:
            warmup_tenants.append(entry)
        else:
            tenants_v1.append(entry)
            if idx < 8:
                # Version churn v1 -> v2 for first 8 hot tenants
                sess_v2 = (
                    f"[Session | id=u{idx:03d}:s02]\n"
                    f"[User] Update for user {idx}: I relocated to Lisbon, switched to Elixir and Helix, "
                    f"and now prefer espresso with pastel de nata and coastal surfing.\n"
                    f"[Assistant] Updated profile for user {idx} to Lisbon/Elixir/surfing."
                )
                h_v2 = writer.update(h_v1, compiler.encode_session(sess_v2))
                e2 = _stage_one(f"u{idx:03d}_v2", h_v2)
                e2["uid"] = idx
                e2["version"] = 2
                tenants_v2[idx] = e2

    del compiler, writer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "prompts": prompts, "tenants_v1": tenants_v1, "tenants_v2": tenants_v2, "warmup_tenants": warmup_tenants,
        "compiler_sha256": compiler_sha, "writer_sha256": writer_sha,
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


def extract_top2_margin(lp_dict) -> float:
    if not lp_dict:
        return 0.0
    items = sorted(lp_dict.values(), key=lambda x: x.logprob, reverse=True)
    return round(float(items[0].logprob - items[1].logprob), 6) if len(items) >= 2 else 0.0


async def run_r11(staged: Dict[str, Any], stage_dir: Path, out_dir: Path) -> Dict[str, Any]:
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    tel_file = out_dir / "worker_loader_telemetry.jsonl"
    audit64_file = out_dir / "worker_all64_cloned_audit.jsonl"
    for fp in (tel_file, audit64_file):
        if fp.exists():
            fp.unlink()

    def read_jsonl(fp: Path) -> List[Dict[str, Any]]:
        if not fp.exists():
            return []
        return [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]

    base_dir = str(stage_dir / "assets" / "qwen3-8b")
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=base_dir, dtype="bfloat16", enable_lora=True,
        max_loras=16, max_cpu_loras=16, max_lora_rank=16,
        max_model_len=2048, gpu_memory_utilization=0.68,
        enable_prefix_caching=False, enforce_eager=False,
    ))
    sp_32 = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True, logprobs=5)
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
        elif loader == "mat18m":
            return LoRARequest(name, lid, "deltadb-mat18m://" + entry["mat18m_path"])
        return LoRARequest(name, lid, "deltadb-state://" + entry["state_path"])

    # =========================================================================
    # PART 1: Exact In-Worker `.clone()` All-64 Adapter x 36-Layer Audit
    # =========================================================================
    print("[Part 1] Running exact in-worker .clone() all-64 adapter x 36-layer audit...", flush=True)
    lid_c = 100
    for uid in range(64):
        e = staged["tenants_v1"][uid]
        for loader, tag in (("peft", f"audit64_peft_u{uid}"), ("mat18m", f"audit64_mat18m_u{uid}"), ("native", f"audit64_native_u{uid}")):
            lid_c += 1
            await stream_one(f"a64_{tag}", staged["prompts"][0]["token_ids"], sp_1, make_lr(loader, tag, lid_c, e))
    a64_rows = read_jsonl(audit64_file)
    nat_a = [r for r in a64_rows if r["loader"] == "deltadb_native_gpu_state"]
    mat_a = [r for r in a64_rows if r["loader"] == "vllm_mem_mat18m_nvme"]
    part1_audit = {
        "n_adapters_audited": len(nat_a),
        "total_layer_pairs_per_loader": sum(r["n_layers"] for r in nat_a),
        "cloned_before_vllm_optimize": True,
        "native_vs_peft": {
            "max_abs_diff_A": max(r["max_abs_diff_A"] for r in nat_a),
            "max_abs_diff_B_effective": max(r["max_abs_diff_B_effective"] for r in nat_a),
            "adapters_36_of_36_zero_diff": sum(1 for r in nat_a if r["zero_diff_eff_layers"] == 36),
        },
        "mat18m_vs_peft": {
            "max_abs_diff_A": max(r["max_abs_diff_A"] for r in mat_a),
            "max_abs_diff_B_effective": max(r["max_abs_diff_B_effective"] for r in mat_a),
            "adapters_36_of_36_zero_diff": sum(1 for r in mat_a if r["zero_diff_eff_layers"] == 36),
        },
    }
    print(f"[Part 1] IN-WORKER CLONED ALL-64 AUDIT: {part1_audit}", flush=True)

    # =========================================================================
    # PART 2: Synchronized Deterministic-Wave Reproducibility Suite (320 Reqs x 9 Passes = 2,880 Reqs)
    # =========================================================================
    # Build deterministic wave schedule covering ALL 64 v1 adapters + 8 v2 churn adapters across B in {1, 4, 8, 16}
    rng_w = random.Random(20261231)
    waves: List[Dict[str, Any]] = []
    req_cursor = 0
    # 32 waves of B=1 (32 reqs), 16 waves of B=4 (64 reqs), 12 waves of B=8 (96 reqs), 8 waves of B=16 (128 reqs) -> 320 reqs
    wave_plan = [(1, 32), (4, 16), (8, 12), (16, 8)]
    uid_pool = list(range(64)) * 6
    rng_w.shuffle(uid_pool)
    pool_i = 0
    for B, n_w in wave_plan:
        for w_local in range(n_w):
            members = []
            for m_i in range(B):
                uid = uid_pool[pool_i % len(uid_pool)]
                pool_i += 1
                # Inject version churn v1 -> v2 on uid 0..7 in the second half of waves
                ver = 2 if (uid < 8 and req_cursor >= 160) else 1
                p_idx = (req_cursor + m_i) % len(staged["prompts"])
                members.append({"req_idx": req_cursor, "uid": uid, "version": ver, "prompt_idx": p_idx})
                req_cursor += 1
            waves.append({"wave_id": len(waves), "wave_size": B, "members": members})
    # Ensure all 64 adapters appeared
    seen_uids = {m["uid"] for w in waves for m in w["members"]}
    seen_v2 = {m["uid"] for w in waves for m in w["members"] if m["version"] == 2}
    assert len(seen_uids) == 64 and len(seen_v2) == 8, f"Coverage check failed: {len(seen_uids)}, {len(seen_v2)}"

    print(f"[Part 2] Running Synchronized Deterministic-Wave Suite (68 waves, B in {{1,4,8,16}}, 320 reqs/pass x 9 passes = 2,880 reqs; all 64 adapters + 8 v1->v2 churn)...", flush=True)
    passes = [
        ("peft_r0", "peft"), ("native_r0", "native"), ("mat18m_r0", "mat18m"),
        ("native_r1", "native"), ("mat18m_r1", "mat18m"), ("peft_r1", "peft"),
        ("mat18m_r2", "mat18m"), ("peft_r2", "peft"), ("native_r2", "native"),
    ]
    wave_outputs: Dict[str, List[Dict[str, Any]]] = {}
    wave_pass_perf: Dict[str, Dict[str, Any]] = {}

    for p_idx_pass, (pass_name, loader) in enumerate(passes):
        ns_base = 200000 + p_idx_pass * 1000
        tel_before = len(read_jsonl(tel_file))
        t_pass0 = time.perf_counter()
        out_list: List[Dict[str, Any]] = []
        for w in waves:
            coros = []
            for m in w["members"]:
                entry = staged["tenants_v2"][m["uid"]] if m["version"] == 2 else staged["tenants_v1"][m["uid"]]
                lid = ns_base + m["uid"] + (100 if m["version"] == 2 else 0)
                lr = make_lr(loader, f"w_{pass_name}_u{m['uid']}_v{m['version']}", lid, entry)
                coros.append(stream_one(f"w_{pass_name}_r{m['req_idx']}", staged["prompts"][m["prompt_idx"]]["token_ids"], sp_32, lr))
            w_res = await asyncio.gather(*coros)
            for m, r in zip(w["members"], w_res):
                out_list.append({**m, "wave_id": w["wave_id"], "wave_size": w["wave_size"], **r})
        wall_s = time.perf_counter() - t_pass0
        cold_loads = len(read_jsonl(tel_file)) - tel_before
        wave_outputs[pass_name] = out_list
        wave_pass_perf[pass_name] = {
            "loader": loader, "n_reqs": len(out_list), "wall_sec": round(wall_s, 3),
            "cold_loads": cold_loads,
            "ttft_mean_ms": round(statistics.mean(r["ttft_ms"] for r in out_list), 2),
            "e2e_mean_ms": round(statistics.mean(r["e2e_ms"] for r in out_list), 2),
        }
        print(f"  [Wave Pass] {pass_name:10s} | wall={wall_s:5.2f}s | cold={cold_loads:3d} | ttft={wave_pass_perf[pass_name]['ttft_mean_ms']:5.2f}ms", flush=True)

    # Save wave per-request JSONL (2,880 rows)
    wave_jsonl = out_dir / "r11_part2_sync_waves_per_request.jsonl"
    with open(wave_jsonl, "w", encoding="utf-8") as f:
        for pname, rows in wave_outputs.items():
            for r in rows:
                f.write(json.dumps({"pass": pname, **r}) + "\n")

    def _cmp_waves(p1: str, p2: str) -> Dict[str, Any]:
        r1, r2 = wave_outputs[p1], wave_outputs[p2]
        by_B = {}
        for B in (1, 4, 8, 16):
            sub1 = [x for x in r1 if x["wave_size"] == B]
            sub2 = [x for x in r2 if x["wave_size"] == B]
            f1 = sum(1 for a, b in zip(sub1, sub2) if a["token_ids"][0] == b["token_ids"][0])
            f32 = sum(1 for a, b in zip(sub1, sub2) if a["token_ids"] == b["token_ids"])
            by_B[f"B={B}"] = {"first1": f1, "full32": f32, "n": len(sub1)}
        tot_f1 = sum(1 for a, b in zip(r1, r2) if a["token_ids"][0] == b["token_ids"][0])
        tot_f32 = sum(1 for a, b in zip(r1, r2) if a["token_ids"] == b["token_ids"])
        v2_f32 = sum(1 for a, b in zip(r1, r2) if a["version"] == 2 and a["token_ids"] == b["token_ids"])
        v2_n = sum(1 for a in r1 if a["version"] == 2)
        return {"first1": tot_f1, "full32": tot_f32, "total": len(r1), "v2_churn_full32": v2_f32, "v2_churn_total": v2_n, "by_wave_size": by_B}

    wave_consistency = {
        "peft_r0_vs_peft_r1": _cmp_waves("peft_r0", "peft_r1"),
        "peft_r0_vs_peft_r2": _cmp_waves("peft_r0", "peft_r2"),
        "native_r0_vs_native_r1": _cmp_waves("native_r0", "native_r1"),
        "native_r0_vs_native_r2": _cmp_waves("native_r0", "native_r2"),
        "native_r0_vs_peft_r0": _cmp_waves("native_r0", "peft_r0"),
        "native_r1_vs_peft_r1": _cmp_waves("native_r1", "peft_r1"),
        "mat18m_r0_vs_peft_r0": _cmp_waves("mat18m_r0", "peft_r0"),
        "native_r0_vs_mat18m_r0": _cmp_waves("native_r0", "mat18m_r0"),
    }
    print("[Part 2] SYNC-WAVE CONSISTENCY (320 reqs/pass):", flush=True)
    for k, v in wave_consistency.items():
        print(f"  {k:24s}: first1={v['first1']}/320, full32={v['full32']}/320, v2_churn={v['v2_churn_full32']}/{v['v2_churn_total']}", flush=True)

    # =========================================================================
    # PART 3: Same-Offered-Load Tradeoff Study (Default Unconstrained Async vs. Sync-Wave B=8)
    # 3 Matched Seeds [1001, 1002, 1003] x 128 Poisson Reqs (lambda=20 req/s, Zipf alpha=1.0)
    # =========================================================================
    print("[Part 3] Running Same-Offered-Load Tradeoff (Default Async vs. Sync-Wave B=8, 3 seeds x 128 reqs)...", flush=True)
    tradeoff_seeds = [1001, 1002, 1003]
    tradeoff_records: Dict[str, List[Dict[str, Any]]] = {
        "async_peft_r0": [], "async_peft_r1": [], "async_native_r0": [], "async_native_r1": [],
        "wave8_peft_r0": [], "wave8_peft_r1": [], "wave8_native_r0": [], "wave8_native_r1": [],
    }
    tradeoff_tokens: Dict[str, Dict[Tuple[int, int], List[int]]] = {k: {} for k in tradeoff_records}

    for s_idx, seed in enumerate(tradeoff_seeds):
        trace = make_zipf_trace(n_tenants=64, alpha=1.0, n_reqs=128, rate_rps=20.0, n_prompts=len(staged["prompts"]), seed=seed)

        # (A) Default Unconstrained Async Mode
        for c_i, (label, loader) in enumerate((("async_peft_r0", "peft"), ("async_native_r0", "native"), ("async_peft_r1", "peft"), ("async_native_r1", "native"))):
            ns = 500000 + s_idx * 10000 + c_i * 1000
            t0 = time.perf_counter()

            async def _disp_async(ev):
                w_s = (t0 + ev["arrival_sec"]) - time.perf_counter()
                if w_s > 0:
                    await asyncio.sleep(w_s)
                e = staged["tenants_v1"][ev["uid"]]
                lr = make_lr(loader, f"tr_{label}_s{seed}_u{ev['uid']}", ns + ev["uid"], e)
                r = await stream_one(f"tr_{label}_s{seed}_r{ev['req_idx']}", staged["prompts"][ev["prompt_idx"]]["token_ids"], sp_32, lr)
                return {**ev, **r}

            outs = await asyncio.gather(*[_disp_async(ev) for ev in trace])
            wall = time.perf_counter() - t0
            for o in outs:
                tradeoff_tokens[label][(seed, o["req_idx"])] = o["token_ids"]
            tradeoff_records[label].append({
                "seed": seed, "mode": "default_async", "loader": loader,
                "wall_sec": round(wall, 3), "throughput_rps": round(128.0 / wall, 3),
                "ttft": summarize_dist([o["ttft_ms"] for o in outs]),
                "e2e": summarize_dist([o["e2e_ms"] for o in outs]),
            })

        # (B) Synchronized-Wave B=8 Reproducibility Mode at EXACT SAME offered load
        # Each wave of 8 requests waits until all 8 requests in that wave have arrived (plus prior wave barrier),
        # so queueing delay from waiting for wave formation + barrier is HONESTLY included in TTFT and E2E!
        for c_i, (label, loader) in enumerate((("wave8_peft_r0", "peft"), ("wave8_native_r0", "native"), ("wave8_peft_r1", "peft"), ("wave8_native_r1", "native"))):
            ns = 600000 + s_idx * 10000 + c_i * 1000
            t0 = time.perf_counter()
            all_outs = []
            for w_start in range(0, 128, 8):
                chunk = trace[w_start:w_start + 8]
                # Wait until the 8th request in this wave has arrived (offered-load arrival time)
                target_t = t0 + chunk[-1]["arrival_sec"]
                wait_s = target_t - time.perf_counter()
                if wait_s > 0:
                    await asyncio.sleep(wait_s)
                t_wave_submit = time.perf_counter()

                coros = []
                for ev in chunk:
                    e = staged["tenants_v1"][ev["uid"]]
                    lr = make_lr(loader, f"tr_{label}_s{seed}_u{ev['uid']}", ns + ev["uid"], e)
                    coros.append(stream_one(f"tr_{label}_s{seed}_r{ev['req_idx']}", staged["prompts"][ev["prompt_idx"]]["token_ids"], sp_32, lr))
                w_outs = await asyncio.gather(*coros)
                for ev, r in zip(chunk, w_outs):
                    # True user-perceived TTFT/E2E from the request's Poisson arrival time (includes wave-batching wait!)
                    queue_wait_ms = max(0.0, (t_wave_submit - (t0 + ev["arrival_sec"])) * 1000.0)
                    all_outs.append({
                        **ev, **r,
                        "wave_queue_wait_ms": round(queue_wait_ms, 4),
                        "user_ttft_ms": round(queue_wait_ms + r["ttft_ms"], 4),
                        "user_e2e_ms": round(queue_wait_ms + r["e2e_ms"], 4),
                    })
            wall = time.perf_counter() - t0
            for o in all_outs:
                tradeoff_tokens[label][(seed, o["req_idx"])] = o["token_ids"]
            tradeoff_records[label].append({
                "seed": seed, "mode": "sync_wave_B8", "loader": loader,
                "wall_sec": round(wall, 3), "throughput_rps": round(128.0 / wall, 3),
                "ttft": summarize_dist([o["user_ttft_ms"] for o in all_outs]),
                "exec_only_ttft": summarize_dist([o["ttft_ms"] for o in all_outs]),
                "e2e": summarize_dist([o["user_e2e_ms"] for o in all_outs]),
            })

    def _cmp_tr(k1: str, k2: str) -> Dict[str, Any]:
        keys = sorted(tradeoff_tokens[k1].keys())
        f1 = sum(1 for k in keys if tradeoff_tokens[k1][k][0] == tradeoff_tokens[k2][k][0])
        f32 = sum(1 for k in keys if tradeoff_tokens[k1][k] == tradeoff_tokens[k2][k])
        return {"first1": f1, "full32": f32, "total": len(keys), "full32_pct": round(100.0 * f32 / len(keys), 2)}

    tradeoff_consistency = {
        "default_async_peft_r0_vs_r1": _cmp_tr("async_peft_r0", "async_peft_r1"),
        "default_async_native_r0_vs_r1": _cmp_tr("async_native_r0", "async_native_r1"),
        "default_async_native_r0_vs_peft_r0": _cmp_tr("async_native_r0", "async_peft_r0"),
        "sync_wave8_peft_r0_vs_r1": _cmp_tr("wave8_peft_r0", "wave8_peft_r1"),
        "sync_wave8_native_r0_vs_r1": _cmp_tr("wave8_native_r0", "wave8_native_r1"),
        "sync_wave8_native_r0_vs_peft_r0": _cmp_tr("wave8_native_r0", "wave8_peft_r0"),
    }
    print("[Part 3] SAME-LOAD CONSISTENCY (384 paired reqs):", flush=True)
    for k, v in tradeoff_consistency.items():
        print(f"  {k:36s}: first1={v['first1']}/384, full32={v['full32']}/384 ({v['full32_pct']}%)", flush=True)

    return {
        "vllm_batch_invariant_probe_note": "Empirically tested VLLM_BATCH_INVARIANT=1 + VLLM_ATTENTION_BACKEND=FLASH_ATTN with enable_lora=True on vLLM 0.12.0: vllm_is_batch_invariant()=True, but LoRA Punica kernels are not covered (B=1 vs B=8: 0/4; B=1 vs B=16: 1/8).",
        "part1_in_worker_cloned_all64_audit": part1_audit,
        "part2_sync_wave_reproducibility": {
            "scope_caveat": "Synchronized deterministic waves (barrier-synchronized fixed wave membership). Does NOT claim unconstrained continuous-batching equivalence or invariance across arbitrary batch shapes.",
            "n_waves": len(waves),
            "wave_sizes": [1, 4, 8, 16],
            "reqs_per_pass": 320,
            "unique_adapters_covered": 64,
            "v1_to_v2_churn_tenants": 8,
            "passes_perf": wave_pass_perf,
            "consistency_320_matched_pairs": wave_consistency,
        },
        "part3_same_offered_load_tradeoff": {
            "seeds": tradeoff_seeds,
            "offered_load": "128 Poisson reqs/seed at lambda=20 req/s, Zipf alpha=1.0, 64 adapters, max_loras=16",
            "consistency_384_paired_reqs": tradeoff_consistency,
            "per_trace_perf": tradeoff_records,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    stage_dir = Path("/tmp/r5_m12")
    nvme_dir = Path("/tmp/r11_nvme")
    out_dir = Path("/tmp/r11_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    import vllm
    print(f"=== ROUND 11 REPRODUCIBLE SYNC-WAVE MODE & ALL-64 CLONED AUDIT | {torch.cuda.get_device_name(0)} | vLLM {vllm.__version__} ===", flush=True)
    staged = prepare_tenants_v1_v2(stage_dir, nvme_dir)
    res = asyncio.run(run_r11(staged, stage_dir, out_dir))
    payload = {
        "experiment": "r11_reproducible_sync_wave_and_cloned_all64",
        "run_utc_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "engine_label": "vLLM 0.12.0 Multi-LoRA AsyncLLMEngine with isolated WorkerLoRAManager overlay (NOT S-LoRA; NOT zero-copy; zero edits to installed venv)",
        "script_sha256": sha256_file(Path(__file__)),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        **res,
    }
    out_json = out_dir / "r11_reproducible_consistency_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== ROUND 11 COMPLETE in {payload['total_wall_sec']:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
