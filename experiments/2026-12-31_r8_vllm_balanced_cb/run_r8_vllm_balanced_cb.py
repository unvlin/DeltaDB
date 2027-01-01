#!/usr/bin/env python3
"""Round 8: Production-Grade Balanced 6-Permutation Async Continuous Batching & Worker-Memory / Numerical-Control Audit.

Addresses all CODEX2ANT R8 reviewer follow-up items inside the EXACT SAME vLLM 0.12.0 AsyncLLMEngine:
  1. Comparable untimed overlapping warmup (16 async overlapping requests on fresh warmup IDs)
     for EVERY loader (vllm_peft_nvme, vllm_mem_mat18m_nvme, deltadb_native_gpu_state) BEFORE any measured trace.
  2. All 6 order permutations x 6 matched seeds (seeds=[1001..1006]), 128 overlapping Poisson requests/trace
     (lambda=20 req/s, Zipf alpha=1.0, 64 adapters, max_loras=16, max_cpu_loras=16, 32 decode tokens)
     = 2,304 real async requests, with strictly fresh unique lora_int_id namespaces per (trace, condition).
  3. Tracks per-request submit lag (actual_submit - scheduled), live in-flight concurrency
     (in_flight_at_submit, max/mean concurrent in-flight), raw 32-token outputs, and UTC ISO timestamps.
  4. Measures actual worker-side PyTorch allocator (allocated/reserved/max_allocated) AND device-level
     memory (torch.cuda.mem_get_info + nvidia-smi NVML query), plus exact adapter budget (count/bytes),
     explicitly separating worker/device memory from frontend-only memory.
  5. Same-engine PEFT-vs-PEFT repeated 32-token equivalence as numerical control (64 sequences),
     alongside Native vs PEFT and Mat18M vs PEFT, PLUS direct loaded-tensor inspection (bytes, dtypes,
     scaling, device, max_abs_diff of effective A and B*scaling inside the worker).
  6. Per-trace paired 95% t-CIs (df=5, n=6 traces; NO pseudoreplication over requests) and bootstrap CIs.
  7. Isolated PYTHONPATH runtime overlay; zero edits to installed venv; NOT S-LoRA.
"""

from __future__ import annotations

import asyncio
import ctypes
import datetime
import gc
import hashlib
import itertools
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_CACHE_ROOT"] = "/tmp/r8_vllm_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/r8_inductor_cache"
os.environ["TRITON_CACHE_DIR"] = "/tmp/r8_triton_cache"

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


def query_nvml_used_mib() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        return float(out.strip())
    except Exception:
        return None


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
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }


def paired_ci(a: List[float], b: List[float], seed: int = 2026) -> Dict[str, Any]:
    assert len(a) == len(b) and len(a) >= 2
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs)
    se_d = sd_d / math.sqrt(n)
    t_crit_map = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 15: 2.1314, 31: 2.0395}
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
    """Encode 64 real MemDelta tenants + 16 fresh warmup tenants + save standalone HyperLoRA head."""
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

    print(f"[Stage] Loading pretrained Qwen3-8B + ModernBERT + MemDelta to build {n_tenants} + {n_warmup} warmup real tenants...", flush=True)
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
        "n_layers": 36,
        "rank": 16,
        "lora_alpha": 512,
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
            "idx": idx,
            "tag": tag,
            "is_warmup": is_warmup,
            "state_path": str(state_path),
            "state_len": state_len,
            "mat18m_path": str(mat18m_path),
            "mat18m_len": mat18m_len,
            "peft_dir": str(peft_dir),
        })

    del compiler, writer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "prompts": prompts,
        "tenants": all_entries[:n_tenants],
        "warmup_tenants": all_entries[n_tenants:],
        "head_bundle_path": str(head_bundle_path),
        "compiler_sha256": compiler_sha,
        "writer_sha256": writer_sha,
        "n_layers": 36,
        "rank": 16,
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


def compare_audit_tensors(audit_dir: Path, uids: List[int]) -> Dict[str, Any]:
    """Compare actual loaded LoRAModel tensors (A, B, effective B*scaling, dtype, nbytes, device)."""
    report = {}
    for uid in uids:
        d_peft = torch.load(str(audit_dir / f"audit_peft_u{uid}.pt"), map_location="cpu", weights_only=False)
        d_mat = torch.load(str(audit_dir / f"audit_mat18m_u{uid}.pt"), map_location="cpu", weights_only=False)
        d_nat = torch.load(str(audit_dir / f"audit_native_u{uid}.pt"), map_location="cpu", weights_only=False)

        def _cmp(lhs, rhs):
            max_a = 0.0
            max_b_eff = 0.0
            exact_a_layers = 0
            exact_b_eff_layers = 0
            n_layers = len(lhs["layers"])
            for k in sorted(lhs["layers"].keys()):
                la1, lb1, s1 = lhs["layers"][k]["lora_a"], lhs["layers"][k]["lora_b"], lhs["layers"][k]["scaling"]
                la2, lb2, s2 = rhs["layers"][k]["lora_a"], rhs["layers"][k]["lora_b"], rhs["layers"][k]["scaling"]
                # Align shapes (vLLM PEFT may store lora_a as [in, r] or [r, in] depending on version)
                if la1.shape != la2.shape and la1.T.shape == la2.shape:
                    la2 = la2.T
                if lb1.shape != lb2.shape and lb1.T.shape == lb2.shape:
                    lb2 = lb2.T
                da = (la1.float() - la2.float()).abs().max().item()
                db = ((lb1.float() * s1) - (lb2.float() * s2)).abs().max().item()
                max_a = max(max_a, da)
                max_b_eff = max(max_b_eff, db)
                if torch.equal(la1, la2):
                    exact_a_layers += 1
                if da == 0.0 and db == 0.0:
                    exact_b_eff_layers += 1
            return {
                "n_layers": n_layers,
                "max_abs_diff_A": round(max_a, 8),
                "max_abs_diff_B_effective": round(max_b_eff, 8),
                "bit_exact_A_layers": exact_a_layers,
                "zero_diff_eff_layers": exact_b_eff_layers,
            }

        def _meta(d):
            first = next(iter(d["layers"].values()))
            nbytes = sum(
                v["lora_a"].numel() * v["lora_a"].element_size() + v["lora_b"].numel() * v["lora_b"].element_size()
                for v in d["layers"].values()
            )
            return {
                "n_layers": len(d["layers"]),
                "total_nbytes": nbytes,
                "dtype": first["dtype"],
                "device_before_cpu": first["device_before_cpu"],
                "scaling_field": first["scaling"],
                "lora_a_shape": list(first["lora_a"].shape),
                "lora_b_shape": list(first["lora_b"].shape),
            }

        report[f"uid_{uid}"] = {
            "peft_meta": _meta(d_peft),
            "mat18m_meta": _meta(d_mat),
            "native_meta": _meta(d_nat),
            "native_vs_peft": _cmp(d_nat, d_peft),
            "mat18m_vs_peft": _cmp(d_mat, d_peft),
            "native_vs_mat18m": _cmp(d_nat, d_mat),
        }
    return report


async def run_async_experiments(staged: Dict[str, Any], stage_dir: Path, out_dir: Path) -> Dict[str, Any]:
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    tel_file = out_dir / "worker_loader_telemetry.jsonl"
    audit_dir = out_dir / "tensor_audit"
    if tel_file.exists():
        tel_file.unlink()
    if audit_dir.exists():
        shutil.rmtree(audit_dir)

    def read_tel_records() -> List[Dict[str, Any]]:
        if not tel_file.exists():
            return []
        return [json.loads(ln) for ln in tel_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    base_dir = str(stage_dir / "assets" / "qwen3-8b")
    print(f"[AsyncEngine] Initializing vLLM {vllm.__version__} AsyncLLMEngine (max_loras=16, max_cpu_loras=16)...", flush=True)
    engine_args = AsyncEngineArgs(
        model=base_dir,
        dtype="bfloat16",
        enable_lora=True,
        max_loras=16,
        max_cpu_loras=16,
        max_lora_rank=16,
        max_model_len=2048,
        gpu_memory_utilization=0.68,
        enable_prefix_caching=False,
        enforce_eager=False,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    sp_32 = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    async def stream_one(req_id: str, prompt_ids: List[int], sp, lora_req) -> Dict[str, Any]:
        t_submit = time.perf_counter()
        first_tok_t: Optional[float] = None
        last_tok_t: Optional[float] = None
        final_tokens: List[int] = []
        async for out in engine.generate(
            TokensPrompt(prompt_token_ids=prompt_ids),
            sp,
            request_id=req_id,
            lora_request=lora_req,
        ):
            now = time.perf_counter()
            if out.outputs and len(out.outputs[0].token_ids) > 0:
                if first_tok_t is None:
                    first_tok_t = now
                last_tok_t = now
                final_tokens = list(out.outputs[0].token_ids)
        t_end = last_tok_t or time.perf_counter()
        ft = first_tok_t or t_end
        n_tok = len(final_tokens)
        return {
            "req_id": req_id,
            "ttft_ms": round((ft - t_submit) * 1000.0, 4),
            "tpot_ms": round(((t_end - ft) * 1000.0 / max(1, n_tok - 1)) if n_tok > 1 else 0.0, 4),
            "e2e_ms": round((t_end - t_submit) * 1000.0, 4),
            "n_tokens": n_tok,
            "token_ids": final_tokens,
            "wall_utc_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

    # =========================================================================
    # PART 1A: Worker-Side Loaded Tensor Audit (uid=0 and uid=4 across 3 loaders)
    # =========================================================================
    print("[Part 1A] Auditing actual loaded LoRAModel tensors inside GPU worker (uid=0, uid=4)...", flush=True)
    lid_cursor = 10
    for uid in (0, 4):
        tinfo = staged["tenants"][uid]
        for lname, path in (
            (f"audit_peft_u{uid}", tinfo["peft_dir"]),
            (f"audit_mat18m_u{uid}", "deltadb-mat18m://" + tinfo["mat18m_path"]),
            (f"audit_native_u{uid}", "deltadb-state://" + tinfo["state_path"]),
        ):
            lid_cursor += 1
            await stream_one(f"req_{lname}", staged["prompts"][0]["token_ids"], sp_1, LoRARequest(lname, lid_cursor, path))
    tensor_audit = compare_audit_tensors(audit_dir, [0, 4])
    print(f"[Part 1A] Tensor audit uid_0 native_vs_peft: {tensor_audit['uid_0']['native_vs_peft']}", flush=True)

    # =========================================================================
    # PART 1B: Same-Engine Equivalence WITH PEFT-vs-PEFT Numerical Control (64 sequences)
    # =========================================================================
    print("[Part 1B] Running same-engine 32-token equivalence + PEFT-vs-PEFT numerical control (16x4=64)...", flush=True)
    eq_rows = []
    counts = {
        "peftB_vs_peftA_full32": 0, "peftB_vs_peftA_first1": 0,
        "native_vs_peftA_full32": 0, "native_vs_peftA_first1": 0,
        "mat18m_vs_peftA_full32": 0, "mat18m_vs_peftA_first1": 0,
        "native_vs_mat18m_full32": 0, "native_vs_mat18m_first1": 0,
    }
    lid_cursor = 1000
    for uid in range(16):
        tinfo = staged["tenants"][uid]
        lid_pA, lid_pB, lid_m, lid_n = lid_cursor + 1, lid_cursor + 2, lid_cursor + 3, lid_cursor + 4
        lid_cursor += 4
        lr_pA = LoRARequest(f"eq_pA_{uid}", lid_pA, tinfo["peft_dir"])
        lr_pB = LoRARequest(f"eq_pB_{uid}", lid_pB, tinfo["peft_dir"])
        lr_m = LoRARequest(f"eq_m_{uid}", lid_m, "deltadb-mat18m://" + tinfo["mat18m_path"])
        lr_n = LoRARequest(f"eq_n_{uid}", lid_n, "deltadb-state://" + tinfo["state_path"])
        for pi in range(4):
            pr = staged["prompts"][pi]
            r_pA = await stream_one(f"eq_pA_{uid}_{pi}", pr["token_ids"], sp_32, lr_pA)
            r_pB = await stream_one(f"eq_pB_{uid}_{pi}", pr["token_ids"], sp_32, lr_pB)
            r_m = await stream_one(f"eq_m_{uid}_{pi}", pr["token_ids"], sp_32, lr_m)
            r_n = await stream_one(f"eq_n_{uid}_{pi}", pr["token_ids"], sp_32, lr_n)

            pB_ok = (r_pB["token_ids"] == r_pA["token_ids"])
            n_ok = (r_n["token_ids"] == r_pA["token_ids"])
            m_ok = (r_m["token_ids"] == r_pA["token_ids"])
            nm_ok = (r_n["token_ids"] == r_m["token_ids"])

            counts["peftB_vs_peftA_full32"] += int(pB_ok)
            counts["peftB_vs_peftA_first1"] += int(r_pB["token_ids"][0] == r_pA["token_ids"][0])
            counts["native_vs_peftA_full32"] += int(n_ok)
            counts["native_vs_peftA_first1"] += int(r_n["token_ids"][0] == r_pA["token_ids"][0])
            counts["mat18m_vs_peftA_full32"] += int(m_ok)
            counts["mat18m_vs_peftA_first1"] += int(r_m["token_ids"][0] == r_pA["token_ids"][0])
            counts["native_vs_mat18m_full32"] += int(nm_ok)
            counts["native_vs_mat18m_first1"] += int(r_n["token_ids"][0] == r_m["token_ids"][0])

            eq_rows.append({
                "uid": uid, "prompt": pr["name"],
                "peftA_tokens": r_pA["token_ids"],
                "peftB_tokens": r_pB["token_ids"],
                "mat18m_tokens": r_m["token_ids"],
                "native_tokens": r_n["token_ids"],
                "peftB_eq_peftA": pB_ok,
                "native_eq_peftA": n_ok,
                "mat18m_eq_peftA": m_ok,
                "native_eq_mat18m": nm_ok,
            })

    eq_jsonl = out_dir / "r8_part1_equiv_sequences.jsonl"
    with open(eq_jsonl, "w", encoding="utf-8") as f:
        for row in eq_rows:
            f.write(json.dumps(row) + "\n")
    print(f"[Part 1B] EQUIV (64 seqs): {counts}", flush=True)

    # =========================================================================
    # PART 2: Comparable Untimed Overlapping Warmup for ALL 3 Loaders (Fresh IDs)
    # =========================================================================
    print("[Part 2] Warming ALL 3 loaders with comparable untimed overlapping batches (16 reqs each, fresh IDs)...", flush=True)
    wu_trace = make_zipf_trace(n_tenants=16, alpha=1.0, n_reqs=16, rate_rps=20.0, n_prompts=len(staged["prompts"]), seed=999)
    warmup_summary = {}
    wu_lid_base = 50000
    for c_idx, cond in enumerate(("vllm_peft_nvme", "vllm_mem_mat18m_nvme", "deltadb_native_gpu_state")):
        tel_before = len(read_tel_records())
        t0 = time.perf_counter()

        async def _wu_one(ev):
            await asyncio.sleep(ev["arrival_sec"])
            w_info = staged["warmup_tenants"][ev["uid"]]
            lid = wu_lid_base + c_idx * 100 + ev["uid"]
            if cond == "vllm_peft_nvme":
                lr = LoRARequest(f"wu_{cond}_{ev['uid']}", lid, w_info["peft_dir"])
            elif cond == "vllm_mem_mat18m_nvme":
                lr = LoRARequest(f"wu_{cond}_{ev['uid']}", lid, "deltadb-mat18m://" + w_info["mat18m_path"])
            else:
                lr = LoRARequest(f"wu_{cond}_{ev['uid']}", lid, "deltadb-state://" + w_info["state_path"])
            return await stream_one(f"wu_{cond}_{ev['req_idx']}", staged["prompts"][ev["prompt_idx"]]["token_ids"], sp_32, lr)

        wu_res = await asyncio.gather(*[_wu_one(ev) for ev in wu_trace])
        wall_s = time.perf_counter() - t0
        tel_after = len(read_tel_records())
        warmup_summary[cond] = {
            "n_requests": len(wu_res),
            "wall_sec": round(wall_s, 4),
            "cold_loads": tel_after - tel_before,
            "ttft_mean_ms": round(statistics.mean(r["ttft_ms"] for r in wu_res), 4),
        }
        print(f"  [Warmup] {cond:26s} | wall={wall_s:.2f}s | cold_loads={tel_after - tel_before} | ttft_mean={warmup_summary[cond]['ttft_mean_ms']:.2f}ms", flush=True)

    # =========================================================================
    # PART 3: Fully Balanced 6-Permutation x 6-Matched-Seed Async Continuous Batching
    # =========================================================================
    conds = ("vllm_peft_nvme", "vllm_mem_mat18m_nvme", "deltadb_native_gpu_state")
    all_perms = list(itertools.permutations(conds))  # 6 permutations!
    seeds = [1001, 1002, 1003, 1004, 1005, 1006]
    n_reqs_per_trace = 128
    rate_rps = 20.0
    zipf_alpha = 1.0

    print(f"[Part 3] Running 6-permutation x 6-seed balanced Async CB ({len(all_perms)} traces x 3 loaders x {n_reqs_per_trace} reqs = {len(all_perms)*3*n_reqs_per_trace} reqs)...", flush=True)
    per_trace_metrics: Dict[str, List[Dict[str, Any]]] = {c: [] for c in conds}
    cb_records: List[Dict[str, Any]] = []

    for perm_idx, (perm_order, seed) in enumerate(zip(all_perms, seeds)):
        trace = make_zipf_trace(n_tenants=64, alpha=zipf_alpha, n_reqs=n_reqs_per_trace, rate_rps=rate_rps, n_prompts=len(staged["prompts"]), seed=seed)

        for pos_in_perm, cond in enumerate(perm_order):
            cond_idx = conds.index(cond)
            # Strictly fresh unique lora_int_id namespace per (perm_idx, cond)
            lid_ns_base = 100000 + perm_idx * 10000 + cond_idx * 1000
            tel_before_idx = len(read_tel_records())

            # Track live in-flight concurrency & submit lag accurately
            inflight_state = {"cur": 0, "max": 0, "samples": []}
            t_trace_start = time.perf_counter()

            async def _dispatch_one(ev: Dict[str, Any]) -> Dict[str, Any]:
                sched_abs = t_trace_start + ev["arrival_sec"]
                wait_s = sched_abs - time.perf_counter()
                if wait_s > 0:
                    await asyncio.sleep(wait_s)
                t_actual_submit = time.perf_counter()
                submit_lag_ms = (t_actual_submit - sched_abs) * 1000.0

                inflight_state["cur"] += 1
                in_flight_now = inflight_state["cur"]
                if in_flight_now > inflight_state["max"]:
                    inflight_state["max"] = in_flight_now
                inflight_state["samples"].append(in_flight_now)

                tinfo = staged["tenants"][ev["uid"]]
                lid = lid_ns_base + ev["uid"]
                if cond == "vllm_peft_nvme":
                    lr = LoRARequest(f"cb_p{perm_idx}_{cond}_u{ev['uid']}", lid, tinfo["peft_dir"])
                elif cond == "vllm_mem_mat18m_nvme":
                    lr = LoRARequest(f"cb_p{perm_idx}_{cond}_u{ev['uid']}", lid, "deltadb-mat18m://" + tinfo["mat18m_path"])
                else:
                    lr = LoRARequest(f"cb_p{perm_idx}_{cond}_u{ev['uid']}", lid, "deltadb-state://" + tinfo["state_path"])

                try:
                    res = await stream_one(
                        f"cb_p{perm_idx}_c{cond_idx}_r{ev['req_idx']}",
                        staged["prompts"][ev["prompt_idx"]]["token_ids"],
                        sp_32,
                        lr,
                    )
                finally:
                    inflight_state["cur"] -= 1

                return {
                    "perm_idx": perm_idx,
                    "pos_in_perm": pos_in_perm,
                    "perm_order": list(perm_order),
                    "seed": seed,
                    "condition": cond,
                    "req_idx": ev["req_idx"],
                    "uid": ev["uid"],
                    "lora_int_id": lid,
                    "prompt_idx": ev["prompt_idx"],
                    "scheduled_offset_ms": round(ev["arrival_sec"] * 1000.0, 3),
                    "actual_submit_offset_ms": round((t_actual_submit - t_trace_start) * 1000.0, 3),
                    "submit_lag_ms": round(submit_lag_ms, 4),
                    "in_flight_at_submit": in_flight_now,
                    **res,
                }

            reqs_out = await asyncio.gather(*[_dispatch_one(ev) for ev in trace])
            trace_wall_sec = time.perf_counter() - t_trace_start
            all_tel = read_tel_records()
            trace_tel = all_tel[tel_before_idx:]
            cold_loads = len(trace_tel)
            nvml_used_mib = query_nvml_used_mib()
            frontend_alloc_gib = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 4)

            worker_alloc_max = max((r["worker_cuda_allocated_gib"] for r in trace_tel), default=None)
            worker_res_max = max((r["worker_cuda_reserved_gib"] for r in trace_tel), default=None)
            worker_peak_alloc = max((r["worker_cuda_max_allocated_gib"] for r in trace_tel), default=None)
            device_used_max = max((r["device_mem_used_gib"] for r in trace_tel), default=None)
            load_ms_list = [r["total_load_adapter_ms"] for r in trace_tel]

            reqs_out.sort(key=lambda x: x["req_idx"])
            cb_records.extend(reqs_out)

            ttfts = [r["ttft_ms"] for r in reqs_out]
            tpots = [r["tpot_ms"] for r in reqs_out]
            e2es = [r["e2e_ms"] for r in reqs_out]
            lags = [r["submit_lag_ms"] for r in reqs_out]
            tot_toks = sum(r["n_tokens"] for r in reqs_out)

            tm = {
                "perm_idx": perm_idx,
                "pos_in_perm": pos_in_perm,
                "perm_order": list(perm_order),
                "seed": seed,
                "condition": cond,
                "n_requests": len(reqs_out),
                "failures": sum(1 for r in reqs_out if r["n_tokens"] != 32),
                "cold_adapter_loads": cold_loads,
                "cache_hit_rate_pct": round((1.0 - cold_loads / max(1, len(reqs_out))) * 100.0, 2),
                "trace_wall_sec": round(trace_wall_sec, 4),
                "throughput_req_per_sec": round(len(reqs_out) / trace_wall_sec, 3),
                "decode_tok_per_sec": round(tot_toks / trace_wall_sec, 2),
                "max_concurrent_inflight": inflight_state["max"],
                "mean_concurrent_inflight": round(statistics.mean(inflight_state["samples"]), 3),
                "submit_lag_ms": summarize_dist(lags),
                "ttft_ms": summarize_dist(ttfts),
                "tpot_ms": summarize_dist(tpots),
                "e2e_ms": summarize_dist(e2es),
                "worker_load_adapter_ms": summarize_dist(load_ms_list),
                "memory_semantics": {
                    "worker_cuda_allocated_gib_max": worker_alloc_max,
                    "worker_cuda_reserved_gib_max": worker_res_max,
                    "worker_cuda_max_allocated_gib": worker_peak_alloc,
                    "device_mem_used_gib_max": device_used_max,
                    "nvml_device_used_mib_post_trace": nvml_used_mib,
                    "frontend_process_max_alloc_gib_NOT_worker": frontend_alloc_gib,
                },
            }
            per_trace_metrics[cond].append(tm)
            print(
                f"  [CB perm={perm_idx} pos={pos_in_perm} seed={seed}] {cond:24s} | "
                f"TTFT={tm['ttft_ms']['mean']:6.2f}ms (p99={tm['ttft_ms']['p99']:6.2f}) | "
                f"E2E={tm['e2e_ms']['mean']:6.2f}ms | inflight_max={tm['max_concurrent_inflight']:2d} | "
                f"lag_p99={tm['submit_lag_ms']['p99']:5.2f}ms | cold={cold_loads:2d} | "
                f"worker_alloc={worker_alloc_max}GiB dev={device_used_max}GiB",
                flush=True,
            )

    cb_jsonl = out_dir / "r8_part3_balanced_cb_per_request.jsonl"
    with open(cb_jsonl, "w", encoding="utf-8") as f:
        for rec in cb_records:
            f.write(json.dumps(rec) + "\n")

    # 6-trace paired CIs (df=5, strictly per-trace aggregates — NO pseudoreplication!)
    paired_6trace = {}
    for metric_name, extractor in (
        ("ttft_mean_ms", lambda x: x["ttft_ms"]["mean"]),
        ("ttft_p50_ms", lambda x: x["ttft_ms"]["p50"]),
        ("ttft_p95_ms", lambda x: x["ttft_ms"]["p95"]),
        ("ttft_p99_ms", lambda x: x["ttft_ms"]["p99"]),
        ("tpot_mean_ms", lambda x: x["tpot_ms"]["mean"]),
        ("e2e_mean_ms", lambda x: x["e2e_ms"]["mean"]),
        ("throughput_req_per_sec", lambda x: x["throughput_req_per_sec"]),
    ):
        nat_v = [extractor(x) for x in per_trace_metrics["deltadb_native_gpu_state"]]
        peft_v = [extractor(x) for x in per_trace_metrics["vllm_peft_nvme"]]
        mat_v = [extractor(x) for x in per_trace_metrics["vllm_mem_mat18m_nvme"]]
        paired_6trace[f"native_minus_peft_{metric_name}"] = paired_ci(nat_v, peft_v)
        paired_6trace[f"native_minus_mat18m_{metric_name}"] = paired_ci(nat_v, mat_v)
        paired_6trace[f"peft_minus_mat18m_{metric_name}"] = paired_ci(peft_v, mat_v)

    # Aggregate 6-trace summary per condition
    cond_6trace_summary = {}
    for cond in conds:
        rows = per_trace_metrics[cond]
        cond_6trace_summary[cond] = {
            "n_traces": len(rows),
            "ttft_mean_of_means_ms": summarize_dist([r["ttft_ms"]["mean"] for r in rows]),
            "ttft_mean_of_p99s_ms": summarize_dist([r["ttft_ms"]["p99"] for r in rows]),
            "tpot_mean_of_means_ms": summarize_dist([r["tpot_ms"]["mean"] for r in rows]),
            "e2e_mean_of_means_ms": summarize_dist([r["e2e_ms"]["mean"] for r in rows]),
            "throughput_req_per_sec": summarize_dist([r["throughput_req_per_sec"] for r in rows]),
            "cold_loads": summarize_dist([float(r["cold_adapter_loads"]) for r in rows]),
            "max_concurrent_inflight": summarize_dist([float(r["max_concurrent_inflight"]) for r in rows]),
            "submit_lag_p99_ms": summarize_dist([r["submit_lag_ms"]["p99"] for r in rows]),
        }

    # Exact adapter budget & worker memory summary
    all_tel = read_tel_records()
    worker_pids = sorted({r["worker_pid"] for r in all_tel})
    loader_devices = {c: sorted({r["tensor_device"] for r in all_tel if r["loader"] == c}) for c in conds}
    loader_zero_d2h = {c: sorted({r["zero_d2h_adapter_export"] for r in all_tel if r["loader"] == c}) for c in conds}
    loader_slot_copy = {c: sorted({r["gpu_slot_copy_into_vllm"] for r in all_tel if r["loader"] == c}) for c in conds}

    return {
        "adapter_budget_and_memory_audit": {
            "max_loras_gpu_slots": 16,
            "max_cpu_loras_pool": 16,
            "per_adapter_bf16_bytes": staged["mat18m_bytes"],
            "per_adapter_bf16_mib": round(staged["mat18m_bytes"] / (1024 ** 2), 4),
            "resident_gpu_adapter_slots_mib": round(16 * staged["mat18m_bytes"] / (1024 ** 2), 4),
            "resident_cpu_adapter_pool_mib": round(16 * staged["mat18m_bytes"] / (1024 ** 2), 4),
            "per_tenant_state_bytes": staged["state_bytes"],
            "per_tenant_state_kib": round(staged["state_bytes"] / 1024.0, 2),
            "all_64_tenants_state_mib": round(64 * staged["state_bytes"] / (1024 ** 2), 4),
            "all_64_tenants_mat18m_mib": round(64 * staged["mat18m_bytes"] / (1024 ** 2), 4),
            "worker_pids_observed": worker_pids,
            "loader_tensor_devices": loader_devices,
            "loader_zero_d2h_adapter_export": loader_zero_d2h,
            "loader_gpu_slot_copy_into_vllm": loader_slot_copy,
            "zero_copy_claim": False,
            "handoff_semantics": "GPU-to-GPU copy via RowParallelLinearWithLoRA.set_lora (zero files, zero D2H adapter export, NOT zero-copy).",
            "worker_cuda_allocated_gib_range": [
                min(r["worker_cuda_allocated_gib"] for r in all_tel),
                max(r["worker_cuda_allocated_gib"] for r in all_tel),
            ],
            "worker_cuda_reserved_gib_range": [
                min(r["worker_cuda_reserved_gib"] for r in all_tel),
                max(r["worker_cuda_reserved_gib"] for r in all_tel),
            ],
            "worker_cuda_max_allocated_gib": max(r["worker_cuda_max_allocated_gib"] for r in all_tel),
            "device_mem_used_gib_range": [
                min(r["device_mem_used_gib"] for r in all_tel),
                max(r["device_mem_used_gib"] for r in all_tel),
            ],
            "r7_frontend_memory_correction_note": "R7 JSON peak_hbm_gib=0.032 GiB measured only the frontend parent process; actual GPU memory resides in the spawned EngineCore_DP0 worker process reported above.",
        },
        "part1_tensor_audit": tensor_audit,
        "part1_same_engine_equivalence_with_peft_control": {
            "total_sequences": 64,
            "counts": counts,
            "mismatches_native_vs_peftA": [
                {"uid": r["uid"], "prompt": r["prompt"], "peftB_eq_peftA": r["peftB_eq_peftA"], "mat18m_eq_peftA": r["mat18m_eq_peftA"]}
                for r in eq_rows if not r["native_eq_peftA"]
            ],
            "mismatches_peftB_vs_peftA": [
                {"uid": r["uid"], "prompt": r["prompt"]}
                for r in eq_rows if not r["peftB_eq_peftA"]
            ],
        },
        "part2_comparable_overlapping_warmup": warmup_summary,
        "part3_balanced_6perm_async_cb": {
            "config": {
                "n_adapters": 64,
                "n_requests_per_trace": n_reqs_per_trace,
                "n_permutations": len(all_perms),
                "total_measured_requests": len(cb_records),
                "seeds": seeds,
                "permutations": [list(p) for p in all_perms],
                "zipf_alpha": zipf_alpha,
                "poisson_arrival_rps": rate_rps,
                "max_loras": 16,
                "max_cpu_loras": 16,
                "decode_tokens": 32,
                "fresh_ids_per_condition_and_trace": True,
            },
            "condition_6trace_summary": cond_6trace_summary,
            "per_trace_metrics": per_trace_metrics,
            "paired_ci_across_6_matched_traces_df5": paired_6trace,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    stage_dir = Path("/tmp/r5_m12")
    nvme_dir = Path("/tmp/r8_nvme")
    out_dir = Path("/tmp/r8_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    import vllm
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"=== ROUND 8 BALANCED 6-PERM vLLM CB + WORKER MEMORY & NUMERICAL CONTROL | {gpu_name} ({gpu_mem_gib} GiB) | vLLM {vllm.__version__} ===", flush=True)

    staged = prepare_tenants_and_head(stage_dir, nvme_dir, n_tenants=64, n_warmup=16)
    res = asyncio.run(run_async_experiments(staged, stage_dir, out_dir))

    # Remove bulky raw tensor dumps after audit comparison is complete
    audit_dir = out_dir / "tensor_audit"
    if audit_dir.exists():
        shutil.rmtree(audit_dir)

    out_payload = {
        "experiment": "r8_vllm_balanced_6perm_cb_and_worker_audit",
        "run_utc_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_memory_gib": gpu_mem_gib,
            "torch_version": torch.__version__,
            "vllm_version": vllm.__version__,
        },
        "engine_label": "vLLM 0.12.0 Multi-LoRA AsyncLLMEngine with isolated WorkerLoRAManager overlay (NOT S-LoRA; zero edits to installed venv)",
        "script_sha256": sha256_file(Path(__file__)),
        "compiler_sha256": staged["compiler_sha256"],
        "writer_sha256": staged["writer_sha256"],
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        **res,
    }
    out_json = out_dir / "r8_vllm_balanced_cb_results.json"
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n=== ROUND 8 COMPLETE in {out_payload['total_wall_sec']:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
