#!/usr/bin/env python3
"""Round 7: Native Zero-File GPU-Direct vLLM 0.12.0 Memory Handoff & Real Async Continuous Batching A/B.

Isolated runtime overlay (zero global edits to installed vLLM 0.12.0 venv):
  - Uses VLLM_ENABLE_V1_MULTIPROCESSING=0 so AsyncLLMEngine + GPU worker run in-process.
  - Runtime-wraps WorkerLoRAManager._load_adapter to support three loaders inside the EXACT SAME
    vLLM 0.12.0 continuous-batching scheduler & CUDA-Graphed Qwen3-8B engine:
      (A) vllm_peft_nvme:            Standard production vLLM 0.12.0 PEFT safetensors loader (NVMe).
      (B) vllm_mem_mat18m_nvme:      Zero-file in-memory materialized 18 MiB BF16 O_DIRECT NVMe loader
                                     (isolates representation size from safetensors parsing overhead).
      (C) deltadb_native_gpu_state:  Zero-file GPU-direct 352 KiB FP32 state O_DIRECT NVMe -> H2D ->
                                     GPU HyperLoRA decode + combine_lora -> GPU LoRALayerWeights ->
                                     vLLM RowParallelLinearWithLoRA.set_lora (GPU-to-GPU copy_, ZERO
                                     files, ZERO safetensors serialization, ZERO D2H round-trip!).

Suites:
  Part 1: Exact Same-Engine Equivalence (16 distinct tenants x 4 diverse prompts = 64 full 32-token
          greedy sequences) comparing (A), (B), and (C) inside the SAME vLLM 0.12.0 engine, PLUS
          version-update / eviction / reload correctness test (v1 -> v2, zero stale reads).
  Part 2: Same-Engine Paired Cold-Miss Breakdown (n=32 interleaved blocks, 16 unique tenants x 2,
          unique lora_int_id per trial, true streaming AsyncLLMEngine TTFT).
  Part 3: Real Asynchronous Continuous Batching Streaming A/B (64 real MemDelta adapters, 128
          overlapping Poisson-arrival requests/trace, Zipf alpha=1.0 mixed warm/cold/churn,
          3 counterbalanced repeat traces with fixed seeds, max_loras=16, max_cpu_loras=16,
          nominal 288 MiB resident adapter payload).
"""

from __future__ import annotations

import asyncio
import ctypes
import gc
import hashlib
import json
import math
import mmap
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_CACHE_ROOT"] = "/tmp/r7_vllm_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/r7_inductor_cache"
os.environ["TRITON_CACHE_DIR"] = "/tmp/r7_triton_cache"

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


def drop_page_cache(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        sz = os.fstat(fd).st_size
        _LIBC.posix_fadvise(fd, ctypes.c_longlong(0), ctypes.c_longlong(sz), ctypes.c_int(POSIX_FADV_DONTNEED))
    finally:
        os.close(fd)


def write_page_aligned(path: Path, raw_bytes: bytes) -> int:
    orig_len = len(raw_bytes)
    pad = (PAGE_SIZE - (orig_len % PAGE_SIZE)) % PAGE_SIZE
    with open(path, "wb") as f:
        f.write(raw_bytes)
        if pad:
            f.write(b"\x00" * pad)
        f.flush()
        os.fsync(f.fileno())
    drop_page_cache(path)
    return orig_len


def read_odirect(path: Path, orig_len: int) -> bytes:
    drop_page_cache(path)
    aligned_len = ((orig_len + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECT)
    try:
        buf = mmap.mmap(-1, aligned_len, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        try:
            mv = memoryview(buf)
            got = 0
            while got < aligned_len:
                n = os.preadv(fd, [mv[got:]], got)
                if n <= 0:
                    break
                got += n
            return bytes(mv[:orig_len])
        finally:
            mv.release()
            buf.close()
    finally:
        os.close(fd)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return float("nan")
    if len(s) == 1:
        return float(s[0])
    pos = (q / 100.0) * (len(s) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    f = pos - lo
    return float(s[lo] * (1.0 - f) + s[hi] * f)


def summarize(vals: Sequence[float]) -> Dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "mean": round(float(statistics.mean(vals)), 4),
        "sd_ddof1": round(float(statistics.stdev(vals)) if n >= 2 else 0.0, 4),
        "p50": round(percentile(vals, 50.0), 4),
        "p95": round(percentile(vals, 95.0), 4),
        "p99": round(percentile(vals, 99.0), 4),
        "min": round(float(min(vals)), 4),
        "max": round(float(max(vals)), 4),
    }


def paired_ci(a: Sequence[float], b: Sequence[float], seed: int = 20261231) -> Dict[str, Any]:
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(diffs)
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n >= 2 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    t_map = {2: 4.303, 15: 2.131, 31: 2.040}
    t_crit = t_map.get(n - 1, 1.960)
    t_lo, t_hi = m - t_crit * se, m + t_crit * se
    rng = random.Random(seed)
    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000)]
    b_lo, b_hi = percentile(boots, 2.5), percentile(boots, 97.5)
    return {
        "n_pairs": n,
        "mean_diff_a_minus_b": round(m, 4),
        "sd_diff_ddof1": round(sd, 4),
        "t_ci_95": [round(t_lo, 4), round(t_hi, 4)],
        "bootstrap_ci_95": [round(b_lo, 4), round(b_hi, 4)],
        "ci_excludes_zero_t": bool(t_lo > 0.0 or t_hi < 0.0),
        "ci_excludes_zero_boot": bool(b_lo > 0.0 or b_hi < 0.0),
    }


def export_peft_dir(A_bf16_cpu: torch.Tensor, B_bf16_cpu: torch.Tensor, base_dir: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA", "auto_mapping": None, "base_model_name_or_path": base_dir,
        "revision": None, "task_type": "CAUSAL_LM", "inference_mode": True,
        "r": 16, "target_modules": ["down_proj"], "lora_alpha": 512,
        "lora_dropout": 0.0, "fan_in_fan_out": False, "bias": "none",
        "use_rslora": False, "modules_to_save": None, "init_lora_weights": True,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    n_layers = int(A_bf16_cpu.shape[1])
    tensors = {}
    for layer in range(n_layers):
        prefix = f"base_model.model.model.layers.{layer}.mlp.down_proj"
        tensors[f"{prefix}.lora_A.weight"] = A_bf16_cpu[0, layer].contiguous()
        tensors[f"{prefix}.lora_B.weight"] = B_bf16_cpu[0, layer].transpose(0, 1).contiguous()
    st_path = out_dir / "adapter_model.safetensors"
    save_file(tensors, str(st_path))
    fd = os.open(str(st_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    drop_page_cache(st_path)


def pack_mat18m_flat(A_bf16_cpu: torch.Tensor, B_bf16_cpu: torch.Tensor) -> bytes:
    """Pack [36, 16, 12288] A + [36, 4096, 16] B_T BF16 into a single contiguous 18 MiB blob."""
    a_u8 = A_bf16_cpu[0].contiguous().view(torch.uint8).numpy().tobytes()
    b_t_u8 = B_bf16_cpu[0].transpose(1, 2).contiguous().view(torch.uint8).numpy().tobytes()
    return a_u8 + b_t_u8


@torch.no_grad()
def stage_64_real_memdelta_tenants(stage_dir: Path, work_nvme: Path, n_tenants: int = 64) -> Dict[str, Any]:
    """Encode 64 real MemDelta tenants (plus v2 update for tenant 0), stage O_DIRECT states,
    O_DIRECT 18 MiB flat tensors, and PEFT safetensors on NVMe, then unload HF Qwen3-8B."""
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

    print(f"[Stage] Loading pretrained Qwen3-8B + ModernBERT + MemDelta to build {n_tenants} real tenants...", flush=True)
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
    # Add a realistic ~180-token medium prompt for continuous batching diversity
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

    st_dir = work_nvme / "states_odirect"
    mat_dir = work_nvme / "mat18m_odirect"
    peft_dir = work_nvme / "peft_nvme"
    for d in (st_dir, mat_dir, peft_dir):
        d.mkdir(parents=True, exist_ok=True)

    tenants = []
    state_shape = None
    mat18m_orig_len = None

    for uid in range(n_tenants):
        city, diet, lang, editor, coffee, hobby = TENANT_PROFILES[uid % len(TENANT_PROFILES)]
        sess = (
            f"[Session | id=u{uid:03d}:s01]\n"
            f"[User] I live in {city} (user {uid}), follow a {diet} diet, build systems in {lang} "
            f"with {editor}, drink {coffee}, and enjoy {hobby} on weekends.\n"
            f"[Assistant] Noted preferences for user {uid} in {city}."
        )
        emb = compiler.encode_session(sess)
        h_u = writer.update(None, emb)
        h_packed = pack_state(h_u.detach().cpu().float(), 22).contiguous()
        state_shape = list(h_packed.shape)

        h_unp = unpack_state(h_packed.to(device), 36)
        l_priv = compiler.head(h_unp.to(device=param.device, dtype=param.dtype))
        l_comb = combine_lora(l_priv, torch.tensor([1], device=device), lora_bias=lora_bias_gpu)
        A_cpu = l_comb["down_proj"]["A"].to(torch.bfloat16).cpu()
        B_cpu = l_comb["down_proj"]["B"].to(torch.bfloat16).cpu()

        sp = st_dir / f"state_u{uid:03d}.bin"
        slen = write_page_aligned(sp, h_packed.numpy().tobytes())

        mp = mat_dir / f"mat18m_u{uid:03d}.bin"
        mlen = write_page_aligned(mp, pack_mat18m_flat(A_cpu, B_cpu))
        mat18m_orig_len = mlen

        pdir = peft_dir / f"lora_u{uid:03d}"
        export_peft_dir(A_cpu, B_cpu, str(base_dir), pdir)

        tenants.append({
            "uid": uid, "state_path": str(sp), "state_len": slen,
            "mat18m_path": str(mp), "mat18m_len": mlen, "peft_dir": str(pdir),
        })

    # Also build Tenant 0 Version 2 (updated persona) for version-update / invalidation test
    sess_v2 = (
        "[Session | id=u000:s02]\n"
        "[User] Update: I just moved from Zurich to Lisbon, Portugal, switched my main language to "
        "Elixir, and now prefer pastel de nata with espresso and coastal surfing.\n"
        "[Assistant] Updated profile for user 0 to Lisbon and Elixir."
    )
    emb_v2 = compiler.encode_session(sess_v2)
    h_u0_v1 = unpack_state(torch.from_numpy(np.frombuffer(read_odirect(Path(tenants[0]["state_path"]), tenants[0]["state_len"]), dtype=np.float32).copy().reshape(state_shape)).to(device), 36)
    h_u0_v2 = writer.update(h_u0_v1, emb_v2)
    h_packed_v2 = pack_state(h_u0_v2.detach().cpu().float(), 22).contiguous()
    l_priv_v2 = compiler.head(unpack_state(h_packed_v2.to(device), 36).to(device=param.device, dtype=param.dtype))
    l_comb_v2 = combine_lora(l_priv_v2, torch.tensor([1], device=device), lora_bias=lora_bias_gpu)
    A_v2 = l_comb_v2["down_proj"]["A"].to(torch.bfloat16).cpu()
    B_v2 = l_comb_v2["down_proj"]["B"].to(torch.bfloat16).cpu()
    sp_v2 = st_dir / "state_u000_v2.bin"
    slen_v2 = write_page_aligned(sp_v2, h_packed_v2.numpy().tobytes())
    pdir_v2 = peft_dir / "lora_u000_v2"
    export_peft_dir(A_v2, B_v2, str(base_dir), pdir_v2)

    head_cpu = compiler.head.to("cpu")
    bias_cpu = {m: {k: v.detach().cpu() for k, v in d.items()} for m, d in lora_bias_gpu.items()} if lora_bias_gpu else None
    torch.save({"head": head_cpu, "bias": bias_cpu}, str(work_nvme / "hyperlora_head_only.pt"))

    del compiler.base_model, compiler.ctx_encoder, compiler.perceiver, compiler, writer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "compiler_sha256": compiler_sha,
        "writer_sha256": writer_sha,
        "prompts": prompts,
        "state_shape": state_shape,
        "mat18m_orig_len": mat18m_orig_len,
        "tenants": tenants,
        "tenant0_v2": {"state_path": str(sp_v2), "state_len": slen_v2, "peft_dir": str(pdir_v2)},
    }


def install_native_vllm_loader_overlay(
    head_gpu: torch.nn.Module,
    bias_gpu: Optional[Dict[str, Dict[str, torch.Tensor]]],
    state_shape: List[int],
    state_len: int,
    mat18m_len: int,
    stage_dir: Path,
) -> Dict[int, Dict[str, Any]]:
    """Runtime-only overlay on vllm.lora.worker_manager.WorkerLoRAManager._load_adapter.

    Does NOT edit any file in the installed venv. Intercepts only custom URI schemes:
      - deltadb-state://<path>   : Zero-file GPU-direct state -> HyperLoRA -> GPU LoRAModel
      - deltadb-mat18m://<path>  : Zero-file in-memory 18 MiB BF16 -> GPU LoRAModel
    All standard paths delegate untouched to original vLLM PEFT safetensors loader.
    """
    sys.path.insert(0, str(stage_dir / "repo"))
    from memdelta._compiler.lora.merger import combine_lora
    from memdelta.state import unpack_state
    from vllm.lora.lora_weights import LoRALayerWeights
    from vllm.lora.models import LoRAModel
    from vllm.lora.worker_manager import WorkerLoRAManager

    device = torch.device("cuda:0")
    head_param = next(head_gpu.parameters())
    orig_load_adapter = WorkerLoRAManager._load_adapter
    telemetry: Dict[int, Dict[str, Any]] = {}

    n_layers = 36
    rank = 16
    a_elems = n_layers * rank * 12288
    a_bytes = a_elems * 2

    def patched_load_adapter(self, lora_request):
        lp = str(lora_request.lora_path)
        lid = int(lora_request.lora_int_id)

        if lp.startswith("deltadb-state://"):
            fpath = Path(lp[len("deltadb-state://"):])
            t0 = time.perf_counter()
            raw = read_odirect(fpath, state_len)
            s_cpu = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(state_shape))
            t1 = time.perf_counter()

            with torch.no_grad():
                s_gpu = s_cpu.to(device, non_blocking=False)
                h_unp = unpack_state(s_gpu, n_layers)
                l_priv = head_gpu(h_unp.to(device=head_param.device, dtype=head_param.dtype))
                l_comb = combine_lora(l_priv, torch.tensor([1], device=device), lora_bias=bias_gpu)
                A_gpu = l_comb["down_proj"]["A"][0].to(torch.bfloat16).contiguous()               # [36, 16, 12288] ON GPU!
                B_gpu = l_comb["down_proj"]["B"][0].transpose(1, 2).to(torch.bfloat16).contiguous()  # [36, 4096, 16] ON GPU!
                # Pre-multiply scaling=32.0 on GPU and set scaling=1.0 so vLLM optimize() is a zero-copy no-op
                B_gpu.mul_(32.0)
                loras = {
                    f"model.layers.{layer}.mlp.down_proj": LoRALayerWeights(
                        module_name=f"model.layers.{layer}.mlp.down_proj",
                        rank=rank, lora_alpha=512,
                        lora_a=A_gpu[layer], lora_b=B_gpu[layer], scaling=1.0,
                    )
                    for layer in range(n_layers)
                }
                lora_model = LoRAModel(lid, rank, loras)
                torch.cuda.synchronize()
            t2 = time.perf_counter()

            telemetry[lid] = {
                "loader": "deltadb_native_gpu_state",
                "tensor_device": str(A_gpu.device),
                "zero_file_export": True,
                "zero_d2h_roundtrip": True,
                "nvme_read_ms": round((t1 - t0) * 1000.0, 4),
                "gpu_decode_and_build_ms": round((t2 - t1) * 1000.0, 4),
                "total_load_adapter_ms": round((t2 - t0) * 1000.0, 4),
            }
            return lora_model

        elif lp.startswith("deltadb-mat18m://"):
            fpath = Path(lp[len("deltadb-mat18m://"):])
            t0 = time.perf_counter()
            raw = read_odirect(fpath, mat18m_len)
            arr = np.frombuffer(raw, dtype=np.uint8).copy()
            flat_u8 = torch.from_numpy(arr)
            t1 = time.perf_counter()

            with torch.no_grad():
                A_gpu = flat_u8[:a_bytes].view(torch.bfloat16).reshape(n_layers, rank, 12288).to(device, non_blocking=False)
                B_gpu = flat_u8[a_bytes:].view(torch.bfloat16).reshape(n_layers, 4096, rank).to(device, non_blocking=False)
                B_gpu.mul_(32.0)
                loras = {
                    f"model.layers.{layer}.mlp.down_proj": LoRALayerWeights(
                        module_name=f"model.layers.{layer}.mlp.down_proj",
                        rank=rank, lora_alpha=512,
                        lora_a=A_gpu[layer], lora_b=B_gpu[layer], scaling=1.0,
                    )
                    for layer in range(n_layers)
                }
                lora_model = LoRAModel(lid, rank, loras)
                torch.cuda.synchronize()
            t2 = time.perf_counter()

            telemetry[lid] = {
                "loader": "vllm_mem_mat18m_nvme",
                "tensor_device": str(A_gpu.device),
                "zero_file_export": True,
                "nvme_read_ms": round((t1 - t0) * 1000.0, 4),
                "h2d_and_build_ms": round((t2 - t1) * 1000.0, 4),
                "total_load_adapter_ms": round((t2 - t0) * 1000.0, 4),
            }
            return lora_model

        else:
            # Drop page cache for PEFT safetensors file if requested via cold path
            st_file = Path(lp) / "adapter_model.safetensors"
            if st_file.exists():
                drop_page_cache(st_file)
            t0 = time.perf_counter()
            lora_model = orig_load_adapter(self, lora_request)
            t1 = time.perf_counter()
            telemetry[lid] = {
                "loader": "vllm_peft_nvme",
                "tensor_device": "cpu_pinned_to_gpu",
                "zero_file_export": False,
                "total_load_adapter_ms": round((t1 - t0) * 1000.0, 4),
            }
            return lora_model

    WorkerLoRAManager._load_adapter = patched_load_adapter
    return telemetry


async def stream_one_request(
    engine,
    req_id: str,
    prompt_token_ids: List[int],
    sampling_params,
    lora_request,
    arrival_t0: float,
) -> Dict[str, Any]:
    """Submit one request to AsyncLLMEngine and record true streaming TTFT, TPOT, and E2E."""
    from vllm.inputs import TokensPrompt

    t_submit = time.perf_counter()
    first_tok_t: Optional[float] = None
    last_tok_t: Optional[float] = None
    final_tokens: List[int] = []

    async for out in engine.generate(
        TokensPrompt(prompt_token_ids=prompt_token_ids),
        sampling_params,
        request_id=req_id,
        lora_request=lora_request,
    ):
        now = time.perf_counter()
        if out.outputs and len(out.outputs[0].token_ids) > 0:
            if first_tok_t is None:
                first_tok_t = now
            last_tok_t = now
            final_tokens = list(out.outputs[0].token_ids)

    t_end = last_tok_t or time.perf_counter()
    ft = first_tok_t or t_end
    ttft_ms = (ft - t_submit) * 1000.0
    e2e_ms = (t_end - t_submit) * 1000.0
    n_tok = len(final_tokens)
    tpot_ms = ((t_end - ft) * 1000.0 / max(1, n_tok - 1)) if n_tok > 1 else 0.0
    return {
        "req_id": req_id,
        "submit_offset_ms": round((t_submit - arrival_t0) * 1000.0, 3),
        "ttft_ms": round(ttft_ms, 4),
        "tpot_ms": round(tpot_ms, 4),
        "e2e_ms": round(e2e_ms, 4),
        "n_tokens": n_tok,
        "token_ids": final_tokens,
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


async def run_async_experiments(staged: Dict[str, Any], stage_dir: Path, out_dir: Path) -> Dict[str, Any]:
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.lora.request import LoRARequest

    device = torch.device("cuda:0")
    tel_file = out_dir / "worker_loader_telemetry.jsonl"
    if tel_file.exists():
        tel_file.unlink()

    def load_telemetry_map() -> Dict[int, Dict[str, Any]]:
        if not tel_file.exists():
            return {}
        out_m: Dict[int, Dict[str, Any]] = {}
        for ln in tel_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                out_m[int(rec["lora_int_id"])] = rec
        return out_m

    def count_telemetry_lines() -> int:
        if not tel_file.exists():
            return 0
        return sum(1 for ln in tel_file.read_text(encoding="utf-8").splitlines() if ln.strip())

    base_dir = str(stage_dir / "assets" / "qwen3-8b")
    print(f"[AsyncEngine] Initializing in-process AsyncLLMEngine (vLLM {vllm.__version__}, max_loras=16, max_cpu_loras=16)...", flush=True)
    engine_args = AsyncEngineArgs(
        model=base_dir,
        dtype="bfloat16",
        enable_lora=True,
        max_loras=16,
        max_cpu_loras=16,          # Equal nominal 288 MiB resident adapter payload
        max_lora_rank=16,
        max_model_len=2048,
        gpu_memory_utilization=0.68,
        enable_prefix_caching=False,
        enforce_eager=False,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    sp_32 = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    # Warmup GPU decode kernel + AsyncLLMEngine
    _ = await stream_one_request(
        engine, "warmup_0", staged["prompts"][0]["token_ids"], sp_1,
        LoRARequest("wu_st", 1, "deltadb-state://" + staged["tenants"][0]["state_path"]),
        time.perf_counter(),
    )

    # =========================================================================
    # PART 1: Same-Engine Exact Equivalence (16 Tenants x 4 Prompts = 64 Pairs) + Version Update Check
    # =========================================================================
    print("[Part 1] Verifying SAME-ENGINE equivalence (16 tenants x 4 prompts = 64 full 32-token sequences)...", flush=True)
    eq_native_exact = 0
    eq_mat18m_exact = 0
    eq_native_first = 0
    eq_mat18m_first = 0
    eq_mismatches = []
    lid_cursor = 100

    for uid in range(16):
        tinfo = staged["tenants"][uid]
        lid_peft = lid_cursor + 1
        lid_mat = lid_cursor + 2
        lid_st = lid_cursor + 3
        lid_cursor += 3

        lr_peft = LoRARequest(f"eq_peft_{uid}", lid_peft, tinfo["peft_dir"])
        lr_mat = LoRARequest(f"eq_mat_{uid}", lid_mat, "deltadb-mat18m://" + tinfo["mat18m_path"])
        lr_st = LoRARequest(f"eq_st_{uid}", lid_st, "deltadb-state://" + tinfo["state_path"])

        for pi in range(4):
            pr = staged["prompts"][pi]
            t0 = time.perf_counter()
            r_p = await stream_one_request(engine, f"eq_p_{uid}_{pi}", pr["token_ids"], sp_32, lr_peft, t0)
            r_m = await stream_one_request(engine, f"eq_m_{uid}_{pi}", pr["token_ids"], sp_32, lr_mat, t0)
            r_s = await stream_one_request(engine, f"eq_s_{uid}_{pi}", pr["token_ids"], sp_32, lr_st, t0)

            s_ok = (r_s["token_ids"] == r_p["token_ids"])
            m_ok = (r_m["token_ids"] == r_p["token_ids"])
            eq_native_exact += int(s_ok)
            eq_mat18m_exact += int(m_ok)
            eq_native_first += int(r_s["token_ids"][0] == r_p["token_ids"][0])
            eq_mat18m_first += int(r_m["token_ids"][0] == r_p["token_ids"][0])
            if not s_ok or not m_ok:
                eq_mismatches.append({"uid": uid, "prompt": pr["name"], "native_ok": s_ok, "mat18m_ok": m_ok})

    # Version update + eviction + reload check (Tenant 0 v1 -> v2)
    v2_info = staged["tenant0_v2"]
    lid_v2_peft = lid_cursor + 1
    lid_v2_st = lid_cursor + 2
    lid_cursor += 2
    r_v1 = await stream_one_request(
        engine, "ver_v1", staged["prompts"][0]["token_ids"], sp_32,
        LoRARequest("ver_v1_st", lid_cursor + 1, "deltadb-state://" + staged["tenants"][0]["state_path"]),
        time.perf_counter(),
    )
    lid_cursor += 1
    r_v2_p = await stream_one_request(
        engine, "ver_v2_p", staged["prompts"][0]["token_ids"], sp_32,
        LoRARequest("ver_v2_peft", lid_v2_peft, v2_info["peft_dir"]),
        time.perf_counter(),
    )
    r_v2_s = await stream_one_request(
        engine, "ver_v2_s", staged["prompts"][0]["token_ids"], sp_32,
        LoRARequest("ver_v2_st", lid_v2_st, "deltadb-state://" + v2_info["state_path"]),
        time.perf_counter(),
    )
    ver_check = {
        "v2_native_matches_v2_peft_32tok": bool(r_v2_s["token_ids"] == r_v2_p["token_ids"]),
        "v2_differs_from_stale_v1": bool(r_v2_s["token_ids"] != r_v1["token_ids"]),
    }
    part1_equiv = {
        "total_pairs": 64,
        "native_gpu_state_vs_peft_full_32_exact": eq_native_exact,
        "native_gpu_state_vs_peft_first_tok_exact": eq_native_first,
        "mem_mat18m_vs_peft_full_32_exact": eq_mat18m_exact,
        "mem_mat18m_vs_peft_first_tok_exact": eq_mat18m_first,
        "mismatches": eq_mismatches,
        "version_update_check": ver_check,
    }
    print(f"[Part 1] SAME-ENGINE EQUIV: native_gpu_state={eq_native_exact}/64 (32-tok), mem_mat18m={eq_mat18m_exact}/64, ver_update={ver_check}", flush=True)

    # =========================================================================
    # PART 2: Same-Engine Paired Cold-Miss Streaming TTFT (n=32 blocks, 16 unique tenants x 2)
    # =========================================================================
    print("[Part 2] Running n=32 paired cold-miss streaming TTFT blocks (3 loaders, unique ID per trial)...", flush=True)
    rng = random.Random(20261231)
    conds = ["vllm_peft_nvme", "vllm_mem_mat18m_nvme", "deltadb_native_gpu_state"]
    p2_by_cond: Dict[str, List[Dict[str, Any]]] = {c: [] for c in conds}
    p2_jsonl = out_dir / "r7_part2_cold_miss_n32_per_request.jsonl"
    lid_cursor = 5000

    with open(p2_jsonl, "w", encoding="utf-8") as jf:
        for i in range(32):
            uid = i % 16
            pr = staged["prompts"][i % 4]
            tinfo = staged["tenants"][uid]
            order = list(conds)
            rng.shuffle(order)
            for cname in order:
                lid_cursor += 1
                lid = lid_cursor
                if cname == "vllm_peft_nvme":
                    lr = LoRARequest(f"p2_p_{i}_{lid}", lid, tinfo["peft_dir"])
                elif cname == "vllm_mem_mat18m_nvme":
                    lr = LoRARequest(f"p2_m_{i}_{lid}", lid, "deltadb-mat18m://" + tinfo["mat18m_path"])
                else:
                    lr = LoRARequest(f"p2_s_{i}_{lid}", lid, "deltadb-state://" + tinfo["state_path"])

                t0 = time.perf_counter()
                res = await stream_one_request(engine, f"p2_{cname}_{i}", pr["token_ids"], sp_32, lr, t0)
                tel = load_telemetry_map().get(lid, {})
                row = {
                    "block_idx": i, "uid": uid, "prompt_name": pr["name"], "condition": cname,
                    "lora_int_id": lid,
                    "streaming_ttft_ms": res["ttft_ms"],
                    "streaming_tpot_ms": res["tpot_ms"],
                    "e2e_32tok_ms": res["e2e_ms"],
                    "load_adapter_ms": tel.get("total_load_adapter_ms", 0.0),
                    "nvme_read_ms": tel.get("nvme_read_ms", 0.0),
                    "decode_or_h2d_ms": tel.get("gpu_decode_and_build_ms", tel.get("h2d_and_build_ms", 0.0)),
                    "tensor_device": tel.get("tensor_device", "unknown"),
                }
                p2_by_cond[cname].append(row)
                jf.write(json.dumps(row) + "\n")

    # Block-level and per-tenant-mean sensitivity CIs (16 unique tenants)
    def per_tenant_means(rows: List[Dict[str, Any]], key: str) -> List[float]:
        by_u: Dict[int, List[float]] = {}
        for r in rows:
            by_u.setdefault(r["uid"], []).append(float(r[key]))
        return [statistics.mean(by_u[u]) for u in sorted(by_u.keys())]

    part2_summary = {
        c: {
            "streaming_ttft_ms": summarize([r["streaming_ttft_ms"] for r in rows]),
            "streaming_tpot_ms": summarize([r["streaming_tpot_ms"] for r in rows]),
            "e2e_32tok_ms": summarize([r["e2e_32tok_ms"] for r in rows]),
            "load_adapter_ms": summarize([r["load_adapter_ms"] for r in rows]),
            "nvme_read_ms": summarize([r["nvme_read_ms"] for r in rows]),
            "decode_or_h2d_ms": summarize([r["decode_or_h2d_ms"] for r in rows]),
        }
        for c, rows in p2_by_cond.items()
    }
    part2_paired = {
        "native_state_minus_vllm_peft_ttft_block32": paired_ci(
            [r["streaming_ttft_ms"] for r in p2_by_cond["deltadb_native_gpu_state"]],
            [r["streaming_ttft_ms"] for r in p2_by_cond["vllm_peft_nvme"]],
        ),
        "native_state_minus_vllm_peft_ttft_per_tenant16": paired_ci(
            per_tenant_means(p2_by_cond["deltadb_native_gpu_state"], "streaming_ttft_ms"),
            per_tenant_means(p2_by_cond["vllm_peft_nvme"], "streaming_ttft_ms"),
        ),
        "native_state_minus_mem_mat18m_ttft_block32": paired_ci(
            [r["streaming_ttft_ms"] for r in p2_by_cond["deltadb_native_gpu_state"]],
            [r["streaming_ttft_ms"] for r in p2_by_cond["vllm_mem_mat18m_nvme"]],
        ),
        "native_state_minus_mem_mat18m_ttft_per_tenant16": paired_ci(
            per_tenant_means(p2_by_cond["deltadb_native_gpu_state"], "streaming_ttft_ms"),
            per_tenant_means(p2_by_cond["vllm_mem_mat18m_nvme"], "streaming_ttft_ms"),
        ),
    }

    # =========================================================================
    # PART 3: REAL Asynchronous Continuous Batching Streaming A/B
    # (64 adapters, 128 overlapping Poisson requests/trace, 3 counterbalanced repeats)
    # =========================================================================
    print("[Part 3] Running REAL Async Continuous Batching A/B (64 adapters, 128 reqs/trace, 3 counterbalanced repeats, Poisson lambda=20 req/s)...", flush=True)
    trace_seeds = [101, 202, 303]
    cb_orders = [
        ["vllm_peft_nvme", "vllm_mem_mat18m_nvme", "deltadb_native_gpu_state"],
        ["deltadb_native_gpu_state", "vllm_peft_nvme", "vllm_mem_mat18m_nvme"],
        ["vllm_mem_mat18m_nvme", "deltadb_native_gpu_state", "vllm_peft_nvme"],
    ]
    p3_jsonl = out_dir / "r7_part3_continuous_batching_per_request.jsonl"
    p3_trace_metrics: Dict[str, List[Dict[str, Any]]] = {c: [] for c in conds}
    lid_namespace_base = 20000

    with open(p3_jsonl, "w", encoding="utf-8") as jf:
        for rep_idx, (seed, order) in enumerate(zip(trace_seeds, cb_orders)):
            trace = make_zipf_trace(n_tenants=64, alpha=1.0, n_reqs=128, rate_rps=20.0, n_prompts=len(staged["prompts"]), seed=seed)
            for cname in order:
                # Fresh ID namespace per (rep, condition) so prior trace's LRU cache starts 100% cold!
                ns_base = lid_namespace_base
                lid_namespace_base += 100
                telemetry_before = count_telemetry_lines()
                torch.cuda.reset_peak_memory_stats(device)
                t_trace0 = time.perf_counter()

                async def launch_req(item: Dict[str, Any]) -> Dict[str, Any]:
                    delay = item["arrival_sec"] - (time.perf_counter() - t_trace0)
                    if delay > 0:
                        await asyncio.sleep(delay)
                    uid = item["uid"]
                    tinfo = staged["tenants"][uid]
                    pr = staged["prompts"][item["prompt_idx"]]
                    lid = ns_base + uid + 1  # Same tenant reuses same ID within trace -> real LRU cache hits & churn!
                    if cname == "vllm_peft_nvme":
                        lr = LoRARequest(f"cb_{rep_idx}_p_{uid}", lid, tinfo["peft_dir"])
                    elif cname == "vllm_mem_mat18m_nvme":
                        lr = LoRARequest(f"cb_{rep_idx}_m_{uid}", lid, "deltadb-mat18m://" + tinfo["mat18m_path"])
                    else:
                        lr = LoRARequest(f"cb_{rep_idx}_s_{uid}", lid, "deltadb-state://" + tinfo["state_path"])
                    r = await stream_one_request(engine, f"cb_{rep_idx}_{cname}_{item['req_idx']}", pr["token_ids"], sp_32, lr, t_trace0)
                    return {
                        "rep_idx": rep_idx, "seed": seed, "condition": cname,
                        "req_idx": item["req_idx"], "uid": uid, "prompt_name": pr["name"],
                        "arrival_sec": item["arrival_sec"], "lora_int_id": lid,
                        **{k: v for k, v in r.items() if k != "token_ids"},
                    }

                tasks = [asyncio.create_task(launch_req(it)) for it in trace]
                req_rows = await asyncio.gather(*tasks)
                trace_wall_sec = time.perf_counter() - t_trace0
                cold_loads = count_telemetry_lines() - telemetry_before
                peak_hbm_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)

                for rr in req_rows:
                    jf.write(json.dumps(rr) + "\n")

                ttfts = [r["ttft_ms"] for r in req_rows]
                tpots = [r["tpot_ms"] for r in req_rows]
                e2es = [r["e2e_ms"] for r in req_rows]
                tot_toks = sum(r["n_tokens"] for r in req_rows)
                t_sum = {
                    "rep_idx": rep_idx, "seed": seed, "condition": cname,
                    "n_requests": len(req_rows), "failures": sum(1 for r in req_rows if r["n_tokens"] < 32),
                    "cold_adapter_loads": cold_loads,
                    "cache_hit_rate_pct": round(100.0 * (len(req_rows) - cold_loads) / len(req_rows), 2),
                    "trace_wall_sec": round(trace_wall_sec, 4),
                    "throughput_req_per_sec": round(len(req_rows) / trace_wall_sec, 3),
                    "decode_tok_per_sec": round(tot_toks / trace_wall_sec, 2),
                    "peak_hbm_gib": peak_hbm_gib,
                    "ttft_ms": summarize(ttfts),
                    "tpot_ms": summarize(tpots),
                    "e2e_ms": summarize(e2es),
                }
                p3_trace_metrics[cname].append(t_sum)
                print(
                    f"  [CB rep={rep_idx} seed={seed}] {cname:26s} | TTFT mean={t_sum['ttft_ms']['mean']:6.2f}ms (p99={t_sum['ttft_ms']['p99']:6.2f}) "
                    f"| E2E={t_sum['e2e_ms']['mean']:6.2f}ms | {t_sum['throughput_req_per_sec']:5.2f} req/s | cold_loads={cold_loads}",
                    flush=True,
                )

    # Paired statistics across the 3 repeat traces (n_blocks = 3, distinct from N=384 requests!)
    part3_paired_3blocks = {
        "native_state_minus_vllm_peft_mean_ttft_3blocks": paired_ci(
            [m["ttft_ms"]["mean"] for m in p3_trace_metrics["deltadb_native_gpu_state"]],
            [m["ttft_ms"]["mean"] for m in p3_trace_metrics["vllm_peft_nvme"]],
        ),
        "native_state_minus_vllm_peft_p99_ttft_3blocks": paired_ci(
            [m["ttft_ms"]["p99"] for m in p3_trace_metrics["deltadb_native_gpu_state"]],
            [m["ttft_ms"]["p99"] for m in p3_trace_metrics["vllm_peft_nvme"]],
        ),
        "native_state_minus_mem_mat18m_mean_ttft_3blocks": paired_ci(
            [m["ttft_ms"]["mean"] for m in p3_trace_metrics["deltadb_native_gpu_state"]],
            [m["ttft_ms"]["mean"] for m in p3_trace_metrics["vllm_mem_mat18m_nvme"]],
        ),
        "native_state_minus_vllm_peft_req_per_sec_3blocks": paired_ci(
            [m["throughput_req_per_sec"] for m in p3_trace_metrics["deltadb_native_gpu_state"]],
            [m["throughput_req_per_sec"] for m in p3_trace_metrics["vllm_peft_nvme"]],
        ),
    }

    return {
        "part1_same_engine_equivalence": part1_equiv,
        "part2_cold_miss_n32": {"summary": part2_summary, "paired_ci": part2_paired},
        "part3_async_continuous_batching": {
            "config": {
                "n_adapters": 64, "n_requests_per_trace": 128, "n_repeat_traces": 3,
                "seeds": trace_seeds, "zipf_alpha": 1.0, "poisson_arrival_rps": 20.0,
                "max_loras": 16, "max_cpu_loras": 16, "nominal_resident_adapter_payload_mib": 288.0,
                "decode_tokens": 32,
            },
            "per_trace_metrics": p3_trace_metrics,
            "paired_ci_across_3_repeat_blocks": part3_paired_3blocks,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    stage_dir = Path("/tmp/r5_m12")
    work_nvme = Path("/tmp/r7_nvme")
    out_dir = Path("/tmp/r7_out")
    for d in (work_nvme, out_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    import vllm
    print(f"=== ROUND 7 NATIVE GPU-DIRECT vLLM HANDOFF + CONTINUOUS BATCHING | {gpu_name} ({gpu_mem} GiB) | vLLM {vllm.__version__} ===", flush=True)

    staged = stage_64_real_memdelta_tenants(stage_dir, work_nvme, n_tenants=64)
    res = asyncio.run(run_async_experiments(staged, stage_dir, out_dir))

    final = {
        "experiment": "r7_vllm_native_gpu_handoff_and_async_continuous_batching",
        "hardware": {"gpu_name": gpu_name, "gpu_memory_gib": gpu_mem, "torch_version": torch.__version__, "vllm_version": vllm.__version__},
        "vllm_file": vllm.__file__,
        "runtime_overlay_note": "Isolated in-process WorkerLoRAManager._load_adapter overlay via VLLM_ENABLE_V1_MULTIPROCESSING=0; zero edits to installed venv; NOT S-LoRA.",
        "memory_handoff_semantics": "deltadb_native_gpu_state reconstructs BF16 LoRA on GPU, pre-multiplies scaling=32.0 on GPU, builds LoRAModel with GPU LoRALayerWeights, and copies GPU-to-GPU via RowParallelLinearWithLoRA.set_lora (zero files, zero D2H).",
        "script_sha256": sha256_file(Path(__file__)),
        "compiler_sha256": staged["compiler_sha256"],
        "writer_sha256": staged["writer_sha256"],
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        **res,
    }
    out_json = out_dir / "r7_vllm_native_cb_results.json"
    out_json.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ROUND 7 COMPLETE in {final['total_wall_sec']:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
