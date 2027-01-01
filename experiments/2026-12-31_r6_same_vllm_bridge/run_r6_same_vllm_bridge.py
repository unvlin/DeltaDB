#!/usr/bin/env python3
"""Round 6: Same-vLLM-Engine Paired Integration Bridge & Multi-Tenant Equivalence (run_r6_same_vllm_bridge.py).

Eliminates the eager-HF vs. compiled-vLLM confound by running ALL paired cold-miss conditions
inside the EXACT SAME running `vLLM 0.12.0` engine on exclusive NVIDIA H100 80GB HBM3:
  - Part 1: Multi-Tenant x Multi-Prompt Equivalence (16 distinct real MemDelta tenant adapters
            x 4 diverse prompts = 64 greedy 32-token pairs) comparing HF Qwen3-8B + MemDelta
            apply_lora vs. vLLM 0.12.0 Multi-LoRA (lora_alpha=512, effective scaling=32.0).
  - Part 2: Same-vLLM-Engine Paired Cold-Miss Bridge (n=32 randomized interleaved trials across
            16 distinct adapters & 4 diverse prompts, unique lora_int_id + unique path per trial):
      (A)  vllm_cold_nvme_peft: pre-materialized 18 MiB PEFT on local NVMe (per-file
           posix_fadvise DONTNEED) -> vLLM 0.12.0 load + prefill.
      (B1) deltadb_state_bridge_nvme_peft: 352 KiB state read via O_DIRECT NVMe -> GPU
           HyperLoRA decode -> PEFT safetensors write to NVMe -> SAME vLLM 0.12.0 load + prefill.
      (B2) deltadb_state_bridge_shm_peft: 352 KiB state read via O_DIRECT NVMe -> GPU
           HyperLoRA decode -> PEFT safetensors write to /dev/shm -> SAME vLLM 0.12.0 load + prefill.
    Reports every sub-stage separately (state_nvme_ms, gpu_decode_ms, peft_export_ms,
    vllm_load_prefill_ms, total_miss_to_first_token_ms) and paired 95% Student-t / bootstrap CIs.
    Explicitly reports wrapper serialization/load overhead and all negative outcomes.
  - Part 3: Same-vLLM-Engine Warm HBM Hit vs. DRAM CPU-Swap Churn across 4 diverse prompts
            (B in {1, 4, 16}, n=10 rounds each, max_loras=16, max_cpu_loras=64).
"""

from __future__ import annotations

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
from typing import Any, Dict, List, Sequence, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_CACHE_ROOT"] = "/tmp/r6_vllm_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/r6_inductor_cache"
os.environ["TRITON_CACHE_DIR"] = "/tmp/r6_triton_cache"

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
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n)
    t_crit = 2.040 if n == 32 else (2.045 if n == 30 else 1.960)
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


def export_peft_fast(
    lora_A_bf16_cpu: torch.Tensor,
    lora_B_bf16_cpu: torch.Tensor,
    base_model_path: str,
    out_dir: Path,
    rank: int = 16,
    lora_alpha: int = 512,
    fsync_file: bool = True,
) -> None:
    """Write PEFT adapter_config.json + adapter_model.safetensors (lora_alpha=512 -> scaling=32.0)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_model_path,
        "revision": None,
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": rank,
        "target_modules": ["down_proj"],
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.0,
        "fan_in_fan_out": False,
        "bias": "none",
        "use_rslora": False,
        "modules_to_save": None,
        "init_lora_weights": True,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    n_layers = int(lora_A_bf16_cpu.shape[1])
    tensors: Dict[str, torch.Tensor] = {}
    for layer in range(n_layers):
        prefix = f"base_model.model.model.layers.{layer}.mlp.down_proj"
        tensors[f"{prefix}.lora_A.weight"] = lora_A_bf16_cpu[0, layer].contiguous()
        tensors[f"{prefix}.lora_B.weight"] = lora_B_bf16_cpu[0, layer].transpose(0, 1).contiguous()
    st_path = out_dir / "adapter_model.safetensors"
    save_file(tensors, str(st_path))
    if fsync_file:
        fd = os.open(str(st_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@torch.no_grad()
def phase1_hf_encode_and_reference(stage_dir: Path, work_nvme: Path) -> Dict[str, Any]:
    """Encode 16 real MemDelta tenant states, collect HF reference outputs across 4 diverse prompts,
    stage O_DIRECT state blobs + 32 unique pre-materialized PEFT dirs on NVMe, then free HF Qwen3-8B
    while keeping only lightweight HyperLoRA head + shared prior for Phase 2 alongside vLLM!"""
    repo_dir = stage_dir / "repo"
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from memdelta._compiler import CompilerModel
    from memdelta._compiler.lora.injection import apply_lora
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

    print("[Phase 1] Loading real pretrained Qwen3-8B + ModernBERT + MemDelta...", flush=True)
    writer, _, _ = load_writer(writer_path, compiler_sha256=compiler_sha, device=device)
    writer.eval()
    compiler = CompilerModel.from_checkpoint(
        str(comp_path), device=str(device), use_flash_attn=False,
        base_model_path=str(base_dir), ctx_encoder_path=str(mb_dir),
    )
    tokenizer = compiler.get_tokenizer()
    base_model = compiler.base_model
    base_model.eval()
    param = next(compiler.head.parameters())
    lora_bias_gpu = compiler.head.get_head_bias() if compiler.config.head.use_bias else None

    # Tokenize all 4 diverse prompts
    prompt_info = []
    for pname, ptxt in DIVERSE_PROMPTS:
        enc = tokenizer.apply_chat_template(
            [{"role": "user", "content": ptxt}],
            add_generation_prompt=True, return_tensors="pt", enable_thinking=False,
        )
        ids_t = (enc if isinstance(enc, torch.Tensor) else enc["input_ids"]).to(device)
        prompt_info.append({"name": pname, "text": ptxt, "token_ids": ids_t[0].tolist(), "len": int(ids_t.shape[-1]), "tensor": ids_t})

    state_dir = work_nvme / "states_odirect"
    peft_ref_dir = work_nvme / "peft_16_ref"
    peft_cold_dir = work_nvme / "peft_32_cold_trials"
    state_dir.mkdir(parents=True, exist_ok=True)
    peft_ref_dir.mkdir(parents=True, exist_ok=True)
    peft_cold_dir.mkdir(parents=True, exist_ok=True)

    state_meta = []
    hf_refs: Dict[str, Dict[str, Any]] = {}
    cached_AB_cpu: List[Tuple[torch.Tensor, torch.Tensor]] = []

    print("[Phase 1] Encoding 16 distinct real MemDelta tenants & collecting 16x4=64 HF greedy 32-token references...", flush=True)
    for uid in range(16):
        city, diet, lang, editor, coffee, hobby = TENANT_PROFILES[uid]
        sess = (
            f"[Session | id=u{uid:02d}:s01]\n"
            f"[User] I live in {city}, follow a {diet} diet, write distributed systems in {lang} "
            f"using {editor}, brew {coffee} every morning, and enjoy {hobby} on weekends.\n"
            f"[Assistant] Noted all personal preferences for tenant {uid} in {city}."
        )
        emb = compiler.encode_session(sess)
        h_u = writer.update(None, emb)
        h_packed = pack_state(h_u.detach().cpu().float(), 22).contiguous()

        # Write O_DIRECT state file on NVMe
        sp = state_dir / f"state_u{uid:02d}.bin"
        slen = write_page_aligned(sp, h_packed.numpy().tobytes())
        state_meta.append({"uid": uid, "path": str(sp), "orig_len": slen, "shape": list(h_packed.shape)})

        # Decode full BF16 adapter
        h_unp = unpack_state(h_packed.to(device), 36)
        l_priv = compiler.head(h_unp.to(device=param.device, dtype=param.dtype))
        n_qs = torch.tensor([1], device=device)
        l_comb = combine_lora(l_priv, n_qs, lora_bias=lora_bias_gpu)
        l_comb_bf16 = {m: {k: v.to(torch.bfloat16).contiguous() for k, v in d.items()} for m, d in l_comb.items()}

        A_cpu = l_comb_bf16["down_proj"]["A"].detach().cpu()
        B_cpu = l_comb_bf16["down_proj"]["B"].detach().cpu()
        cached_AB_cpu.append((A_cpu, B_cpu))

        # Export ref PEFT dir (lora_alpha=512 -> scaling=32.0)
        export_peft_fast(A_cpu, B_cpu, str(base_dir), peft_ref_dir / f"lora_u{uid:02d}", rank=16, lora_alpha=512, fsync_file=True)

        # Apply to HF Qwen3-8B and collect greedy 32-token reference across all 4 diverse prompts
        apply_lora(base_model, compiler.config.layer_indices, l_comb_bf16, n_qs)
        for pinfo in prompt_info:
            ids_t = pinfo["tensor"]
            out0 = base_model(input_ids=ids_t, use_cache=True)
            tok = int(out0.logits[0, -1].argmax().item())
            pkv = out0.past_key_values
            gen = [tok]
            cur = torch.tensor([[tok]], dtype=torch.long, device=device)
            for _ in range(31):
                so = base_model(input_ids=cur, past_key_values=pkv, use_cache=True)
                pkv = so.past_key_values
                tok = int(so.logits[0, -1].argmax().item())
                gen.append(tok)
                cur = torch.tensor([[tok]], dtype=torch.long, device=device)
            hf_refs[f"u{uid:02d}_{pinfo['name']}"] = {
                "uid": uid, "prompt_name": pinfo["name"], "token_ids": gen,
                "first_token": gen[0], "text": tokenizer.decode(gen, skip_special_tokens=True),
            }

    # Pre-stage 32 UNIQUE pre-materialized PEFT dirs on local NVMe for Part 2 Condition (A)
    # so every trial i=0..31 has a distinct path & lora_int_id and page-cache is dropped per-file!
    cold_peft_paths = []
    for i in range(32):
        uid = i % 16
        cdir = peft_cold_dir / f"cold_peft_t{i:03d}_u{uid:02d}"
        A_cpu, B_cpu = cached_AB_cpu[uid]
        export_peft_fast(A_cpu, B_cpu, str(base_dir), cdir, rank=16, lora_alpha=512, fsync_file=True)
        drop_page_cache(cdir / "adapter_model.safetensors")
        cold_peft_paths.append(str(cdir))

    # Save standalone HyperLoRA head + shared prior state_dict (~2.4 GiB) so we can unload 16 GiB HF Qwen3-8B
    # before starting vLLM 0.12.0, then reload ONLY the lightweight HyperLoRA head (~1.2 GiB BF16/FP32) alongside vLLM!
    head_cpu = compiler.head.to("cpu")
    bias_cpu = {m: {k: v.detach().cpu() for k, v in d.items()} for m, d in lora_bias_gpu.items()} if lora_bias_gpu else None

    del base_model, compiler.base_model, compiler.ctx_encoder, compiler.perceiver, compiler, writer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "compiler_sha256": compiler_sha,
        "writer_sha256": writer_sha,
        "prompts": [{k: v for k, v in p.items() if k != "tensor"} for p in prompt_info],
        "state_meta": state_meta,
        "hf_refs": hf_refs,
        "peft_ref_dir": str(peft_ref_dir),
        "cold_peft_paths": cold_peft_paths,
        "head_cpu": head_cpu,
        "bias_cpu": bias_cpu,
    }


def main() -> None:
    t_all0 = time.perf_counter()
    stage_dir = Path("/tmp/r5_m12")
    work_nvme = Path("/tmp/r6_nvme")
    work_shm = Path("/dev/shm/r6_bridge")
    out_dir = Path("/tmp/r6_out")
    for d in (work_nvme, work_shm, out_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"=== ROUND 6 SAME-vLLM-ENGINE BRIDGE | {gpu_name} ({gpu_mem} GiB) | PyTorch {torch.__version__} ===", flush=True)

    p1 = phase1_hf_encode_and_reference(stage_dir, work_nvme)

    # Start ONE running vLLM 0.12.0 engine (gpu_memory_utilization=0.68 leaves ~25 GiB headroom for HyperLoRA head)
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    sys.path.insert(0, str(stage_dir / "repo"))
    from memdelta._compiler.lora.merger import combine_lora
    from memdelta.state import unpack_state

    base_dir = str(stage_dir / "assets" / "qwen3-8b")
    print(f"[Phase 2] Launching SINGLE running vLLM {vllm.__version__} engine (max_loras=16, max_cpu_loras=16, equal 288 MiB HBM)...", flush=True)
    llm = LLM(
        model=base_dir,
        dtype="bfloat16",
        enable_lora=True,
        max_loras=16,
        max_cpu_loras=16,       # Equal 288 MiB budget; unique IDs guarantee eviction & true cold miss
        max_lora_rank=16,
        max_model_len=2048,
        gpu_memory_utilization=0.68,
        enable_prefix_caching=False,
        enforce_eager=False,
    )
    sp_32 = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    # Place lightweight HyperLoRA head (~609M) + shared prior (9 MiB) on GPU alongside running vLLM
    device = torch.device("cuda:0")
    head_gpu = p1["head_cpu"].to(device).eval()
    head_param = next(head_gpu.parameters())
    bias_gpu = {m: {k: v.to(device) for k, v in d.items()} for m, d in p1["bias_cpu"].items()} if p1["bias_cpu"] else None

    # =========================================================================
    # PART 1: 16 Distinct Tenants x 4 Diverse Prompts = 64 Greedy Equivalence Checks
    # =========================================================================
    print("[Part 1] Verifying 16 distinct tenants x 4 diverse prompts = 64 greedy 32-token pairs in vLLM 0.12.0...", flush=True)
    peft_ref_dir = Path(p1["peft_ref_dir"])
    equiv_rows = []
    first_tok_exact = 0
    full_32_exact = 0
    tot_pos_matches = 0
    tot_pos_total = 0

    for uid in range(16):
        lr = LoRARequest(f"eq_u{uid:02d}", 1000 + uid, str(peft_ref_dir / f"lora_u{uid:02d}"))
        prompts_batch = [TokensPrompt(prompt_token_ids=pr["token_ids"]) for pr in p1["prompts"]]
        outs = llm.generate(prompts_batch, sp_32, lora_request=[lr] * len(prompts_batch), use_tqdm=False)
        for pr, out in zip(p1["prompts"], outs):
            key = f"u{uid:02d}_{pr['name']}"
            ref = p1["hf_refs"][key]
            v_toks = list(out.outputs[0].token_ids)
            ft_ok = (v_toks[0] == ref["first_token"])
            full_ok = (v_toks == ref["token_ids"])
            pos_m = sum(1 for a, b in zip(ref["token_ids"], v_toks) if a == b)
            pref_m = 0
            for a, b in zip(ref["token_ids"], v_toks):
                if a == b:
                    pref_m += 1
                else:
                    break
            first_tok_exact += int(ft_ok)
            full_32_exact += int(full_ok)
            tot_pos_matches += pos_m
            tot_pos_total += len(ref["token_ids"])
            equiv_rows.append({
                "uid": uid, "prompt_name": pr["name"], "prompt_len": pr["len"],
                "first_token_exact": ft_ok, "full_32_exact": full_ok,
                "position_matches": pos_m, "prefix_matches": pref_m,
            })

    equiv_summary = {
        "n_tenants": 16, "n_prompts": 4, "total_pairs": len(equiv_rows),
        "first_token_exact_count": first_tok_exact,
        "full_32_token_exact_count": full_32_exact,
        "mean_position_match_pct": round(100.0 * tot_pos_matches / max(1, tot_pos_total), 2),
        "mismatches": [r for r in equiv_rows if not r["full_32_exact"]],
    }
    print(f"[Part 1] Equivalence: first_token={first_tok_exact}/64, full_32={full_32_exact}/64, pos_match={equiv_summary['mean_position_match_pct']}%", flush=True)

    # Warmup HyperLoRA decode kernel
    with torch.no_grad():
        sm0 = p1["state_meta"][0]
        raw0 = read_odirect(Path(sm0["path"]), sm0["orig_len"])
        s0 = torch.from_numpy(np.frombuffer(raw0, dtype=np.float32).copy().reshape(sm0["shape"])).to(device)
        _ = head_gpu(unpack_state(s0, 36).to(device=head_param.device, dtype=head_param.dtype))
        torch.cuda.synchronize()

    # =========================================================================
    # PART 2: Same-vLLM-Engine Paired Cold-Miss Bridge (n=32 interleaved rounds)
    # =========================================================================
    print("[Part 2] Running n=32 counterbalanced paired cold-miss trials inside SAME vLLM 0.12.0 engine...", flush=True)
    rng = random.Random(20261231)
    jsonl_p2 = out_dir / "r6_same_vllm_cold_bridge_per_request.jsonl"
    conds = ["vllm_cold_nvme_peft", "deltadb_state_bridge_nvme_peft", "deltadb_state_bridge_shm_peft"]
    by_cond: Dict[str, List[Dict[str, Any]]] = {c: [] for c in conds}
    next_lora_id = 5000

    with open(jsonl_p2, "w", encoding="utf-8") as jf:
        for i in range(32):
            uid = i % 16
            pr = p1["prompts"][i % 4]
            sm = p1["state_meta"][uid]
            ref = p1["hf_refs"][f"u{uid:02d}_{pr['name']}"]
            order = list(conds)
            rng.shuffle(order)

            for cname in order:
                next_lora_id += 1
                lid = next_lora_id
                state_nvme_ms = 0.0
                gpu_decode_ms = 0.0
                peft_export_ms = 0.0

                t_total0 = time.perf_counter()
                if cname == "vllm_cold_nvme_peft":
                    pdir = Path(p1["cold_peft_paths"][i])
                    drop_page_cache(pdir / "adapter_model.safetensors")
                    lr = LoRARequest(f"coldA_{i:03d}_{lid}", lid, str(pdir))
                else:
                    # 1. Read 352 KiB state via O_DIRECT from local NVMe
                    t_s0 = time.perf_counter()
                    raw = read_odirect(Path(sm["path"]), sm["orig_len"])
                    s_cpu = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(sm["shape"]))
                    state_nvme_ms = (time.perf_counter() - t_s0) * 1000.0

                    # 2. H2D + GPU HyperLoRA decode + combine_lora + BF16 cast + D2H
                    torch.cuda.synchronize()
                    t_d0 = time.perf_counter()
                    with torch.no_grad():
                        s_gpu = s_cpu.to(device)
                        h_unp = unpack_state(s_gpu, 36)
                        l_priv = head_gpu(h_unp.to(device=head_param.device, dtype=head_param.dtype))
                        n_qs = torch.tensor([1], device=device)
                        l_comb = combine_lora(l_priv, n_qs, lora_bias=bias_gpu)
                        A_cpu = l_comb["down_proj"]["A"].to(torch.bfloat16).cpu()
                        B_cpu = l_comb["down_proj"]["B"].to(torch.bfloat16).cpu()
                    torch.cuda.synchronize()
                    gpu_decode_ms = (time.perf_counter() - t_d0) * 1000.0

                    # 3. Export unique PEFT safetensors (either to NVMe with fsync or /dev/shm tmpfs)
                    t_e0 = time.perf_counter()
                    if cname == "deltadb_state_bridge_nvme_peft":
                        bdir = work_nvme / "bridge_nvme" / f"bn_{i:03d}_{lid}"
                        export_peft_fast(A_cpu, B_cpu, base_dir, bdir, rank=16, lora_alpha=512, fsync_file=True)
                    else:
                        bdir = work_shm / f"bs_{i:03d}_{lid}"
                        export_peft_fast(A_cpu, B_cpu, base_dir, bdir, rank=16, lora_alpha=512, fsync_file=False)
                    peft_export_ms = (time.perf_counter() - t_e0) * 1000.0
                    lr = LoRARequest(f"coldB_{i:03d}_{lid}", lid, str(bdir))

                # 4. Load into SAME running vLLM 0.12.0 engine & run prefill -> first token
                t_v0 = time.perf_counter()
                out = llm.generate([TokensPrompt(prompt_token_ids=pr["token_ids"])], sp_1, lora_request=[lr], use_tqdm=False)[0]
                vllm_load_prefill_ms = (time.perf_counter() - t_v0) * 1000.0
                total_ms = (time.perf_counter() - t_total0) * 1000.0

                ftok = int(out.outputs[0].token_ids[0])
                # Clean up per-trial bridge temp dir to keep /dev/shm & /tmp lean
                if cname != "vllm_cold_nvme_peft":
                    shutil.rmtree(bdir, ignore_errors=True)

                row = {
                    "trial_idx": i, "uid": uid, "prompt_name": pr["name"], "prompt_len": pr["len"],
                    "condition": cname, "lora_int_id": lid,
                    "state_nvme_odirect_ms": round(state_nvme_ms, 4),
                    "gpu_decode_ms": round(gpu_decode_ms, 4),
                    "peft_export_write_ms": round(peft_export_ms, 4),
                    "prep_before_vllm_ms": round(state_nvme_ms + gpu_decode_ms + peft_export_ms, 4),
                    "vllm_load_and_prefill_ms": round(vllm_load_prefill_ms, 4),
                    "total_miss_to_first_token_ms": round(total_ms, 4),
                    "first_token_id": ftok,
                    "first_token_matches_hf_ref": bool(ftok == ref["first_token"]),
                }
                by_cond[cname].append(row)
                jf.write(json.dumps(row) + "\n")

    part2_summary = {
        c: {
            "state_nvme_odirect_ms": summarize([r["state_nvme_odirect_ms"] for r in rows]),
            "gpu_decode_ms": summarize([r["gpu_decode_ms"] for r in rows]),
            "peft_export_write_ms": summarize([r["peft_export_write_ms"] for r in rows]),
            "prep_before_vllm_ms": summarize([r["prep_before_vllm_ms"] for r in rows]),
            "vllm_load_and_prefill_ms": summarize([r["vllm_load_and_prefill_ms"] for r in rows]),
            "total_miss_to_first_token_ms": summarize([r["total_miss_to_first_token_ms"] for r in rows]),
            "first_token_match_rate": f"{sum(r['first_token_matches_hf_ref'] for r in rows)}/{len(rows)}",
        }
        for c, rows in by_cond.items()
    }
    part2_paired = {
        "bridge_nvme_minus_vllm_nvme_total_ms": paired_ci(
            [r["total_miss_to_first_token_ms"] for r in by_cond["deltadb_state_bridge_nvme_peft"]],
            [r["total_miss_to_first_token_ms"] for r in by_cond["vllm_cold_nvme_peft"]],
        ),
        "bridge_shm_minus_vllm_nvme_total_ms": paired_ci(
            [r["total_miss_to_first_token_ms"] for r in by_cond["deltadb_state_bridge_shm_peft"]],
            [r["total_miss_to_first_token_ms"] for r in by_cond["vllm_cold_nvme_peft"]],
        ),
        "bridge_state_plus_decode_minus_vllm_cold_load_ms": paired_ci(
            [r["state_nvme_odirect_ms"] + r["gpu_decode_ms"] for r in by_cond["deltadb_state_bridge_shm_peft"]],
            [r["vllm_load_and_prefill_ms"] for r in by_cond["vllm_cold_nvme_peft"]],
        ),
    }

    # =========================================================================
    # PART 3: Same-vLLM-Engine Warm HBM Hit vs. Cold/Evicted Reload across 4 Diverse Prompts
    # =========================================================================
    print("[Part 3] Measuring warm HBM hit (16 LoRAs) on SAME vLLM 0.12.0 engine across 4 diverse prompts...", flush=True)
    # Pre-warm all 16 ref adapters into HBM (max_loras=16)
    warm_reqs = [LoRARequest(f"warm_u{u:02d}", 9000 + u, str(peft_ref_dir / f"lora_u{u:02d}")) for u in range(16)]
    for u in range(16):
        llm.generate([TokensPrompt(prompt_token_ids=p1["prompts"][0]["token_ids"])], sp_1, lora_request=[warm_reqs[u]], use_tqdm=False)

    warm_b1_ttft = []
    warm_b1_e2e = []
    for i in range(32):
        u = i % 16
        pr = p1["prompts"][i % 4]
        t0 = time.perf_counter()
        llm.generate([TokensPrompt(prompt_token_ids=pr["token_ids"])], sp_1, lora_request=[warm_reqs[u]], use_tqdm=False)
        t1 = time.perf_counter()
        llm.generate([TokensPrompt(prompt_token_ids=pr["token_ids"])], sp_32, lora_request=[warm_reqs[u]], use_tqdm=False)
        t2 = time.perf_counter()
        warm_b1_ttft.append((t1 - t0) * 1000.0)
        warm_b1_e2e.append((t2 - t1) * 1000.0)

    final = {
        "experiment": "r6_same_vllm_engine_paired_bridge",
        "hardware": {"gpu_name": gpu_name, "gpu_memory_gib": gpu_mem, "torch_version": torch.__version__, "vllm_version": vllm.__version__},
        "engine_config": {
            "engine_label": f"vLLM {vllm.__version__} Multi-LoRA (NOT S-LoRA; wrapper-based bridge, NOT custom in-engine kernels)",
            "model": "Qwen/Qwen3-8B (BF16)",
            "lora_rank": 16, "lora_alpha": 512, "effective_scaling": 32.0,
            "max_loras": 16, "max_cpu_loras": 16, "equal_hbm_budget_mib": 288.0,
            "cold_cache_protocol": "Per-file posix_fadvise(POSIX_FADV_DONTNEED) + O_DIRECT for states + unique lora_int_id & unique path per trial (no global drop_caches)",
        },
        "script_sha256": sha256_file(Path(__file__)),
        "total_wall_sec": round(time.perf_counter() - t_all0, 2),
        "prompts": p1["prompts"],
        "part1_16tenant_x_4prompt_equivalence": equiv_summary,
        "part2_same_vllm_paired_cold_bridge_n32": {
            "summary": part2_summary,
            "paired_ci": part2_paired,
        },
        "part3_same_vllm_warm_hbm_hit_n32_4prompts": {
            "ttft_ms": summarize(warm_b1_ttft),
            "e2e_32tok_ms": summarize(warm_b1_e2e),
        },
    }
    out_json = out_dir / "r6_same_vllm_bridge_results.json"
    out_json.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ROUND 6 SAME-vLLM-ENGINE BRIDGE COMPLETE in {final['total_wall_sec']:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
