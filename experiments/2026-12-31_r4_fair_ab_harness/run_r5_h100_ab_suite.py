#!/usr/bin/env python3
"""Round 5 Real H100 Production A/B & High-Sample Same-Tier Suite (run_r5_h100_ab_suite.py).

Executes two real pretrained Qwen3-8B + MemDelta suites on an exclusive NVIDIA H100 80GB HBM3:
  Suite B (High-Sample Same-Tier 2x3 Fair Comparison, upgrading exp12):
    - Real pretrained Qwen/Qwen3-8B (BF16) + ModernBERT-base + Tassels-zcx/MemDelta (strict=True)
    - Counterbalanced randomized interleaved order across n=30 rounds (after 3 warmup) at B=1
      for all 7 cells: Tier-1A HBM Hit, DRAM {Dedup 9M, Full 18M, State-Decode 352K},
      and NVMe O_DIRECT {State-Decode 352K, Dedup 9M, Full 18M}
    - Full per-request JSONL + 32-step all-logits equivalence + paired 95% t/bootstrap CIs
    - Multi-tenant batched adapter prep + batched Qwen3-8B prefill at B=4 and B=16 (n=15 rounds)

  Suite A (Apples-to-Apples Production vLLM 0.12.0 Multi-LoRA vs. DeltaDB-Real-Qwen3-8B Pilot):
    - Identical official Qwen/Qwen3-8B (BF16) checkpoint on BOTH engines
    - 64 real MemDelta-generated user states exported as real PEFT down_proj r=16 BF16 adapters
    - Explicit greedy 32-token equivalence verification between vLLM 0.12.0 Multi-LoRA and
      HF Qwen3-8B + MemDelta apply_lora on the exact same prompt + MemDelta adapter
    - Equal 288 MiB HBM adapter budget (vLLM max_loras=16 x 18 MiB vs DeltaDB 276.25 MiB net)
    - Real end-to-end vLLM 0.12.0 Multi-LoRA measurements (Warm HBM Hit 16 LoRAs, DRAM CPU-Swap
      Churn 64 LoRAs, Cold NVMe Disk Load) at B in {1, 4, 16} with raw per-request/batch timings

Strictly offline (HF_HUB_OFFLINE=1). Never relabels vLLM as S-LoRA. Never modifies prior raw files.
"""

from __future__ import annotations

import argparse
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
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import numpy as np
import torch
from safetensors.torch import save_file

PAGE_SIZE = 4096
_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
POSIX_FADV_DONTNEED = 4

PROMPT_SHORT = (
    "Based on what you remember about me, recommend a weekend trip, a meal option, "
    "and a developer tool setup tailored to my preferences."
)

DOMAINS = [
    ("Zurich", "vegetarian", "Rust", "Neovim", "Ethiopian V60", "alpine hiking"),
    ("Kyoto", "pescatarian", "C++", "Emacs", "matcha latte", "cycling"),
    ("Seattle", "vegan", "Python", "VS Code", "espresso", "kayaking"),
    ("Munich", "Mediterranean", "Go", "Helix", "flat white", "bouldering"),
    ("Toronto", "gluten-free", "TypeScript", "Zed", "cold brew", "running"),
    ("Singapore", "spicy Sichuan", "Java", "IntelliJ", "kopi", "swimming"),
    ("Austin", "Tex-Mex", "Zig", "Vim", "pour-over", "trail running"),
    ("Stockholm", "Nordic", "Scala", "Sublime", "drip coffee", "skiing"),
]


def drop_page_cache(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        _LIBC.posix_fadvise(fd, ctypes.c_longlong(0), ctypes.c_longlong(size), ctypes.c_int(POSIX_FADV_DONTNEED))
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


def pack_lora_flat(lora_dict: Dict[str, Dict[str, torch.Tensor]], target_dtype: torch.dtype = torch.bfloat16) -> Tuple[bytes, Dict[str, Any]]:
    meta: Dict[str, Any] = {"dtype": str(target_dtype).replace("torch.", ""), "entries": []}
    parts: List[bytes] = []
    offset = 0
    for mname in sorted(lora_dict.keys()):
        for mat in ("A", "B"):
            t = lora_dict[mname][mat].detach().cpu().to(target_dtype).contiguous()
            raw = t.view(torch.uint8).numpy().tobytes()
            meta["entries"].append({
                "module": mname, "matrix": mat, "shape": list(t.shape),
                "offset": offset, "nbytes": len(raw),
            })
            parts.append(raw)
            offset += len(raw)
    return b"".join(parts), meta


def unpack_lora_flat(raw_bytes: bytes, meta: Dict[str, Any]) -> Dict[str, Dict[str, torch.Tensor]]:
    dtype = getattr(torch, meta["dtype"])
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
    flat_u8 = torch.from_numpy(arr)
    out: Dict[str, Dict[str, torch.Tensor]] = {}
    for e in meta["entries"]:
        t = flat_u8[e["offset"] : e["offset"] + e["nbytes"]].view(dtype).reshape(e["shape"])
        out.setdefault(e["module"], {})[e["matrix"]] = t
    return out


def cast_lora(lora_dict: Dict[str, Dict[str, torch.Tensor]], dtype: torch.dtype) -> Dict[str, Dict[str, torch.Tensor]]:
    return {m: {k: v.to(dtype=dtype).contiguous() for k, v in mats.items()} for m, mats in lora_dict.items()}


def move_lora(lora_dict: Dict[str, Dict[str, torch.Tensor]], device: torch.device) -> Dict[str, Dict[str, torch.Tensor]]:
    return {m: {k: v.to(device, non_blocking=False) for k, v in mats.items()} for m, mats in lora_dict.items()}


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


def summarize(vals: Sequence[float]) -> Dict[str, float]:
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


def paired_stats(a: Sequence[float], b: Sequence[float], seed: int = 20261231) -> Dict[str, Any]:
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(diffs)
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n)
    # t_crit for df=29 is 2.045, df=14 is 2.145
    t_crit = 2.045 if n == 30 else (2.145 if n == 15 else 1.960)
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


def export_memdelta_lora_to_peft(
    lora_combined: Dict[str, Dict[str, torch.Tensor]],
    base_model_path: str,
    out_dir: Path,
    rank: int = 16,
    lora_alpha: int = 16,
) -> int:
    """Export real MemDelta combined down_proj BF16 LoRA to standard PEFT safetensors for vLLM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    A = lora_combined["down_proj"]["A"].detach().cpu().to(torch.bfloat16).contiguous()  # [1, 36, 16, 12288]
    B = lora_combined["down_proj"]["B"].detach().cpu().to(torch.bfloat16).contiguous()  # [1, 36, 16, 4096]
    n_layers = int(A.shape[1])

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
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensors: Dict[str, torch.Tensor] = {}
    for layer in range(n_layers):
        prefix = f"base_model.model.model.layers.{layer}.mlp.down_proj"
        # MemDelta apply_lora computes (x @ A.T) @ B, where A:[r, in], B:[r, out]
        # PEFT / vLLM expects lora_A:[r, in], lora_B:[out, r] -> transpose B!
        tensors[f"{prefix}.lora_A.weight"] = A[0, layer].contiguous()
        tensors[f"{prefix}.lora_B.weight"] = B[0, layer].transpose(0, 1).contiguous()
    st_path = out_dir / "adapter_model.safetensors"
    save_file(tensors, str(st_path))
    return st_path.stat().st_size


@torch.inference_mode()
def run_suite_b_and_export(stage_dir: Path, out_dir: Path, n_b1: int = 30, n_batched: int = 15, n_peft: int = 64) -> Dict[str, Any]:
    """Run Suite B (n=30 B=1 + n=15 B=4,16 same-tier real pretrained) and export 64 real MemDelta PEFT LoRAs."""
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

    print("[Suite B] Loading real pretrained Qwen3-8B + ModernBERT + MemDelta...", flush=True)
    writer, _, _ = load_writer(writer_path, compiler_sha256=compiler_sha, device=device)
    writer.eval()
    compiler = CompilerModel.from_checkpoint(
        str(comp_path),
        device=str(device),
        use_flash_attn=False,
        base_model_path=str(base_dir),
        ctx_encoder_path=str(mb_dir),
    )
    tokenizer = compiler.get_tokenizer()
    base_model = compiler.base_model
    base_model.eval()
    param = next(compiler.head.parameters())

    # Encode 64 distinct real user states via ModernBERT + Perceiver + DeltaWriter
    print(f"[Suite B] Encoding {n_peft} distinct real MemDelta tenant states...", flush=True)
    peft_root = out_dir / "memdelta_peft_64"
    nvme_dir = out_dir / "nvme_blobs"
    peft_root.mkdir(parents=True, exist_ok=True)
    nvme_dir.mkdir(parents=True, exist_ok=True)

    states_packed_cpu: List[torch.Tensor] = []
    lora_combined_bf16_list: List[Dict[str, Dict[str, torch.Tensor]]] = []
    lora_private_bf16_list: List[Dict[str, Dict[str, torch.Tensor]]] = []

    lora_bias_gpu = compiler.head.get_head_bias() if compiler.config.head.use_bias else None
    lora_bias_bf16 = cast_lora(lora_bias_gpu, torch.bfloat16) if lora_bias_gpu is not None else None

    for uid in range(n_peft):
        city, diet, lang, editor, coffee, hobby = DOMAINS[uid % len(DOMAINS)]
        session_txt = (
            f"[Session | id=u{uid:03d}:s01]\n"
            f"[User] I live in {city} (tenant {uid}), follow a {diet} diet, write systems in {lang} "
            f"using {editor}, drink {coffee}, and love {hobby} on weekends.\n"
            f"[Assistant] Noted preferences for tenant {uid} in {city}."
        )
        emb = compiler.encode_session(session_txt)
        h_u = writer.update(None, emb)
        h_packed = pack_state(h_u.detach().cpu().float(), 22).contiguous()
        states_packed_cpu.append(h_packed)

        # Decode full BF16 adapter & export PEFT safetensors for Suite A vLLM A/B
        h_unp_gpu = unpack_state(h_packed.to(device), 36)
        l_priv = compiler.head(h_unp_gpu.to(device=param.device, dtype=param.dtype))
        n_qs = torch.tensor([1], device=device)
        l_comb = combine_lora(l_priv, n_qs, lora_bias=lora_bias_gpu)
        l_comb_bf16 = cast_lora(l_comb, torch.bfloat16)
        l_priv_bf16 = cast_lora(l_priv, torch.bfloat16)

        export_memdelta_lora_to_peft(l_comb_bf16, str(base_dir), peft_root / f"lora_{uid:03d}", rank=16, lora_alpha=16)

        if uid < 16:
            lora_combined_bf16_list.append({m: {k: v.cpu() for k, v in d.items()} for m, d in l_comb_bf16.items()})
            lora_private_bf16_list.append({m: {k: v.cpu() for k, v in d.items()} for m, d in l_priv_bf16.items()})

    # Stage tenant 0..15 blobs in pinned DRAM and O_DIRECT NVMe
    state0_raw = states_packed_cpu[0].numpy().tobytes()
    priv0_raw, priv0_meta = pack_lora_flat(lora_private_bf16_list[0], torch.bfloat16)
    full0_raw, full0_meta = pack_lora_flat(lora_combined_bf16_list[0], torch.bfloat16)

    state0_nvme_path = nvme_dir / "state_000.bin"
    priv0_nvme_path = nvme_dir / "priv_000.bin"
    full0_nvme_path = nvme_dir / "full_000.bin"
    state0_len = write_page_aligned(state0_nvme_path, state0_raw)
    priv0_len = write_page_aligned(priv0_nvme_path, priv0_raw)
    full0_len = write_page_aligned(full0_nvme_path, full0_raw)

    # Pinned DRAM copies for tenant 0
    state0_pinned = states_packed_cpu[0].pin_memory()
    priv0_pinned = {m: {k: v.pin_memory() for k, v in d.items()} for m, d in lora_private_bf16_list[0].items()}
    full0_pinned = {m: {k: v.pin_memory() for k, v in d.items()} for m, d in lora_combined_bf16_list[0].items()}
    full0_hbm = move_lora(lora_combined_bf16_list[0], device)

    # Prompt tokenization
    messages = [{"role": "user", "content": PROMPT_SHORT}]
    enc_prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
    input_ids = (enc_prompt if isinstance(enc_prompt, torch.Tensor) else enc_prompt["input_ids"]).to(device)
    prompt_token_ids_list = input_ids[0].tolist()
    prompt_tokens = len(prompt_token_ids_list)

    def run_decode_32(capture_logits: bool = False) -> Tuple[float, float, float, List[int], Optional[torch.Tensor]]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = base_model(input_ids=input_ids, use_cache=True)
        step0 = out.logits[0, -1]
        tok = int(step0.argmax().item())
        pkv = out.past_key_values
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        logits_list = [step0.float().cpu()] if capture_logits else []
        gen = [tok]
        cur = torch.tensor([[tok]], dtype=torch.long, device=device)
        for _ in range(31):
            so = base_model(input_ids=cur, past_key_values=pkv, use_cache=True)
            pkv = so.past_key_values
            sl = so.logits[0, -1]
            tok = int(sl.argmax().item())
            gen.append(tok)
            if capture_logits:
                logits_list.append(sl.float().cpu())
            cur = torch.tensor([[tok]], dtype=torch.long, device=device)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        prefill_ms = (t1 - t0) * 1000.0
        tpot_ms = ((t2 - t1) * 1000.0) / 31.0
        e2e_dec_ms = (t2 - t0) * 1000.0
        return prefill_ms, tpot_ms, e2e_dec_ms, gen, (torch.stack(logits_list, 0) if capture_logits else None)

    def run_one_cell(cell_name: str, capture_logits: bool = False) -> Dict[str, Any]:
        disk_ms = h2d_ms = dec_ms = att_ms = 0.0
        n_qs = torch.tensor([1], device=device)
        torch.cuda.synchronize()
        t_prep0 = time.perf_counter()

        if cell_name == "tier1a_hbm_hit":
            t_a0 = time.perf_counter()
            apply_lora(base_model, compiler.config.layer_indices, full0_hbm, n_qs)
            torch.cuda.synchronize()
            att_ms = (time.perf_counter() - t_a0) * 1000.0

        elif cell_name == "dram_dedup_9m_bf16":
            t_h0 = time.perf_counter()
            priv_gpu = move_lora(priv0_pinned, device)
            torch.cuda.synchronize()
            h2d_ms = (time.perf_counter() - t_h0) * 1000.0
            t_d0 = time.perf_counter()
            comb_gpu = combine_lora(priv_gpu, n_qs, lora_bias=lora_bias_bf16)
            torch.cuda.synchronize()
            dec_ms = (time.perf_counter() - t_d0) * 1000.0
            t_a0 = time.perf_counter()
            apply_lora(base_model, compiler.config.layer_indices, comb_gpu, n_qs)
            torch.cuda.synchronize()
            att_ms = (time.perf_counter() - t_a0) * 1000.0

        elif cell_name == "dram_full_18m_bf16":
            t_h0 = time.perf_counter()
            full_gpu = move_lora(full0_pinned, device)
            torch.cuda.synchronize()
            h2d_ms = (time.perf_counter() - t_h0) * 1000.0
            t_a0 = time.perf_counter()
            apply_lora(base_model, compiler.config.layer_indices, full_gpu, n_qs)
            torch.cuda.synchronize()
            att_ms = (time.perf_counter() - t_a0) * 1000.0

        elif cell_name == "dram_state_decode_352k":
            t_h0 = time.perf_counter()
            s_gpu = state0_pinned.to(device, non_blocking=False)
            torch.cuda.synchronize()
            h2d_ms = (time.perf_counter() - t_h0) * 1000.0
            t_d0 = time.perf_counter()
            h_unp = unpack_state(s_gpu, 36)
            l_priv = compiler.head(h_unp.to(device=param.device, dtype=param.dtype))
            comb_gpu = cast_lora(combine_lora(l_priv, n_qs, lora_bias=lora_bias_gpu), torch.bfloat16)
            torch.cuda.synchronize()
            dec_ms = (time.perf_counter() - t_d0) * 1000.0
            t_a0 = time.perf_counter()
            apply_lora(base_model, compiler.config.layer_indices, comb_gpu, n_qs)
            torch.cuda.synchronize()
            att_ms = (time.perf_counter() - t_a0) * 1000.0

        elif cell_name == "nvme_state_decode_352k":
            t_k0 = time.perf_counter()
            raw = read_odirect(state0_nvme_path, state0_len)
            s_cpu = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(states_packed_cpu[0].shape))
            disk_ms = (time.perf_counter() - t_k0) * 1000.0
            t_h0 = time.perf_counter()
            s_gpu = s_cpu.to(device, non_blocking=False)
            torch.cuda.synchronize()
            h2d_ms = (time.perf_counter() - t_h0) * 1000.0
            t_d0 = time.perf_counter()
            h_unp = unpack_state(s_gpu, 36)
            l_priv = compiler.head(h_unp.to(device=param.device, dtype=param.dtype))
            comb_gpu = cast_lora(combine_lora(l_priv, n_qs, lora_bias=lora_bias_gpu), torch.bfloat16)
            torch.cuda.synchronize()
            dec_ms = (time.perf_counter() - t_d0) * 1000.0
            t_a0 = time.perf_counter()
            apply_lora(base_model, compiler.config.layer_indices, comb_gpu, n_qs)
            torch.cuda.synchronize()
            att_ms = (time.perf_counter() - t_a0) * 1000.0

        elif cell_name == "nvme_dedup_9m_bf16":
            t_k0 = time.perf_counter()
            raw = read_odirect(priv0_nvme_path, priv0_len)
            p_cpu = unpack_lora_flat(raw, priv0_meta)
            disk_ms = (time.perf_counter() - t_k0) * 1000.0
            t_h0 = time.perf_counter()
            p_gpu = move_lora(p_cpu, device)
            torch.cuda.synchronize()
            h2d_ms = (time.perf_counter() - t_h0) * 1000.0
            t_d0 = time.perf_counter()
            comb_gpu = combine_lora(p_gpu, n_qs, lora_bias=lora_bias_bf16)
            torch.cuda.synchronize()
            dec_ms = (time.perf_counter() - t_d0) * 1000.0
            t_a0 = time.perf_counter()
            apply_lora(base_model, compiler.config.layer_indices, comb_gpu, n_qs)
            torch.cuda.synchronize()
            att_ms = (time.perf_counter() - t_a0) * 1000.0

        elif cell_name == "nvme_full_18m_bf16":
            t_k0 = time.perf_counter()
            raw = read_odirect(full0_nvme_path, full0_len)
            f_cpu = unpack_lora_flat(raw, full0_meta)
            disk_ms = (time.perf_counter() - t_k0) * 1000.0
            t_h0 = time.perf_counter()
            f_gpu = move_lora(f_cpu, device)
            torch.cuda.synchronize()
            h2d_ms = (time.perf_counter() - t_h0) * 1000.0
            t_a0 = time.perf_counter()
            apply_lora(base_model, compiler.config.layer_indices, f_gpu, n_qs)
            torch.cuda.synchronize()
            att_ms = (time.perf_counter() - t_a0) * 1000.0

        torch.cuda.synchronize()
        prep_total_ms = (time.perf_counter() - t_prep0) * 1000.0
        prefill_ms, tpot_ms, e2e_dec_ms, gen_ids, logits = run_decode_32(capture_logits=capture_logits)
        return {
            "prep_disk_ms": round(disk_ms, 4),
            "prep_h2d_ms": round(h2d_ms, 4),
            "prep_decode_ms": round(dec_ms, 4),
            "prep_attach_ms": round(att_ms, 4),
            "prep_total_ms": round(prep_total_ms, 4),
            "prefill_ms": round(prefill_ms, 4),
            "ttft_ms": round(prep_total_ms + prefill_ms, 4),
            "tpot_ms": round(tpot_ms, 4),
            "e2e_ms": round(prep_total_ms + e2e_dec_ms, 4),
            "peak_hbm_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
            "token_ids": gen_ids,
            "logits": logits,
        }

    cells_b1 = [
        "tier1a_hbm_hit",
        "dram_dedup_9m_bf16",
        "dram_full_18m_bf16",
        "dram_state_decode_352k",
        "nvme_state_decode_352k",
        "nvme_dedup_9m_bf16",
        "nvme_full_18m_bf16",
    ]

    # Reference 32-step logits & equivalence across all 7 cells
    print("[Suite B] Verifying 32-step all-logits equivalence across all 7 cells...", flush=True)
    ref_out = run_one_cell("tier1a_hbm_hit", capture_logits=True)
    ref_logits = ref_out["logits"]
    ref_tokens = ref_out["token_ids"]
    ref_text = tokenizer.decode(ref_tokens, skip_special_tokens=True)
    equiv_b1: Dict[str, Any] = {}
    for cname in cells_b1:
        co = run_one_cell(cname, capture_logits=True)
        max_ld = float((ref_logits - co["logits"]).abs().max().item())
        equiv_b1[cname] = {
            "max_logit_diff_32_steps": round(max_ld, 8),
            "tokens_exact_match": bool(co["token_ids"] == ref_tokens),
        }
    print("[Suite B] Equivalence:", json.dumps(equiv_b1), flush=True)

    # Warmup 3 rounds
    for _ in range(3):
        for cname in cells_b1:
            run_one_cell(cname, capture_logits=False)

    # n=30 counterbalanced randomized interleaved rounds
    print(f"[Suite B] Running n={n_b1} randomized interleaved rounds at B=1 (210 timed requests)...", flush=True)
    rng = random.Random(20261231)
    jsonl_b1_path = out_dir / "suite_b_b1_n30_per_request.jsonl"
    per_cell: Dict[str, List[Dict[str, Any]]] = {c: [] for c in cells_b1}
    with open(jsonl_b1_path, "w", encoding="utf-8") as jf:
        for r_idx in range(n_b1):
            order = list(cells_b1)
            rng.shuffle(order)
            for cname in order:
                rec = run_one_cell(cname, capture_logits=False)
                rec.pop("logits", None)
                row = {
                    "round_idx": r_idx, "request_idx": 0, "system": cname,
                    "tier": "HBM" if "hbm" in cname else ("DRAM" if "dram" in cname else "NVMe"),
                    "batch_size": 1, "tenant_id": 0, "prompt_tokens": prompt_tokens, "decode_tokens": 32,
                    "max_logit_diff": equiv_b1[cname]["max_logit_diff_32_steps"],
                    **rec,
                }
                per_cell[cname].append(row)
                jf.write(json.dumps(row) + "\n")

    summary_b1 = {
        cname: {
            "prep_total_ms": summarize([r["prep_total_ms"] for r in rows]),
            "prep_disk_ms": summarize([r["prep_disk_ms"] for r in rows]),
            "prep_h2d_ms": summarize([r["prep_h2d_ms"] for r in rows]),
            "prep_decode_ms": summarize([r["prep_decode_ms"] for r in rows]),
            "prefill_ms": summarize([r["prefill_ms"] for r in rows]),
            "ttft_ms": summarize([r["ttft_ms"] for r in rows]),
            "tpot_ms": summarize([r["tpot_ms"] for r in rows]),
            "e2e_ms": summarize([r["e2e_ms"] for r in rows]),
        }
        for cname, rows in per_cell.items()
    }
    paired_b1 = {
        "dram_dedup_vs_state_prep": paired_stats(
            [r["prep_total_ms"] for r in per_cell["dram_dedup_9m_bf16"]],
            [r["prep_total_ms"] for r in per_cell["dram_state_decode_352k"]],
        ),
        "dram_dedup_vs_state_ttft": paired_stats(
            [r["ttft_ms"] for r in per_cell["dram_dedup_9m_bf16"]],
            [r["ttft_ms"] for r in per_cell["dram_state_decode_352k"]],
        ),
        "dram_dedup_vs_full_ttft": paired_stats(
            [r["ttft_ms"] for r in per_cell["dram_dedup_9m_bf16"]],
            [r["ttft_ms"] for r in per_cell["dram_full_18m_bf16"]],
        ),
        "nvme_state_vs_dedup_prep": paired_stats(
            [r["prep_total_ms"] for r in per_cell["nvme_state_decode_352k"]],
            [r["prep_total_ms"] for r in per_cell["nvme_dedup_9m_bf16"]],
        ),
        "nvme_state_vs_dedup_ttft": paired_stats(
            [r["ttft_ms"] for r in per_cell["nvme_state_decode_352k"]],
            [r["ttft_ms"] for r in per_cell["nvme_dedup_9m_bf16"]],
        ),
        "nvme_state_vs_full_ttft": paired_stats(
            [r["ttft_ms"] for r in per_cell["nvme_state_decode_352k"]],
            [r["ttft_ms"] for r in per_cell["nvme_full_18m_bf16"]],
        ),
    }

    # Part 2: Batched multi-tenant adapter prep + real batched Qwen3-8B prefill at B=4 and B=16
    print(f"[Suite B] Running batched multi-tenant B in {{4, 16}} (n={n_batched} rounds each)...", flush=True)
    # Stage 16 distinct tenant blobs on NVMe & pinned DRAM
    nvme_s_paths, nvme_p_paths, nvme_f_paths = [], [], []
    s_lens, p_lens, f_lens = [], [], []
    pinned_s_list, pinned_p_list, pinned_f_list = [], [], []
    for u in range(16):
        sr = states_packed_cpu[u].numpy().tobytes()
        pr, _ = pack_lora_flat(lora_private_bf16_list[u], torch.bfloat16)
        fr, _ = pack_lora_flat(lora_combined_bf16_list[u], torch.bfloat16)
        sp, pp, fp = nvme_dir / f"bs_{u:02d}.bin", nvme_dir / f"bp_{u:02d}.bin", nvme_dir / f"bf_{u:02d}.bin"
        s_lens.append(write_page_aligned(sp, sr))
        p_lens.append(write_page_aligned(pp, pr))
        f_lens.append(write_page_aligned(fp, fr))
        nvme_s_paths.append(sp); nvme_p_paths.append(pp); nvme_f_paths.append(fp)
        pinned_s_list.append(states_packed_cpu[u].pin_memory())
        pinned_p_list.append({m: {k: v.pin_memory() for k, v in d.items()} for m, d in lora_private_bf16_list[u].items()})
        pinned_f_list.append({m: {k: v.pin_memory() for k, v in d.items()} for m, d in lora_combined_bf16_list[u].items()})

    batched_results: Dict[str, Any] = {}
    b_cells = ["dram_dedup_9m", "dram_full_18m", "dram_state_352k", "nvme_state_352k", "nvme_dedup_9m", "nvme_full_18m"]
    for B in (4, 16):
        b_input = input_ids.expand(B, -1).contiguous()
        n_qs_b = torch.ones(B, dtype=torch.long, device=device)
        b_data: Dict[str, Dict[str, List[float]]] = {c: {"prep_ms": [], "prefill_ms": [], "ttft_ms": []} for c in b_cells}
        # 2 warmup + n_batched randomized rounds
        for r_idx in range(-2, n_batched):
            order = list(b_cells)
            rng.shuffle(order)
            for cname in order:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if cname == "dram_state_352k":
                    s_batch = torch.cat([pinned_s_list[u].to(device) for u in range(B)], dim=0)
                    h_unp = unpack_state(s_batch, 36)
                    l_priv = compiler.head(h_unp.to(device=param.device, dtype=param.dtype))
                    comb = cast_lora(combine_lora(l_priv, n_qs_b, lora_bias=lora_bias_gpu), torch.bfloat16)
                    apply_lora(base_model, compiler.config.layer_indices, comb, n_qs_b)
                elif cname == "nvme_state_352k":
                    s_list = []
                    for u in range(B):
                        raw = read_odirect(nvme_s_paths[u], s_lens[u])
                        s_list.append(torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(states_packed_cpu[0].shape)))
                    s_batch = torch.cat(s_list, dim=0).to(device)
                    h_unp = unpack_state(s_batch, 36)
                    l_priv = compiler.head(h_unp.to(device=param.device, dtype=param.dtype))
                    comb = cast_lora(combine_lora(l_priv, n_qs_b, lora_bias=lora_bias_gpu), torch.bfloat16)
                    apply_lora(base_model, compiler.config.layer_indices, comb, n_qs_b)
                elif cname == "dram_dedup_9m":
                    p_a = torch.cat([pinned_p_list[u]["down_proj"]["A"].to(device) for u in range(B)], dim=0)
                    p_b = torch.cat([pinned_p_list[u]["down_proj"]["B"].to(device) for u in range(B)], dim=0)
                    comb = combine_lora({"down_proj": {"A": p_a, "B": p_b}}, n_qs_b, lora_bias=lora_bias_bf16)
                    apply_lora(base_model, compiler.config.layer_indices, comb, n_qs_b)
                elif cname == "nvme_dedup_9m":
                    as_l, bs_l = [], []
                    for u in range(B):
                        d_u = unpack_lora_flat(read_odirect(nvme_p_paths[u], p_lens[u]), priv0_meta)
                        as_l.append(d_u["down_proj"]["A"]); bs_l.append(d_u["down_proj"]["B"])
                    p_a = torch.cat(as_l, dim=0).to(device)
                    p_b = torch.cat(bs_l, dim=0).to(device)
                    comb = combine_lora({"down_proj": {"A": p_a, "B": p_b}}, n_qs_b, lora_bias=lora_bias_bf16)
                    apply_lora(base_model, compiler.config.layer_indices, comb, n_qs_b)
                elif cname == "dram_full_18m":
                    f_a = torch.cat([pinned_f_list[u]["down_proj"]["A"].to(device) for u in range(B)], dim=0)
                    f_b = torch.cat([pinned_f_list[u]["down_proj"]["B"].to(device) for u in range(B)], dim=0)
                    apply_lora(base_model, compiler.config.layer_indices, {"down_proj": {"A": f_a, "B": f_b}}, n_qs_b)
                elif cname == "nvme_full_18m":
                    as_l, bs_l = [], []
                    for u in range(B):
                        d_u = unpack_lora_flat(read_odirect(nvme_f_paths[u], f_lens[u]), full0_meta)
                        as_l.append(d_u["down_proj"]["A"]); bs_l.append(d_u["down_proj"]["B"])
                    f_a = torch.cat(as_l, dim=0).to(device)
                    f_b = torch.cat(bs_l, dim=0).to(device)
                    apply_lora(base_model, compiler.config.layer_indices, {"down_proj": {"A": f_a, "B": f_b}}, n_qs_b)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                _ = base_model(input_ids=b_input, use_cache=False)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                if r_idx >= 0:
                    p_ms = (t1 - t0) * 1000.0
                    f_ms = (t2 - t1) * 1000.0
                    b_data[cname]["prep_ms"].append(p_ms)
                    b_data[cname]["prefill_ms"].append(f_ms)
                    b_data[cname]["ttft_ms"].append(p_ms + f_ms)

        batched_results[f"B={B}"] = {
            "cells": {c: {m: summarize(v) for m, v in d.items()} for c, d in b_data.items()},
            "paired": {
                "dram_dedup_vs_state_ttft": paired_stats(b_data["dram_dedup_9m"]["ttft_ms"], b_data["dram_state_352k"]["ttft_ms"]),
                "nvme_state_vs_dedup_ttft": paired_stats(b_data["nvme_state_352k"]["ttft_ms"], b_data["nvme_dedup_9m"]["ttft_ms"]),
                "nvme_state_vs_full_ttft": paired_stats(b_data["nvme_state_352k"]["ttft_ms"], b_data["nvme_full_18m"]["ttft_ms"]),
            },
        }

    # Release HF models cleanly before launching vLLM 0.12.0 on the same H100!
    del compiler, base_model, writer, full0_hbm, lora_bias_gpu, lora_bias_bf16
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "prompt_tokens": prompt_tokens,
        "prompt_token_ids": prompt_token_ids_list,
        "ref_tokens_hf_memdelta": ref_tokens,
        "ref_text_hf_memdelta": ref_text,
        "compiler_sha256": compiler_sha,
        "writer_sha256": writer_sha,
        "equiv_b1_32_steps": equiv_b1,
        "b1_n30_summary": summary_b1,
        "b1_n30_paired": paired_b1,
        "batched_n15": batched_results,
        "peft_root": str(peft_root),
    }


def run_suite_a_vllm(stage_dir: Path, out_dir: Path, suite_b_info: Dict[str, Any], n_reps: int = 10) -> Dict[str, Any]:
    """Run apples-to-apples production vLLM 0.12.0 Multi-LoRA on IDENTICAL Qwen3-8B + 64 MemDelta PEFT LoRAs."""
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    base_dir = str(stage_dir / "assets" / "qwen3-8b")
    peft_root = Path(suite_b_info["peft_root"])
    prompt_ids = suite_b_info["prompt_token_ids"]
    ref_tokens_hf = suite_b_info["ref_tokens_hf_memdelta"]

    print(f"[Suite A] Initializing real production vLLM {vllm.__version__} on official {base_dir}...", flush=True)
    llm = LLM(
        model=base_dir,
        dtype="bfloat16",
        enable_lora=True,
        max_loras=16,           # Equal 288 MiB HBM adapter budget (16 x 18 MiB)
        max_cpu_loras=64,       # All 64 MemDelta adapters in host DRAM
        max_lora_rank=16,
        max_model_len=2048,
        gpu_memory_utilization=0.75,
        enable_prefix_caching=False,
        enforce_eager=False,
    )
    sp_greedy = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    # 1. Exact Greedy 32-Token Equivalence Check (vLLM 0.12.0 Multi-LoRA vs HF Qwen3-8B + MemDelta apply_lora)
    print("[Suite A] Verifying greedy 32-token equivalence on identical MemDelta adapter #0...", flush=True)
    req0 = LoRARequest("memdelta_u000", 1, str(peft_root / "lora_000"))
    out_vllm_0 = llm.generate([TokensPrompt(prompt_token_ids=prompt_ids)], sp_greedy, lora_request=[req0], use_tqdm=False)[0]
    vllm_tokens_0 = list(out_vllm_0.outputs[0].token_ids)
    vllm_text_0 = out_vllm_0.outputs[0].text
    matched_prefix = 0
    for a, b in zip(ref_tokens_hf, vllm_tokens_0):
        if a == b:
            matched_prefix += 1
        else:
            break
    exact_token_matches = sum(1 for a, b in zip(ref_tokens_hf, vllm_tokens_0) if a == b)
    equiv_vllm = {
        "hf_memdelta_tokens": ref_tokens_hf,
        "vllm_multilora_tokens": vllm_tokens_0,
        "hf_text": suite_b_info["ref_text_hf_memdelta"],
        "vllm_text": vllm_text_0,
        "exact_position_matches": exact_token_matches,
        "matched_prefix_tokens": matched_prefix,
        "total_tokens": len(ref_tokens_hf),
        "exact_32_match": bool(ref_tokens_hf == vllm_tokens_0),
    }
    print("[Suite A] vLLM vs HF-MemDelta Equivalence:", json.dumps({k: v for k, v in equiv_vllm.items() if "tokens" not in k}), flush=True)

    # Prewarm 16 HBM adapters (0..15) and measure COLD NVMe safetensors load for unseen adapters (16..31)
    for u in range(16):
        lr = LoRARequest(f"memdelta_u{u:03d}", u + 1, str(peft_root / f"lora_{u:03d}"))
        llm.generate([TokensPrompt(prompt_token_ids=prompt_ids)], sp_ttft, lora_request=[lr], use_tqdm=False)

    # 2. Cold NVMe Disk Load at B=1 (16 unseen MemDelta PEFT adapters 16..31, page-cache dropped)
    cold_b1_ttft_ms: List[float] = []
    cold_b1_e2e_ms: List[float] = []
    for u in range(16, 32):
        st_file = peft_root / f"lora_{u:03d}" / "adapter_model.safetensors"
        drop_page_cache(st_file)
        lr = LoRARequest(f"memdelta_u{u:03d}", u + 1, str(peft_root / f"lora_{u:03d}"))
        t0 = time.perf_counter()
        llm.generate([TokensPrompt(prompt_token_ids=prompt_ids)], sp_ttft, lora_request=[lr], use_tqdm=False)
        t1 = time.perf_counter()
        cold_b1_ttft_ms.append((t1 - t0) * 1000.0)

    # Warm all 64 into CPU cache for DRAM churn tests
    for u in range(32, 64):
        lr = LoRARequest(f"memdelta_u{u:03d}", u + 1, str(peft_root / f"lora_{u:03d}"))
        llm.generate([TokensPrompt(prompt_token_ids=prompt_ids)], sp_ttft, lora_request=[lr], use_tqdm=False)

    # 3. Warm HBM Hit (<=16 LoRAs) vs DRAM CPU-Swap Churn (64 LoRAs > max_loras=16) at B in {1, 4, 16}
    rng = random.Random(20261231)
    vllm_benchmarks: Dict[str, Any] = {}
    for B in (1, 4, 16):
        hit_e2e_ms, hit_ttft_ms = [], []
        churn_e2e_ms, churn_ttft_ms = [], []
        for rep in range(n_reps):
            # HBM Hit batch: adapters 0..B-1 (all within max_loras=16)
            hit_reqs = [LoRARequest(f"memdelta_u{u:03d}", u + 1, str(peft_root / f"lora_{u:03d}")) for u in range(B)]
            # Re-pin 0..15 if needed on rep 0
            if rep == 0:
                for u in range(16):
                    llm.generate([TokensPrompt(prompt_token_ids=prompt_ids)], sp_ttft,
                                 lora_request=[LoRARequest(f"memdelta_u{u:03d}", u + 1, str(peft_root / f"lora_{u:03d}"))],
                                 use_tqdm=False)
            prompts_b = [TokensPrompt(prompt_token_ids=prompt_ids) for _ in range(B)]
            t0 = time.perf_counter()
            llm.generate(prompts_b, sp_ttft, lora_request=hit_reqs, use_tqdm=False)
            t1 = time.perf_counter()
            llm.generate(prompts_b, sp_greedy, lora_request=hit_reqs, use_tqdm=False)
            t2 = time.perf_counter()
            hit_ttft_ms.append((t1 - t0) * 1000.0)
            hit_e2e_ms.append((t2 - t1) * 1000.0)

            # DRAM CPU-Swap Churn batch: distinct adapters cycling across 0..63 so every batch forces CPU->HBM swaps
            base_u = ((rep * max(B, 16)) % 48) + 16
            churn_uids = [(base_u + k) % 64 for k in range(B)]
            churn_reqs = [LoRARequest(f"memdelta_u{u:03d}", u + 1, str(peft_root / f"lora_{u:03d}")) for u in churn_uids]
            t0 = time.perf_counter()
            llm.generate(prompts_b, sp_ttft, lora_request=churn_reqs, use_tqdm=False)
            t1 = time.perf_counter()
            # Force another distinct slice for 32-tok E2E churn
            base_u2 = (base_u + 16) % 64
            churn_uids2 = [(base_u2 + k) % 64 for k in range(B)]
            churn_reqs2 = [LoRARequest(f"memdelta_u{u:03d}", u + 1, str(peft_root / f"lora_{u:03d}")) for u in churn_uids2]
            t2 = time.perf_counter()
            llm.generate(prompts_b, sp_greedy, lora_request=churn_reqs2, use_tqdm=False)
            t3 = time.perf_counter()
            churn_ttft_ms.append((t1 - t0) * 1000.0)
            churn_e2e_ms.append((t3 - t2) * 1000.0)

        vllm_benchmarks[f"B={B}"] = {
            "hbm_hit_16loras": {
                "ttft_batch_ms": summarize(hit_ttft_ms),
                "e2e_32tok_batch_ms": summarize(hit_e2e_ms),
                "req_per_sec": round((B * 1000.0) / statistics.mean(hit_e2e_ms), 3),
                "raw_ttft_ms": [round(x, 3) for x in hit_ttft_ms],
                "raw_e2e_ms": [round(x, 3) for x in hit_e2e_ms],
            },
            "dram_churn_64loras": {
                "ttft_batch_ms": summarize(churn_ttft_ms),
                "e2e_32tok_batch_ms": summarize(churn_e2e_ms),
                "req_per_sec": round((B * 1000.0) / statistics.mean(churn_e2e_ms), 3),
                "raw_ttft_ms": [round(x, 3) for x in churn_ttft_ms],
                "raw_e2e_ms": [round(x, 3) for x in churn_e2e_ms],
            },
        }

    # 4. Cold NVMe Disk Load at B=16 (16 brand-new copied PEFT adapters 64..79 with page cache dropped)
    cold_b16_ttft_ms: List[float] = []
    for rep in range(3):
        cold_reqs = []
        for k in range(16):
            cid = 100 + rep * 16 + k
            cdir = peft_root / f"cold_{cid:03d}"
            if not cdir.exists():
                shutil.copytree(peft_root / f"lora_{k:03d}", cdir)
            drop_page_cache(cdir / "adapter_model.safetensors")
            cold_reqs.append(LoRARequest(f"cold_u{cid:03d}", cid + 1, str(cdir)))
        prompts_16 = [TokensPrompt(prompt_token_ids=prompt_ids) for _ in range(16)]
        t0 = time.perf_counter()
        llm.generate(prompts_16, sp_ttft, lora_request=cold_reqs, use_tqdm=False)
        t1 = time.perf_counter()
        cold_b16_ttft_ms.append((t1 - t0) * 1000.0)

    return {
        "engine_label": f"vLLM {vllm.__version__} Multi-LoRA (NOT S-LoRA)",
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "max_loras": 16,
        "max_cpu_loras": 64,
        "equal_hbm_budget_mib": 288.0,
        "equivalence_vs_hf_memdelta": equiv_vllm,
        "cold_nvme_disk_b1_16_adapters_ttft_ms": {
            **summarize(cold_b1_ttft_ms),
            "raw_ms": [round(x, 3) for x in cold_b1_ttft_ms],
        },
        "cold_nvme_disk_b16_3_reps_ttft_ms": {
            **summarize(cold_b16_ttft_ms),
            "raw_ms": [round(x, 3) for x in cold_b16_ttft_ms],
        },
        "warm_vs_churn_by_batch": vllm_benchmarks,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", type=Path, default=Path("/tmp/r5_m12"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/r5_out"))
    ap.add_argument("--n-b1", type=int, default=30)
    ap.add_argument("--n-batched", type=int, default=15)
    ap.add_argument("--n-vllm-reps", type=int, default=10)
    args = ap.parse_args()

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"=== ROUND 5 REAL H100 SUITE | GPU: {gpu_name} ({gpu_mem} GiB) | PyTorch {torch.__version__} ===", flush=True)

    suite_b = run_suite_b_and_export(args.stage_dir, args.out_dir, n_b1=args.n_b1, n_batched=args.n_batched, n_peft=64)
    suite_a = run_suite_a_vllm(args.stage_dir, args.out_dir, suite_b, n_reps=args.n_vllm_reps)

    final_report = {
        "experiment": "r5_h100_production_ab_and_same_tier_n30",
        "hardware": {"gpu_name": gpu_name, "gpu_memory_gib": gpu_mem, "torch_version": torch.__version__, "cuda_version": torch.version.cuda},
        "script_sha256": sha256_file(Path(__file__)),
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "suite_b_same_tier_n30_and_batched": {k: v for k, v in suite_b.items() if k != "peft_root"},
        "suite_a_vllm_multilora_ab": suite_a,
    }
    out_json = args.out_dir / "r5_h100_results.json"
    out_json.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ROUND 5 COMPLETE in {final_report['total_wall_sec']:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
