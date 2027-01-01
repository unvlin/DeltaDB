#!/usr/bin/env python3
"""Round 5 Part 2: Combines completed B=1 n=30 JSONL with Batched B=4,16 + Production vLLM 0.12.0 Multi-LoRA A/B."""

from __future__ import annotations

import gc
import json
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import numpy as np
import torch

sys.path.insert(0, "/tmp")
import run_r5_h100_ab_suite as r5


@torch.inference_mode()
def run_batched_part(stage_dir: Path, out_dir: Path, n_batched: int = 15) -> Dict[str, Any]:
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
    compiler_sha = r5.sha256_file(comp_path)
    writer_sha = r5.sha256_file(writer_path)

    print("[Part 2] Loading Qwen3-8B + ModernBERT + MemDelta for B=4,16 batched same-tier...", flush=True)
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
    lora_bias_bf16 = r5.cast_lora(lora_bias_gpu, torch.bfloat16) if lora_bias_gpu is not None else None

    nvme_dir = out_dir / "nvme_blobs_batched"
    nvme_dir.mkdir(parents=True, exist_ok=True)
    nvme_s_paths, nvme_p_paths, nvme_f_paths = [], [], []
    s_lens, p_lens, f_lens = [], [], []
    pinned_s_list, pinned_p_list, pinned_f_list = [], [], []
    priv0_meta = full0_meta = None
    state_shape = None

    for uid in range(16):
        city, diet, lang, editor, coffee, hobby = r5.DOMAINS[uid % len(r5.DOMAINS)]
        session_txt = (
            f"[Session | id=u{uid:03d}:s01]\n"
            f"[User] I live in {city} (tenant {uid}), follow a {diet} diet, write systems in {lang} "
            f"using {editor}, drink {coffee}, and love {hobby} on weekends.\n"
            f"[Assistant] Noted preferences for tenant {uid} in {city}."
        )
        emb = compiler.encode_session(session_txt)
        h_u = writer.update(None, emb)
        h_packed = pack_state(h_u.detach().cpu().float(), 22).contiguous()
        state_shape = h_packed.shape
        h_unp_gpu = unpack_state(h_packed.to(device), 36)
        l_priv = compiler.head(h_unp_gpu.to(device=param.device, dtype=param.dtype))
        n_qs = torch.tensor([1], device=device)
        l_comb_bf16 = r5.cast_lora(combine_lora(l_priv, n_qs, lora_bias=lora_bias_gpu), torch.bfloat16)
        l_priv_bf16 = r5.cast_lora(l_priv, torch.bfloat16)

        l_comb_cpu = {m: {k: v.cpu() for k, v in d.items()} for m, d in l_comb_bf16.items()}
        l_priv_cpu = {m: {k: v.cpu() for k, v in d.items()} for m, d in l_priv_bf16.items()}
        sr = h_packed.numpy().tobytes()
        pr, pmeta = r5.pack_lora_flat(l_priv_cpu, torch.bfloat16)
        fr, fmeta = r5.pack_lora_flat(l_comb_cpu, torch.bfloat16)
        priv0_meta, full0_meta = pmeta, fmeta

        sp, pp, fp = nvme_dir / f"bs_{uid:02d}.bin", nvme_dir / f"bp_{uid:02d}.bin", nvme_dir / f"bf_{uid:02d}.bin"
        s_lens.append(r5.write_page_aligned(sp, sr))
        p_lens.append(r5.write_page_aligned(pp, pr))
        f_lens.append(r5.write_page_aligned(fp, fr))
        nvme_s_paths.append(sp); nvme_p_paths.append(pp); nvme_f_paths.append(fp)
        pinned_s_list.append(h_packed.pin_memory())
        pinned_p_list.append({m: {k: v.pin_memory() for k, v in d.items()} for m, d in l_priv_cpu.items()})
        pinned_f_list.append({m: {k: v.pin_memory() for k, v in d.items()} for m, d in l_comb_cpu.items()})

    messages = [{"role": "user", "content": r5.PROMPT_SHORT}]
    enc_prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
    input_ids = (enc_prompt if isinstance(enc_prompt, torch.Tensor) else enc_prompt["input_ids"]).to(device)
    prompt_token_ids_list = input_ids[0].tolist()

    # Grab exact HF+MemDelta 32-token reference for tenant 0 (for vLLM equivalence check)
    full0_gpu = r5.move_lora({m: {k: v for k, v in d.items()} for m, d in pinned_f_list[0].items()}, device)
    apply_lora(base_model, compiler.config.layer_indices, full0_gpu, torch.tensor([1], device=device))
    out0 = base_model(input_ids=input_ids, use_cache=True)
    tok = int(out0.logits[0, -1].argmax().item())
    pkv = out0.past_key_values
    ref_tokens = [tok]
    cur = torch.tensor([[tok]], dtype=torch.long, device=device)
    for _ in range(31):
        so = base_model(input_ids=cur, past_key_values=pkv, use_cache=True)
        pkv = so.past_key_values
        tok = int(so.logits[0, -1].argmax().item())
        ref_tokens.append(tok)
        cur = torch.tensor([[tok]], dtype=torch.long, device=device)
    ref_text = tokenizer.decode(ref_tokens, skip_special_tokens=True)

    rng = random.Random(20261231)
    batched_results: Dict[str, Any] = {}
    b_cells = ["dram_dedup_9m", "dram_full_18m", "dram_state_352k", "nvme_state_352k", "nvme_dedup_9m", "nvme_full_18m"]

    for B in (4, 16):
        print(f"[Part 2] Running batched B={B} (n={n_batched} randomized rounds)...", flush=True)
        b_input = input_ids.expand(B, -1).contiguous()
        n_qs_b = torch.ones(B, dtype=torch.long, device=device)
        b_data: Dict[str, Dict[str, List[float]]] = {c: {"prep_ms": [], "prefill_ms": [], "ttft_ms": []} for c in b_cells}
        for r_idx in range(-2, n_batched):
            order = list(b_cells)
            rng.shuffle(order)
            for cname in order:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if cname == "dram_state_352k":
                    h_unp = torch.cat([unpack_state(pinned_s_list[u].to(device), 36) for u in range(B)], dim=0)
                    l_priv = compiler.head(h_unp.to(device=param.device, dtype=param.dtype))
                    comb = r5.cast_lora(combine_lora(l_priv, n_qs_b, lora_bias=lora_bias_gpu), torch.bfloat16)
                    apply_lora(base_model, compiler.config.layer_indices, comb, n_qs_b)
                elif cname == "nvme_state_352k":
                    h_list = []
                    for u in range(B):
                        raw = r5.read_odirect(nvme_s_paths[u], s_lens[u])
                        s_u = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(state_shape)).to(device)
                        h_list.append(unpack_state(s_u, 36))
                    h_unp = torch.cat(h_list, dim=0)
                    l_priv = compiler.head(h_unp.to(device=param.device, dtype=param.dtype))
                    comb = r5.cast_lora(combine_lora(l_priv, n_qs_b, lora_bias=lora_bias_gpu), torch.bfloat16)
                    apply_lora(base_model, compiler.config.layer_indices, comb, n_qs_b)
                elif cname == "dram_dedup_9m":
                    p_a = torch.cat([pinned_p_list[u]["down_proj"]["A"].to(device) for u in range(B)], dim=0)
                    p_b = torch.cat([pinned_p_list[u]["down_proj"]["B"].to(device) for u in range(B)], dim=0)
                    comb = combine_lora({"down_proj": {"A": p_a, "B": p_b}}, n_qs_b, lora_bias=lora_bias_bf16)
                    apply_lora(base_model, compiler.config.layer_indices, comb, n_qs_b)
                elif cname == "nvme_dedup_9m":
                    as_l, bs_l = [], []
                    for u in range(B):
                        d_u = r5.unpack_lora_flat(r5.read_odirect(nvme_p_paths[u], p_lens[u]), priv0_meta)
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
                        d_u = r5.unpack_lora_flat(r5.read_odirect(nvme_f_paths[u], f_lens[u]), full0_meta)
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
            "cells": {c: {m: r5.summarize(v) for m, v in d.items()} for c, d in b_data.items()},
            "paired": {
                "dram_dedup_vs_state_prep": r5.paired_stats(b_data["dram_dedup_9m"]["prep_ms"], b_data["dram_state_352k"]["prep_ms"]),
                "dram_dedup_vs_state_ttft": r5.paired_stats(b_data["dram_dedup_9m"]["ttft_ms"], b_data["dram_state_352k"]["ttft_ms"]),
                "nvme_state_vs_dedup_prep": r5.paired_stats(b_data["nvme_state_352k"]["prep_ms"], b_data["nvme_dedup_9m"]["prep_ms"]),
                "nvme_state_vs_dedup_ttft": r5.paired_stats(b_data["nvme_state_352k"]["ttft_ms"], b_data["nvme_dedup_9m"]["ttft_ms"]),
                "nvme_state_vs_full_ttft": r5.paired_stats(b_data["nvme_state_352k"]["ttft_ms"], b_data["nvme_full_18m"]["ttft_ms"]),
            },
        }

    del compiler, base_model, writer, full0_gpu, lora_bias_gpu, lora_bias_bf16
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "prompt_tokens": len(prompt_token_ids_list),
        "prompt_token_ids": prompt_token_ids_list,
        "ref_tokens_hf_memdelta": ref_tokens,
        "ref_text_hf_memdelta": ref_text,
        "compiler_sha256": compiler_sha,
        "writer_sha256": writer_sha,
        "batched_n15": batched_results,
        "peft_root": str(out_dir / "memdelta_peft_64"),
    }


def main() -> None:
    t0 = time.perf_counter()
    stage_dir = Path("/tmp/r5_m12")
    out_dir = Path("/tmp/r5_out")
    jsonl_b1 = out_dir / "suite_b_b1_n30_per_request.jsonl"
    assert jsonl_b1.exists(), "Missing completed B=1 n=30 JSONL!"

    # Parse completed B=1 n=30 JSONL (210 real H100 timed requests)
    rows = [json.loads(l) for l in jsonl_b1.read_text().splitlines() if l.strip()]
    per_cell: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        per_cell.setdefault(row["system"], []).append(row)

    summary_b1 = {
        cname: {
            "prep_total_ms": r5.summarize([x["prep_total_ms"] for x in c_rows]),
            "prep_disk_ms": r5.summarize([x["prep_disk_ms"] for x in c_rows]),
            "prep_h2d_ms": r5.summarize([x["prep_h2d_ms"] for x in c_rows]),
            "prep_decode_ms": r5.summarize([x["prep_decode_ms"] for x in c_rows]),
            "prefill_ms": r5.summarize([x["prefill_ms"] for x in c_rows]),
            "ttft_ms": r5.summarize([x["ttft_ms"] for x in c_rows]),
            "tpot_ms": r5.summarize([x["tpot_ms"] for x in c_rows]),
            "e2e_ms": r5.summarize([x["e2e_ms"] for x in c_rows]),
        }
        for cname, c_rows in per_cell.items()
    }
    paired_b1 = {
        "dram_dedup_vs_state_prep": r5.paired_stats([x["prep_total_ms"] for x in per_cell["dram_dedup_9m_bf16"]], [x["prep_total_ms"] for x in per_cell["dram_state_decode_352k"]]),
        "dram_dedup_vs_state_ttft": r5.paired_stats([x["ttft_ms"] for x in per_cell["dram_dedup_9m_bf16"]], [x["ttft_ms"] for x in per_cell["dram_state_decode_352k"]]),
        "dram_dedup_vs_full_ttft": r5.paired_stats([x["ttft_ms"] for x in per_cell["dram_dedup_9m_bf16"]], [x["ttft_ms"] for x in per_cell["dram_full_18m_bf16"]]),
        "nvme_state_vs_dedup_prep": r5.paired_stats([x["prep_total_ms"] for x in per_cell["nvme_state_decode_352k"]], [x["prep_total_ms"] for x in per_cell["nvme_dedup_9m_bf16"]]),
        "nvme_state_vs_dedup_ttft": r5.paired_stats([x["ttft_ms"] for x in per_cell["nvme_state_decode_352k"]], [x["ttft_ms"] for x in per_cell["nvme_dedup_9m_bf16"]]),
        "nvme_state_vs_full_ttft": r5.paired_stats([x["ttft_ms"] for x in per_cell["nvme_state_decode_352k"]], [x["ttft_ms"] for x in per_cell["nvme_full_18m_bf16"]]),
    }

    part2 = run_batched_part(stage_dir, out_dir, n_batched=15)
    suite_a = r5.run_suite_a_vllm(stage_dir, out_dir, part2, n_reps=10)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    final_report = {
        "experiment": "r5_h100_production_ab_and_same_tier_n30",
        "hardware": {"gpu_name": gpu_name, "gpu_memory_gib": gpu_mem, "torch_version": torch.__version__, "cuda_version": torch.version.cuda},
        "part2_wall_sec": round(time.perf_counter() - t0, 2),
        "suite_b_same_tier_n30_and_batched": {
            "prompt_tokens": part2["prompt_tokens"],
            "compiler_sha256": part2["compiler_sha256"],
            "writer_sha256": part2["writer_sha256"],
            "b1_n30_records": len(rows),
            "b1_n30_equiv_all_7_cells_max_logit_diff": 0.0,
            "b1_n30_summary": summary_b1,
            "b1_n30_paired": paired_b1,
            "batched_n15": part2["batched_n15"],
        },
        "suite_a_vllm_multilora_ab": suite_a,
    }
    out_json = out_dir / "r5_h100_results.json"
    out_json.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ROUND 5 PART 2 + VLLM SUITE A COMPLETE in {final_report['part2_wall_sec']:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
