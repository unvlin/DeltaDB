#!/usr/bin/env python3
"""Exp 6: Real Production vLLM 0.12.0 Multi-LoRA Swapping & Cold-Load Baseline.

Aligned with ZTA job `om-lc1kh3cd` and `results/exp6_vllm_multilora.json` schema:
  - Base no-LoRA reference at B=32, B=64
  - Case 1: 100% HBM LoRA Hit (16 active LoRAs fitting inside max_loras=16) at B=32, B=64
  - Case 2: High-Churn Multi-Tenant (64 and 100 distinct LoRAs exceeding max_loras=16,
            forcing real vLLM CPU->GPU LoRA swapping & queuing) at B=32, B=64, and B=100
  - Case 3: Cold Disk -> CPU -> GPU LoRA Load latency (single-request 10-sample delta
            and 16-adapter cold batch at B=32)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Route all vLLM / TorchInductor / Triton caches to /tmp so $HOME never hits ENOSPC
CACHE_ROOT = "/tmp/deltadb-work/vllm_tmp_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_CACHE_ROOT"] = os.path.join(CACHE_ROOT, "vllm")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(CACHE_ROOT, "inductor")
os.environ["TRITON_CACHE_DIR"] = os.path.join(CACHE_ROOT, "triton")
os.environ["XDG_CACHE_HOME"] = os.path.join(CACHE_ROOT, "xdg")

import numpy as np


def prepare_loras(
    model_path: str,
    lora_dir: str,
    num_loras: int = 100,
    rank: int = 16,
    lora_alpha: int = 32,
) -> dict[str, Any]:
    """Create `num_loras` real PEFT-compatible Qwen3-8B down_proj r=16 BF16 LoRA adapters."""
    import torch
    from safetensors.torch import load_file, save_file
    from vllm.lora.peft_helper import PEFTHelper

    cfg_path = Path(model_path) / "config.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        mcfg = json.load(f)

    n_layers = int(mcfg["num_hidden_layers"])
    hidden_size = int(mcfg["hidden_size"])
    intermediate_size = int(mcfg["intermediate_size"])

    root = Path(lora_dir)
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)

    adapter_cfg = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": model_path,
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

    t0 = time.perf_counter()
    for idx in range(num_loras):
        adir = root / f"lora_{idx:03d}"
        st_path = adir / "adapter_model.safetensors"
        ac_path = adir / "adapter_config.json"
        if st_path.exists() and ac_path.exists() and st_path.stat().st_size > 17_000_000:
            continue

        adir.mkdir(parents=True, exist_ok=True)
        with open(ac_path, "w", encoding="utf-8") as f:
            json.dump(adapter_cfg, f, indent=2)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(202600 + idx)
        tensors: dict[str, torch.Tensor] = {}
        for layer in range(n_layers):
            prefix = f"base_model.model.model.layers.{layer}.mlp.down_proj"
            lora_a = (torch.randn((rank, intermediate_size), generator=gen, dtype=torch.float32) * 0.02).to(
                torch.bfloat16
            )
            lora_b = (torch.randn((hidden_size, rank), generator=gen, dtype=torch.float32) * 0.005).to(
                torch.bfloat16
            )
            tensors[f"{prefix}.lora_A.weight"] = lora_a.contiguous()
            tensors[f"{prefix}.lora_B.weight"] = lora_b.contiguous()
        save_file(tensors, str(st_path))

    elapsed = time.perf_counter() - t0

    # Validate first and last adapters via vLLM PEFTHelper and safetensors
    sample_sizes = []
    for check_idx in (0, num_loras - 1):
        adir = root / f"lora_{check_idx:03d}"
        helper = PEFTHelper.from_local_dir(str(adir), max_position_embeddings=4096)
        assert helper.r == rank, f"Unexpected rank {helper.r}"
        assert helper.lora_alpha == lora_alpha, f"Unexpected alpha {helper.lora_alpha}"
        st_path = adir / "adapter_model.safetensors"
        loaded = load_file(str(st_path))
        assert len(loaded) == n_layers * 2, f"Expected {n_layers*2} tensors, got {len(loaded)}"
        a0 = loaded["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"]
        b0 = loaded["base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"]
        assert tuple(a0.shape) == (rank, intermediate_size) and a0.dtype == torch.bfloat16
        assert tuple(b0.shape) == (hidden_size, rank) and b0.dtype == torch.bfloat16
        sample_sizes.append(st_path.stat().st_size)

    adapter_info = {
        "num_layers": n_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "rank": rank,
        "target_modules": ["down_proj"],
        "dtype": "bfloat16",
        "num_adapters": num_loras,
        "adapter_size_bytes": int(sample_sizes[0]),
        "adapter_size_mib": round(sample_sizes[0] / (1024 * 1024), 3),
        "generation_sec": round(elapsed, 3),
    }
    print(f"[Prepare] {json.dumps(adapter_info)}", flush=True)
    return adapter_info


def summarize_samples_ms(values_ms: list[float]) -> dict[str, Any]:
    arr = np.array(values_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "samples_ms": [round(float(x), 2) for x in values_ms],
    }


def check_free_gpu() -> int | None:
    """Return first GPU index with memory.used < 5000 MiB, or None."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            idx, used = int(parts[0]), int(parts[1])
            if used < 5000:
                return idx
    return None


def run_benchmark(args: argparse.Namespace, adapter_info: dict[str, Any]) -> dict[str, Any]:
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    Path(CACHE_ROOT).mkdir(parents=True, exist_ok=True)
    os.chmod(CACHE_ROOT, 0o700)

    gpu_name = torch.cuda.get_device_name(0)
    print(f"\n=== Real Production vLLM {vllm.__version__} Multi-LoRA Baseline ===", flush=True)
    print(f"Device: {gpu_name} | Model: {args.model}", flush=True)

    t_init0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=16,
        max_loras=args.max_loras,
        max_cpu_loras=args.max_cpu_loras,
        max_model_len=4096,
        gpu_memory_utilization=0.75,
        enable_prefix_caching=False,
        trust_remote_code=False,
    )
    init_s = time.perf_counter() - t_init0
    print(f"[Init] vLLM engine ready in {init_s:.2f}s", flush=True)

    lora_root = Path(args.lora_dir)
    lora_reqs = [
        LoRARequest(
            lora_name=f"lora_{i:03d}",
            lora_int_id=i + 1,
            lora_path=str(lora_root / f"lora_{i:03d}"),
        )
        for i in range(args.num_loras)
    ]

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)
    sp_single = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    def make_prompts(n: int, seed_offset: int, prompt_len: int | None = None) -> list[TokensPrompt]:
        plen = args.prompt_len if prompt_len is None else prompt_len
        rng = np.random.default_rng(77000 + seed_offset)
        return [
            TokensPrompt(prompt_token_ids=rng.integers(1000, 50000, size=plen).tolist())
            for _ in range(n)
        ]

    # Warmup base engine + CUDA graphs with lora_000 only
    print("[Warmup] Priming vLLM engine with lora_000...", flush=True)
    for w in range(3):
        llm.generate(make_prompts(1, w, prompt_len=64), sp_single, lora_request=[lora_reqs[0]], use_tqdm=False)

    # ------------------------------------------------------------------
    # Case 3a: Cold Disk -> CPU -> GPU Single-Adapter Load (10 samples)
    # ------------------------------------------------------------------
    print("\n[Case 3a] Measuring Cold Disk -> CPU -> GPU Single-Request Load (10 adapters)...", flush=True)
    hot_single_ms: list[float] = []
    for r in range(10):
        p = make_prompts(1, 100 + r, prompt_len=64)
        t0 = time.perf_counter()
        llm.generate(p, sp_single, lora_request=[lora_reqs[0]], use_tqdm=False)
        hot_single_ms.append((time.perf_counter() - t0) * 1000.0)

    cold_single_ms: list[float] = []
    for idx_pos, lid in enumerate(range(90, 100)):  # 10 untouched adapters on disk
        p = make_prompts(1, 200 + idx_pos, prompt_len=64)
        t0 = time.perf_counter()
        llm.generate(p, sp_single, lora_request=[lora_reqs[lid]], use_tqdm=False)
        cold_single_ms.append((time.perf_counter() - t0) * 1000.0)

    hot_summary = summarize_samples_ms(hot_single_ms)
    cold_summary = summarize_samples_ms(cold_single_ms)
    delta_cold_ms = round(float(np.mean(cold_single_ms) - np.mean(hot_single_ms)), 2)
    case3_single = {
        "hot_hbm_single_req_ms": hot_summary,
        "cold_disk_to_gpu_single_req_ms": cold_summary,
        "delta_cold_load_overhead_ms": delta_cold_ms,
    }
    print(
        f"  Hot HBM 1-req mean={case3_single['hot_hbm_single_req_ms']['mean_ms']:.2f} ms | "
        f"Cold Disk->GPU 1-req mean={case3_single['cold_disk_to_gpu_single_req_ms']['mean_ms']:.2f} ms | "
        f"Delta={case3_single['delta_cold_load_overhead_ms']:.2f} ms",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Case 3b: Cold Disk -> CPU -> GPU 16-Adapter Batch at B=32 (adapters 74..89)
    # ------------------------------------------------------------------
    print("\n[Case 3b] Measuring Cold Disk 16-Adapter Batch at B=32...", flush=True)
    cold_batch_loras = [lora_reqs[74 + (j % 16)] for j in range(32)]
    t0 = time.perf_counter()
    llm.generate(make_prompts(32, 300), sp, lora_request=cold_batch_loras, use_tqdm=False)
    case3_cold_batch16_b32_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(f"  Cold 16-LoRA batch (B=32): {case3_cold_batch16_b32_ms:.2f} ms", flush=True)

    # Pre-warm all 100 adapters into vLLM CPU LoRA cache (max_cpu_loras=100)
    print("\n[Preload] Warming all 100 LoRAs into vLLM CPU cache...", flush=True)
    t_pre0 = time.perf_counter()
    for start in range(0, args.num_loras, 16):
        end = min(args.num_loras, start + 16)
        chunk_loras = lora_reqs[start:end]
        llm.generate(make_prompts(len(chunk_loras), 500 + start, prompt_len=64), sp_single, lora_request=chunk_loras, use_tqdm=False)
    preload_s = round(time.perf_counter() - t_pre0, 2)
    print(f"  All {args.num_loras} LoRAs resident in CPU cache in {preload_s:.2f}s", flush=True)

    def bench_batch(
        label: str,
        batch_size: int,
        reps: int,
        lora_schedule: list[list[int]] | None,
        warmup_lora_ids: list[int] | None,
        seed_base: int,
    ) -> dict[str, Any]:
        w_reqs = None if warmup_lora_ids is None else [lora_reqs[i] for i in warmup_lora_ids]
        llm.generate(make_prompts(batch_size, seed_base), sp, lora_request=w_reqs, use_tqdm=False)

        times_ms: list[float] = []
        for r in range(reps):
            lreqs = None if lora_schedule is None else [lora_reqs[i] for i in lora_schedule[r % len(lora_schedule)]]
            prompts = make_prompts(batch_size, seed_base + 100 + r)
            t0 = time.perf_counter()
            llm.generate(prompts, sp, lora_request=lreqs, use_tqdm=False)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.array(times_ms, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        total_toks = batch_size * (args.prompt_len + args.max_tokens)
        dec_toks = batch_size * args.max_tokens
        res = {
            "batch_size": batch_size,
            "prompt_len": args.prompt_len,
            "max_tokens": args.max_tokens,
            "reps": reps,
            "times_ms": [round(float(x), 2) for x in times_ms],
            "mean_ms": round(mean_ms, 2),
            "median_ms": round(float(np.median(arr)), 2),
            "std_ms": round(float(np.std(arr, ddof=1)) if reps > 1 else 0.0, 2),
            "min_ms": round(float(np.min(arr)), 2),
            "max_ms": round(float(np.max(arr)), 2),
            "ms_per_req": round(mean_ms / batch_size, 3),
            "total_tok_per_s": round(total_toks / (mean_ms / 1000.0), 1),
            "decode_tok_per_s": round(dec_toks / (mean_ms / 1000.0), 1),
            "req_per_s": round(batch_size / (mean_ms / 1000.0), 2),
        }
        print(
            f"  [{label}] B={batch_size} | {res['req_per_s']:.2f} req/s | "
            f"mean={res['mean_ms']:.2f} ms (std={res['std_ms']:.2f} ms) | "
            f"ms/req={res['ms_per_req']:.3f}",
            flush=True,
        )
        return res

    benchmarks: dict[str, Any] = {
        "case3_cold_disk_single_load": case3_single,
        "case3_cold_disk_batch16_b32_ms": case3_cold_batch16_b32_ms,
    }

    print("\n[Base] No-LoRA Reference (B=32, B=64)...", flush=True)
    benchmarks["base_nolora_b32"] = bench_batch("base_nolora_b32", 32, 3, None, None, 800)
    benchmarks["base_nolora_b64"] = bench_batch("base_nolora_b64", 64, 3, None, None, 900)

    print("\n[Case 1] 100% HBM LoRA Hit (16 active LoRAs <= max_loras=16)...", flush=True)
    sched_hit_b32 = [[j % 16 for j in range(32)]]
    sched_hit_b64 = [[j % 16 for j in range(64)]]
    benchmarks["case1_hbm_hit_16loras_b32"] = bench_batch(
        "case1_hbm_hit_16loras_b32", 32, 5, sched_hit_b32, sched_hit_b32[0], 1000
    )
    benchmarks["case1_hbm_hit_16loras_b64"] = bench_batch(
        "case1_hbm_hit_16loras_b64", 64, 5, sched_hit_b64, sched_hit_b64[0], 1200
    )

    print("\n[Case 2] High-Churn Multi-Tenant (64 & 100 LoRAs > max_loras=16)...", flush=True)
    sched_b32_64 = [list(range(0, 32)), list(range(32, 64))]
    sched_b64_64 = [list(range(0, 64))]
    sched_b32_100 = [[(r * 32 + j) % 100 for j in range(32)] for r in range(5)]
    sched_b64_100 = [[(r * 64 + j) % 100 for j in range(64)] for r in range(5)]
    sched_b100_100 = [list(range(0, 100))]

    benchmarks["case2_churn_64loras_b32"] = bench_batch(
        "case2_churn_64loras_b32", 32, 5, sched_b32_64, list(range(32, 64)), 2000
    )
    benchmarks["case2_churn_64loras_b64"] = bench_batch(
        "case2_churn_64loras_b64", 64, 5, sched_b64_64, list(range(0, 64)), 2200
    )
    benchmarks["case2_churn_100loras_b32"] = bench_batch(
        "case2_churn_100loras_b32", 32, 5, sched_b32_100, list(range(68, 100)), 2500
    )
    benchmarks["case2_churn_100loras_b64"] = bench_batch(
        "case2_churn_100loras_b64", 64, 5, sched_b64_100, list(range(36, 100)), 3000
    )
    benchmarks["case2_churn_100loras_b100"] = bench_batch(
        "case2_churn_100loras_b100", 100, 3, sched_b100_100, list(range(0, 100)), 3500
    )

    summary_ratios = {
        "hit16_vs_base_b32": round(
            benchmarks["case1_hbm_hit_16loras_b32"]["mean_ms"] / benchmarks["base_nolora_b32"]["mean_ms"], 3
        ),
        "hit16_vs_base_b64": round(
            benchmarks["case1_hbm_hit_16loras_b64"]["mean_ms"] / benchmarks["base_nolora_b64"]["mean_ms"], 3
        ),
        "churn64_vs_hit16_b32": round(
            benchmarks["case2_churn_64loras_b32"]["mean_ms"] / benchmarks["case1_hbm_hit_16loras_b32"]["mean_ms"], 3
        ),
        "churn64_vs_hit16_b64": round(
            benchmarks["case2_churn_64loras_b64"]["mean_ms"] / benchmarks["case1_hbm_hit_16loras_b64"]["mean_ms"], 3
        ),
        "churn100_vs_hit16_b32": round(
            benchmarks["case2_churn_100loras_b32"]["mean_ms"] / benchmarks["case1_hbm_hit_16loras_b32"]["mean_ms"], 3
        ),
        "churn100_vs_hit16_b64": round(
            benchmarks["case2_churn_100loras_b64"]["mean_ms"] / benchmarks["case1_hbm_hit_16loras_b64"]["mean_ms"], 3
        ),
        "cold16_vs_hit16_b32": round(
            case3_cold_batch16_b32_ms / benchmarks["case1_hbm_hit_16loras_b32"]["mean_ms"], 3
        ),
    }

    payload = {
        "meta": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "vllm_version": vllm.__version__,
            "model_arch": "Qwen3-8B",
            "model_path": args.model,
            "max_loras": args.max_loras,
            "max_cpu_loras": args.max_cpu_loras,
            "max_lora_rank": 16,
            "gpu_memory_utilization": 0.75,
            "enable_prefix_caching": False,
            "engine_init_sec": round(init_s, 2),
            "adapter_info": adapter_info,
            "cpu_cache_prewarm_100_sec": preload_s,
        },
        "benchmarks": benchmarks,
        "summary_ratios": summary_ratios,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.chmod(args.out, 0o600)
    print(f"\n[Saved] {args.out}", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 6: Real vLLM 0.12.0 Multi-LoRA Swapping Baseline")
    parser.add_argument("--model", type=str, default="/tmp/deltadb-work/assets/qwen3-8b")
    parser.add_argument("--lora-dir", type=str, default="/tmp/deltadb-work/vllm_loras")
    parser.add_argument("--num-loras", type=int, default=100)
    parser.add_argument("--max-loras", type=int, default=16)
    parser.add_argument("--max-cpu-loras", type=int, default=100)
    parser.add_argument("--prompt-len", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--out", type=str, default="/tmp/deltadb-work/exp6_vllm_multilora.json")
    parser.add_argument("--prepare-only", action="store_true", help="Only prepare & validate 100 PEFT LoRAs on CPU")
    parser.add_argument("--cleanup", action="store_true", help="Clean vllm_tmp_cache and vllm_loras after saving JSON")
    args = parser.parse_args()

    adapter_info = prepare_loras(
        model_path=args.model,
        lora_dir=args.lora_dir,
        num_loras=args.num_loras,
    )

    if args.prepare_only:
        print("[Done] --prepare-only complete. Adapters validated and ready for GPU execution.", flush=True)
        return

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        free_gpu = check_free_gpu()
        if free_gpu is None:
            print("ERROR: No GPU has memory.used < 5000 MiB. Refusing to contend with other users.", file=sys.stderr)
            sys.exit(2)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(free_gpu)
        print(f"[GPU] Auto-selected free GPU {free_gpu}", flush=True)

    run_benchmark(args, adapter_info)

    if args.cleanup:
        for p in (CACHE_ROOT, args.lora_dir):
            if os.path.exists(p):
                shutil.rmtree(p, ignore_errors=True)
                print(f"[Cleanup] Removed {p}", flush=True)


if __name__ == "__main__":
    main()
