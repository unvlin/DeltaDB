#!/usr/bin/env python3
"""Round 13 Isolated Subprocess Worker for Paired Causality, Ablations, and Full-JSONL Sustained Stress.

Runs ONE vLLM 0.12.0 AsyncLLMEngine configuration per process so process-level env flags
(VLLM_BATCH_INVARIANT, DELTADB_LORA_BATCH_INVARIANT, VLLM_ATTENTION_BACKEND) are cleanly isolated.

Features:
  1. Explicit compile setup disclosure & comparable multi-batch warmup covering BOTH loaders
     (peft AND native) across concurrent batch bursts B={1, 4, 8, 16, 32} + 48-req Zipf trace.
  2. Live host CPU% + GPU util/mem sampler during every timed trace & sustained stress window.
  3. Per-request active inflight count, active distinct adapter IDs, cold-load delta, scheduled arrival,
     actual submit lag, TTFT, TPOT, E2E, and exact 32 output token IDs.
  4. Full per-request JSONL output for BOTH paired traces AND sustained 185s+ stress tests, including
     exact v1/v2 reference hashes, distinguishability (ref_v1 != ref_v2), pinned snapshot verification,
     stale-v1 & premature-v2 detection, and 30s windowed summaries.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch


def sha256_tokens(toks: List[int]) -> str:
    return hashlib.sha256(json.dumps(toks, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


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


def make_sustained_trace(target_duration_sec: float, rate_rps: float, n_prompts: int, seed: int = 20261231) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    weights = [1.0 / ((i + 1) ** 1.0) for i in range(64)]
    tot_w = sum(weights)
    cdf, acc = [], 0.0
    for w in weights:
        acc += w / tot_w
        cdf.append(acc)
    cdf[-1] = 1.0
    events = []
    t_arr = 0.0
    r_idx = 0
    while t_arr < target_duration_sec:
        if r_idx > 0:
            t_arr += rng.expovariate(rate_rps)
        if t_arr >= target_duration_sec:
            break
        u_r = rng.random()
        lo, hi = 0, 63
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u_r:
                lo = mid + 1
            else:
                hi = mid
        ver = 1
        if lo < 4 and t_arr >= 60.0:
            ver = 2
        elif 4 <= lo < 8 and t_arr >= 120.0:
            ver = 2
        events.append({"req_idx": r_idx, "arrival_sec": round(t_arr, 5), "uid": lo, "version": ver, "prompt_idx": rng.randrange(n_prompts)})
        r_idx += 1
    return events


class ResourceSampler:
    """Lightweight background sampler for host CPU% and GPU utilization/memory."""

    def __init__(self, interval_sec: float = 0.5) -> None:
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[Dict[str, Any]] = []
        self._prev_cpu: Optional[Tuple[int, int]] = None

    def _read_cpu_pct(self) -> Optional[float]:
        try:
            parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
            vals = [int(x) for x in parts[:8]]
            idle = vals[3] + vals[4]
            total = sum(vals)
            if self._prev_cpu is None:
                self._prev_cpu = (idle, total)
                return None
            d_idle = idle - self._prev_cpu[0]
            d_tot = total - self._prev_cpu[1]
            self._prev_cpu = (idle, total)
            return round(100.0 * (1.0 - d_idle / max(1, d_tot)), 2)
        except Exception:
            return None

    def _read_gpu(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2.0,
            )
            if res.returncode == 0 and res.stdout.strip():
                g_u, m_u, m_mib = [float(x.strip()) for x in res.stdout.strip().splitlines()[0].split(",")]
                out["gpu_util_pct"] = g_u
                out["gpu_mem_bw_pct"] = m_u
                out["gpu_mem_used_gib"] = round(m_mib / 1024.0, 4)
        except Exception:
            pass
        return out

    def _loop(self) -> None:
        self._read_cpu_pct()
        while not self._stop.is_set():
            t_now = time.perf_counter()
            rec: Dict[str, Any] = {"t_mono": round(t_now, 3)}
            c = self._read_cpu_pct()
            if c is not None:
                rec["cpu_util_pct"] = c
            rec.update(self._read_gpu())
            self.samples.append(rec)
            self._stop.wait(self.interval_sec)

    def start(self) -> None:
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop_and_summarize(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        cpus = [s["cpu_util_pct"] for s in self.samples if "cpu_util_pct" in s]
        gpus = [s["gpu_util_pct"] for s in self.samples if "gpu_util_pct" in s]
        mems = [s["gpu_mem_used_gib"] for s in self.samples if "gpu_mem_used_gib" in s]
        return {
            "n_samples": len(self.samples),
            "cpu_util_pct_mean": round(statistics.mean(cpus), 2) if cpus else None,
            "cpu_util_pct_max": round(max(cpus), 2) if cpus else None,
            "gpu_util_pct_mean": round(statistics.mean(gpus), 2) if gpus else None,
            "gpu_util_pct_max": round(max(gpus), 2) if gpus else None,
            "gpu_mem_used_gib_min": round(min(mems), 4) if mems else None,
            "gpu_mem_used_gib_max": round(max(mems), 4) if mems else None,
        }


def extract_top2_margin(lp_dict) -> float:
    if not lp_dict:
        return 0.0
    items = sorted(lp_dict.values(), key=lambda x: x.logprob, reverse=True)
    return round(float(items[0].logprob - items[1].logprob), 6) if len(items) >= 2 else 0.0


async def run_worker(args: argparse.Namespace) -> None:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.layers.batch_invariant import vllm_is_batch_invariant
    import vllm

    staged = json.loads(Path("/tmp/r13_nvme/staged_manifest.json").read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tel_file = Path(os.environ["DELTADB_TELEMETRY_JSONL"])

    def count_tel_lines() -> int:
        if not tel_file.exists():
            return 0
        with open(tel_file, "rb") as f:
            return sum(1 for _ in f)

    def read_tel_since(start_idx: int) -> List[Dict[str, Any]]:
        if not tel_file.exists():
            return []
        lines = tel_file.read_text(encoding="utf-8").splitlines()
        return [json.loads(ln) for ln in lines[start_idx:] if ln.strip()]

    t_init0 = time.perf_counter()
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model="/tmp/r5_m12/assets/qwen3-8b", dtype="bfloat16", enable_lora=True,
        max_loras=16, max_cpu_loras=16, max_lora_rank=16,
        max_model_len=2048, gpu_memory_utilization=0.68,
        enable_prefix_caching=False, enforce_eager=False,
    ))
    engine_init_sec = round(time.perf_counter() - t_init0, 3)

    compile_setup = {
        "mode": args.mode,
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "enforce_eager": False,
        "enable_prefix_caching": False,
        "max_loras": 16,
        "max_cpu_loras": 16,
        "max_lora_rank": 16,
        "gpu_memory_utilization": 0.68,
        "vllm_batch_invariant_env": os.environ.get("VLLM_BATCH_INVARIANT", "0"),
        "vllm_is_batch_invariant_runtime": bool(vllm_is_batch_invariant()),
        "deltadb_lora_batch_invariant_env": os.environ.get("DELTADB_LORA_BATCH_INVARIANT", "0"),
        "vllm_attention_backend_env": os.environ.get("VLLM_ATTENTION_BACKEND", "default"),
        "vllm_cache_root": os.environ.get("VLLM_CACHE_ROOT", ""),
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR", ""),
        "torchinductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR", ""),
        "engine_init_sec": engine_init_sec,
    }
    print(f"[Worker:{args.mode}] Initialized in {engine_init_sec}s | bi={compile_setup['vllm_is_batch_invariant_runtime']} lora_bi={compile_setup['deltadb_lora_batch_invariant_env']}", flush=True)

    sp_32_lp = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True, logprobs=2)
    sp_32 = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)

    async def stream_one(req_id: str, prompt_ids: List[int], sp, lora_req) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ft = lt = None
        toks: List[int] = []
        lps = None
        err = None
        try:
            async for o in engine.generate(TokensPrompt(prompt_token_ids=prompt_ids), sp, request_id=req_id, lora_request=lora_req):
                now = time.perf_counter()
                if o.outputs and len(o.outputs[0].token_ids) > 0:
                    if ft is None:
                        ft = now
                    lt = now
                    toks = list(o.outputs[0].token_ids)
                    lps = o.outputs[0].logprobs
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        t1 = lt or time.perf_counter()
        ft = ft or t1
        margins = [extract_top2_margin(step) for step in lps] if lps else []
        return {
            "t_start_mono": t0, "t_first_mono": ft, "t_finish_mono": t1,
            "ttft_ms": round((ft - t0) * 1000.0, 4),
            "tpot_ms": round(((t1 - ft) * 1000.0 / max(1, len(toks) - 1)) if len(toks) > 1 else 0.0, 4),
            "e2e_ms": round((t1 - t0) * 1000.0, 4),
            "n_tokens": len(toks),
            "token_ids": toks,
            "top2_margins": margins,
            "error": err,
        }

    def make_lr(loader: str, name: str, lid: int, entry: Dict[str, Any]) -> LoRARequest:
        if loader == "peft":
            return LoRARequest(name, lid, entry["peft_dir"])
        return LoRARequest(name, lid, "deltadb-state://" + entry["state_path"])

    # =========================================================================
    # COMPARABLE MULTI-BATCH + EVICTION + LOGPROBS WARMUP COVERING BOTH LOADERS
    # Uses 32 distinct warmup tenants (> max_loras=16 & max_cpu_loras=16) and
    # sp_32_lp (logprobs=2) across B={1,4,8,16,32} + 64-req Zipf trace so EVERY
    # compile/eviction/logprobs path is warmed symmetrically before p=0!
    # =========================================================================
    wu_loaders = ("peft", "native") if args.task != "stress" else ("native",)
    n_wu_tenants = len(staged["warmup_tenants"])
    wu_sp = sp_32_lp if args.task != "stress" else sp_32
    warmup_report: Dict[str, Any] = {
        "n_warmup_tenants": n_wu_tenants,
        "batch_bursts": [1, 4, 8, 16, 32],
        "zipf_warmup_reqs": 64,
        "warmup_logprobs": 2 if args.task != "stress" else 0,
        "loaders": {},
    }
    t_wu_all = time.perf_counter()
    for li, loader in enumerate(wu_loaders):
        t_wl = time.perf_counter()
        burst_times = {}
        for bsz in (1, 4, 8, 16, 32):
            tb = time.perf_counter()
            coros = []
            for j in range(bsz):
                wu_idx = j % n_wu_tenants
                wu_e = staged["warmup_tenants"][wu_idx]
                p_ids = staged["prompts"][j % len(staged["prompts"])]["token_ids"]
                lid = 900000 + li * 1000 + wu_idx
                coros.append(stream_one(f"wu_{args.mode}_{loader}_b{bsz}_{j}", p_ids, wu_sp, make_lr(loader, f"wu_{loader}_{wu_idx}", lid, wu_e)))
            await asyncio.gather(*coros)
            burst_times[f"B{bsz}"] = round(time.perf_counter() - tb, 3)
        # 64-req Zipf warmup at lambda=25 req/s over all 32 warmup tenants (> max_loras=16!)
        tz = time.perf_counter()
        wu_trace = make_zipf_trace(n_wu_tenants, 1.0, 64, 25.0, len(staged["prompts"]), 999)
        t_z0 = time.perf_counter()
        async def _wu_z(ev):
            ws = (t_z0 + ev["arrival_sec"]) - time.perf_counter()
            if ws > 0:
                await asyncio.sleep(ws)
            wu_e = staged["warmup_tenants"][ev["uid"]]
            return await stream_one(f"wu_{args.mode}_{loader}_z{ev['req_idx']}", staged["prompts"][ev["prompt_idx"]]["token_ids"], wu_sp, make_lr(loader, f"wu_{loader}_{ev['uid']}", 900000 + li * 1000 + ev["uid"], wu_e))
        await asyncio.gather(*[_wu_z(ev) for ev in wu_trace])
        burst_times["zipf64_32ten_lam25"] = round(time.perf_counter() - tz, 3)
        warmup_report["loaders"][loader] = {"elapsed_sec": round(time.perf_counter() - t_wl, 3), "stages_sec": burst_times}
        print(f"[Worker:{args.mode}] Warmup {loader}: {warmup_report['loaders'][loader]['elapsed_sec']}s ({burst_times})", flush=True)
    warmup_report["total_warmup_sec"] = round(time.perf_counter() - t_wu_all, 3)

    if args.task == "paired_block":
        seeds = [int(x) for x in args.seeds.split(",")]
        rates = [float(x) for x in args.rates.split(",")]
        cond_order = args.cond_order.split(",")
        ns_base = int(args.ns_base)
        out_json = Path(args.out_json)
        out_jsonl = Path(args.out_jsonl)

        all_rows: List[Dict[str, Any]] = []
        per_rate: Dict[str, Any] = {}

        for r_idx_rate, rate_rps in enumerate(rates):
            r_key = f"lam{int(rate_rps)}"
            per_trace: Dict[str, List[Dict[str, Any]]] = {c: [] for c in cond_order}
            recs_map: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {c: {} for c in cond_order}

            for s_idx, seed in enumerate(seeds):
                trace = make_zipf_trace(64, 1.0, 128, rate_rps, len(staged["prompts"]), seed)
                for pos, cond in enumerate(cond_order):
                    loader = "peft" if cond.startswith("peft") else "native"
                    ns = ns_base + r_idx_rate * 200000 + s_idx * 10000 + pos * 1000
                    tel_b = count_tel_lines()
                    active_map: Dict[int, str] = {}
                    inf_max = [0]
                    distinct_active_max = [0]
                    sampler = ResourceSampler(0.5)
                    sampler.start()
                    t0 = time.perf_counter()

                    async def _d(ev):
                        sched = t0 + ev["arrival_sec"]
                        ws = sched - time.perf_counter()
                        if ws > 0:
                            await asyncio.sleep(ws)
                        t_sub = time.perf_counter()
                        lag_ms = max(0.0, (t_sub - sched) * 1000.0)
                        e = staged["tenants_v2"][str(ev["uid"])] if ev["version"] == 2 else staged["tenants_v1"][ev["uid"]]
                        lid = ns + ev["uid"] + (100 if ev["version"] == 2 else 0)
                        aid_tag = f"u{ev['uid']}_v{ev['version']}"
                        active_map[ev["req_idx"]] = aid_tag
                        cur_inf = len(active_map)
                        cur_adapters = sorted(set(active_map.values()))
                        if cur_inf > inf_max[0]:
                            inf_max[0] = cur_inf
                        if len(cur_adapters) > distinct_active_max[0]:
                            distinct_active_max[0] = len(cur_adapters)
                        tel_pre = count_tel_lines()
                        try:
                            r = await stream_one(
                                f"r13_{args.mode}_{r_key}_s{seed}_{cond}_r{ev['req_idx']}",
                                staged["prompts"][ev["prompt_idx"]]["token_ids"],
                                sp_32_lp,
                                make_lr(loader, f"r13_{args.mode}_{r_key}_s{seed}_{cond}_{aid_tag}", lid, e),
                            )
                        finally:
                            active_map.pop(ev["req_idx"], None)
                        tel_post = count_tel_lines()
                        return {
                            "mode": args.mode, "rate_rps": rate_rps, "seed": seed, "pos": pos, "condition": cond, "loader": loader,
                            "req_idx": ev["req_idx"], "uid": ev["uid"], "version": ev["version"], "adapter_id": lid,
                            "prompt_idx": ev["prompt_idx"], "scheduled_arrival_s": ev["arrival_sec"],
                            "submit_lag_ms": round(lag_ms, 4),
                            "user_ttft_ms": round(lag_ms + r["ttft_ms"], 4),
                            "user_e2e_ms": round(lag_ms + r["e2e_ms"], 4),
                            "ttft_ms": r["ttft_ms"], "tpot_ms": r["tpot_ms"], "e2e_ms": r["e2e_ms"],
                            "n_tokens": r["n_tokens"], "token_ids": r["token_ids"], "top2_margins": r["top2_margins"],
                            "inflight_at_submit": cur_inf, "active_adapter_count_at_submit": len(cur_adapters),
                            "cold_load_delta": tel_post - tel_pre, "error": r["error"],
                        }

                    outs = await asyncio.gather(*[_d(ev) for ev in trace])
                    wall = time.perf_counter() - t0
                    res_sys = sampler.stop_and_summarize()
                    cold_recs = read_tel_since(tel_b)
                    outs.sort(key=lambda x: x["req_idx"])
                    for r in outs:
                        recs_map[cond][(seed, r["req_idx"])] = r
                        all_rows.append(r)

                    tm = {
                        "mode": args.mode, "rate_rps": rate_rps, "seed": seed, "pos": pos, "condition": cond, "loader": loader,
                        "wall_sec": round(wall, 3), "throughput_rps": round(128.0 / wall, 3),
                        "cold_loads": len(cold_recs), "inflight_max": inf_max[0],
                        "distinct_active_adapters_max": distinct_active_max[0],
                        "failures": sum(1 for r in outs if r["n_tokens"] != 32 or r["error"] is not None),
                        "ttft": summarize_dist([r["user_ttft_ms"] for r in outs]),
                        "tpot": summarize_dist([r["tpot_ms"] for r in outs]),
                        "e2e": summarize_dist([r["user_e2e_ms"] for r in outs]),
                        "sys_resources": res_sys,
                    }
                    per_trace[cond].append(tm)
                    print(f"  [{args.mode:15s} {r_key} s={seed} p={pos}] {cond:8s} | rps={tm['throughput_rps']:5.2f} | TTFT={tm['ttft']['mean']:6.2f}ms (p99={tm['ttft']['p99']:7.2f}) | TPOT={tm['tpot']['mean']:5.2f}ms | E2E={tm['e2e']['mean']:6.2f}ms | inf={inf_max[0]:2d} | act_adp={distinct_active_max[0]:2d} | cold={tm['cold_loads']:2d} | gpu={res_sys['gpu_util_pct_mean']}%", flush=True)

            def _cmp(c1: str, c2: str) -> Dict[str, Any]:
                if c1 not in recs_map or c2 not in recs_map:
                    return {}
                keys = sorted(recs_map[c1].keys())
                f1 = sum(1 for k in keys if recs_map[c1][k]["token_ids"][0] == recs_map[c2][k]["token_ids"][0])
                f32 = sum(1 for k in keys if recs_map[c1][k]["token_ids"] == recs_map[c2][k]["token_ids"])
                v2k = [k for k in keys if recs_map[c1][k]["version"] == 2]
                v2f = sum(1 for k in v2k if recs_map[c1][k]["token_ids"] == recs_map[c2][k]["token_ids"])
                return {
                    "n_pairs": len(keys), "first1": f1, "first1_pct": round(100.0 * f1 / max(1, len(keys)), 2),
                    "full32": f32, "full32_pct": round(100.0 * f32 / max(1, len(keys)), 2),
                    "v2_full32": v2f, "v2_total": len(v2k),
                }

            cons = {
                "peft_A_vs_peft_B": _cmp("peft_A", "peft_B"),
                "native_A_vs_native_B": _cmp("native_A", "native_B"),
                "native_A_vs_peft_A": _cmp("native_A", "peft_A"),
                "native_B_vs_peft_A": _cmp("native_B", "peft_A"),
            }
            per_rate[r_key] = {"rate_rps": rate_rps, "seeds": seeds, "cond_order": cond_order, "per_trace": per_trace, "consistency": cons}

        with open(out_jsonl, "w", encoding="utf-8") as f:
            for r in all_rows:
                f.write(json.dumps(r) + "\n")
        out_json.write_text(json.dumps({
            "task": "paired_block", "compile_setup": compile_setup, "warmup_report": warmup_report,
            "per_rate": per_rate, "per_request_jsonl": out_jsonl.name, "per_request_count": len(all_rows),
        }, indent=2), encoding="utf-8")
        print(f"[Worker:{args.mode}] Saved paired_block -> {out_json} ({len(all_rows)} rows)", flush=True)

    elif args.task == "stress":
        target_dur = float(args.duration_sec)
        stress_rate = float(args.stress_rate)
        out_json = Path(args.out_json)
        out_jsonl = Path(args.out_jsonl)
        ref_json = Path(args.ref_json)

        # Step 1: Collect exact v1 & v2 reference tokens for uid 0..7 x all 4 prompts
        print(f"[Stress:{args.mode}] Collecting matched v1/v2 references for uid 0..7 x 4 prompts...", flush=True)
        ref_v1: Dict[Tuple[int, int], List[int]] = {}
        ref_v2: Dict[Tuple[int, int], List[int]] = {}
        ref_records = []
        distinguishable_count = 0
        for uid in range(8):
            for pi, p_obj in enumerate(staged["prompts"]):
                r1 = await stream_one(f"ref_{args.mode}_v1_u{uid}_p{pi}", p_obj["token_ids"], sp_32, make_lr("native", f"ref_v1_u{uid}", 700000 + uid, staged["tenants_v1"][uid]))
                r2 = await stream_one(f"ref_{args.mode}_v2_u{uid}_p{pi}", p_obj["token_ids"], sp_32, make_lr("native", f"ref_v2_u{uid}", 700100 + uid, staged["tenants_v2"][str(uid)]))
                ref_v1[(uid, pi)] = r1["token_ids"]
                ref_v2[(uid, pi)] = r2["token_ids"]
                dist = (r1["token_ids"] != r2["token_ids"])
                if dist:
                    distinguishable_count += 1
                ref_records.append({
                    "uid": uid, "prompt_idx": pi, "prompt_name": p_obj["name"],
                    "distinguishable_v1_v2": dist,
                    "ref_v1_sha256": sha256_tokens(r1["token_ids"]),
                    "ref_v2_sha256": sha256_tokens(r2["token_ids"]),
                    "ref_v1_token_ids": r1["token_ids"],
                    "ref_v2_token_ids": r2["token_ids"],
                })
        ref_json.write_text(json.dumps({
            "mode": args.mode, "total_pairs": len(ref_records),
            "distinguishable_v1_v2_pairs": distinguishable_count,
            "references": ref_records,
        }, indent=2), encoding="utf-8")
        print(f"[Stress:{args.mode}] References collected: {distinguishable_count}/{len(ref_records)} pairs distinguishable (v1 != v2) -> {ref_json}", flush=True)

        stress_events = make_sustained_trace(target_dur, stress_rate, len(staged["prompts"]), seed=20261231)
        print(f"[Stress:{args.mode}] Starting SUSTAINED {target_dur:.0f}s run ({len(stress_events)} Poisson reqs at lambda={stress_rate} req/s, NO warmup counted)...", flush=True)
        tel_start = count_tel_lines()
        active_map: Dict[int, str] = {}
        inf_max = [0]
        distinct_active_max = [0]
        sampler = ResourceSampler(0.5)
        sampler.start()
        stress_t0 = time.perf_counter()
        stress_utc0 = datetime.datetime.now(datetime.timezone.utc).isoformat()

        async def _disp(ev):
            sched = stress_t0 + ev["arrival_sec"]
            ws = sched - time.perf_counter()
            if ws > 0:
                await asyncio.sleep(ws)
            t_sub = time.perf_counter()
            lag_ms = max(0.0, (t_sub - sched) * 1000.0)
            uid = ev["uid"]
            ver = ev["version"]
            pi = ev["prompt_idx"]
            e = staged["tenants_v2"][str(uid)] if ver == 2 else staged["tenants_v1"][uid]
            lid = 800000 + uid + (100 if ver == 2 else 0)
            aid_tag = f"u{uid}_v{ver}"
            req_id = f"st_{args.mode}_{ev['req_idx']}"
            active_map[ev["req_idx"]] = aid_tag
            cur_inf = len(active_map)
            cur_adapters = sorted(set(active_map.values()))
            if cur_inf > inf_max[0]:
                inf_max[0] = cur_inf
            if len(cur_adapters) > distinct_active_max[0]:
                distinct_active_max[0] = len(cur_adapters)
            tel_pre = count_tel_lines()
            try:
                r = await stream_one(req_id, staged["prompts"][pi]["token_ids"], sp_32, make_lr("native", f"st_{aid_tag}", lid, e))
            finally:
                active_map.pop(ev["req_idx"], None)
            tel_post = count_tel_lines()

            has_ref = uid < 8
            rv1 = ref_v1[(uid, pi)] if has_ref else None
            rv2 = ref_v2[(uid, pi)] if has_ref else None
            dist = (rv1 != rv2) if has_ref else None
            m_v1 = (r["token_ids"] == rv1) if has_ref else None
            m_v2 = (r["token_ids"] == rv2) if has_ref else None
            m_exp = (m_v2 if ver == 2 else m_v1) if has_ref else None
            is_stale_v1 = bool(has_ref and ver == 2 and m_v1 and dist)
            is_premature_v2 = bool(has_ref and ver == 1 and m_v2 and dist)

            return {
                "req_idx": ev["req_idx"], "request_id": req_id, "mode": args.mode, "loader": "deltadb_native_gpu_state",
                "uid": uid, "pinned_snapshot_version": ver, "adapter_id": lid, "adapter_name": f"st_{aid_tag}",
                "prompt_idx": pi, "prompt_name": staged["prompts"][pi]["name"],
                "scheduled_arrival_s": ev["arrival_sec"],
                "submit_s": round(t_sub - stress_t0, 5),
                "first_token_s": round(r["t_first_mono"] - stress_t0, 5),
                "finish_s": round(r["t_finish_mono"] - stress_t0, 5),
                "submit_lag_ms": round(lag_ms, 4),
                "ttft_ms": r["ttft_ms"], "user_ttft_ms": round(lag_ms + r["ttft_ms"], 4),
                "tpot_ms": r["tpot_ms"], "e2e_ms": r["e2e_ms"], "user_e2e_ms": round(lag_ms + r["e2e_ms"], 4),
                "n_tokens": r["n_tokens"], "token_ids": r["token_ids"], "output_sha256": sha256_tokens(r["token_ids"]),
                "ref_v1_sha256": sha256_tokens(rv1) if rv1 is not None else None,
                "ref_v2_sha256": sha256_tokens(rv2) if rv2 is not None else None,
                "distinguishable_v1_v2": dist, "matches_v1": m_v1, "matches_v2": m_v2, "matches_expected": m_exp,
                "is_stale_v1": is_stale_v1, "is_premature_v2": is_premature_v2,
                "inflight_at_submit": cur_inf, "active_adapter_count_at_submit": len(cur_adapters),
                "active_adapter_ids_at_submit": cur_adapters, "cold_load_delta": tel_post - tel_pre,
                "status": "ok" if (r["n_tokens"] == 32 and r["error"] is None) else "error",
                "error": r["error"],
            }

        outs = await asyncio.gather(*[_disp(ev) for ev in stress_events])
        stress_wall = time.perf_counter() - stress_t0
        res_sys = sampler.stop_and_summarize()
        stress_tel = read_tel_since(tel_start)
        outs.sort(key=lambda x: x["req_idx"])

        # Write EVERY SINGLE per-request record to archived JSONL!
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for r in outs:
                f.write(json.dumps(r) + "\n")

        windows = []
        for wi in range(6):
            lo_t, hi_t = wi * 30.0, (wi + 1) * 30.0 if wi < 5 else 250.0
            sub = [r for r in outs if lo_t <= r["scheduled_arrival_s"] < hi_t]
            w_dur = min(hi_t, stress_wall) - lo_t
            windows.append({
                "window": f"{int(lo_t)}-{int(min(hi_t, stress_wall))}s",
                "n_reqs": len(sub),
                "achieved_rps": round(len(sub) / max(0.1, w_dur), 3),
                "errors": sum(1 for r in sub if r["status"] != "ok"),
                "stale_v1": sum(1 for r in sub if r["is_stale_v1"]),
                "premature_v2": sum(1 for r in sub if r["is_premature_v2"]),
                "ttft_mean_ms": round(statistics.mean(r["user_ttft_ms"] for r in sub), 2) if sub else 0,
                "ttft_p50_ms": summarize_dist([r["user_ttft_ms"] for r in sub])["p50"] if sub else 0,
                "ttft_p99_ms": summarize_dist([r["user_ttft_ms"] for r in sub])["p99"] if sub else 0,
                "e2e_mean_ms": round(statistics.mean(r["user_e2e_ms"] for r in sub), 2) if sub else 0,
                "inflight_max": max((r["inflight_at_submit"] for r in sub), default=0),
            })

        v1_chk = [r for r in outs if r["uid"] < 8 and r["pinned_snapshot_version"] == 1]
        v2_chk = [r for r in outs if r["uid"] < 8 and r["pinned_snapshot_version"] == 2]
        summary = {
            "task": "stress",
            "mode": args.mode,
            "start_utc_iso": stress_utc0,
            "compile_setup": compile_setup,
            "warmup_report": warmup_report,
            "real_wall_duration_sec": round(stress_wall, 2),
            "offered_rate_rps": stress_rate,
            "total_requests": len(outs),
            "achieved_throughput_rps": round(len(outs) / stress_wall, 3),
            "error_count": sum(1 for r in outs if r["status"] != "ok"),
            "max_concurrent_inflight": inf_max[0],
            "max_distinct_active_adapters": distinct_active_max[0],
            "cold_adapter_loads": len(stress_tel),
            "reference_pairs_total": len(ref_records),
            "reference_pairs_distinguishable_v1_v2": distinguishable_count,
            "v1_pinned_checked": len(v1_chk),
            "v1_pinned_exact_match": sum(1 for r in v1_chk if r["matches_expected"]),
            "v1_premature_v2_count": sum(1 for r in v1_chk if r["is_premature_v2"]),
            "v2_pinned_checked": len(v2_chk),
            "v2_pinned_exact_match": sum(1 for r in v2_chk if r["matches_expected"]),
            "v2_stale_v1_count": sum(1 for r in v2_chk if r["is_stale_v1"]),
            "ttft_ms": summarize_dist([r["user_ttft_ms"] for r in outs]),
            "tpot_ms": summarize_dist([r["tpot_ms"] for r in outs]),
            "e2e_ms": summarize_dist([r["user_e2e_ms"] for r in outs]),
            "sys_resources": res_sys,
            "worker_cuda_allocated_gib_range": [
                min(r["worker_cuda_allocated_gib"] for r in stress_tel) if stress_tel else None,
                max(r["worker_cuda_allocated_gib"] for r in stress_tel) if stress_tel else None,
            ],
            "device_mem_used_gib_range": [
                min(r["device_mem_used_gib"] for r in stress_tel) if stress_tel else None,
                max(r["device_mem_used_gib"] for r in stress_tel) if stress_tel else None,
            ],
            "windowed_30s_trend": windows,
            "per_request_jsonl": out_jsonl.name,
            "per_request_jsonl_lines": len(outs),
            "reference_json": ref_json.name,
        }
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[Stress:{args.mode}] DONE wall={summary['real_wall_duration_sec']}s | reqs={summary['total_requests']} | "
            f"rps={summary['achieved_throughput_rps']} | errs={summary['error_count']} | "
            f"v1={summary['v1_pinned_exact_match']}/{summary['v1_pinned_checked']} (premature={summary['v1_premature_v2_count']}) | "
            f"v2={summary['v2_pinned_exact_match']}/{summary['v2_pinned_checked']} (stale={summary['v2_stale_v1_count']}) | "
            f"TTFT={summary['ttft_ms']['mean']}ms (p99={summary['ttft_ms']['p99']}ms) | jsonl={out_jsonl.name}",
            flush=True,
        )

    try:
        engine.shutdown()
    except Exception:
        pass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["paired_block", "stress"])
    p.add_argument("--mode", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-jsonl", required=True)
    p.add_argument("--seeds", default="1001")
    p.add_argument("--rates", default="20,30")
    p.add_argument("--cond-order", default="peft_A,native_A,peft_B,native_B")
    p.add_argument("--ns-base", default="100000")
    p.add_argument("--duration-sec", default="185.0")
    p.add_argument("--stress-rate", default="25.0")
    p.add_argument("--ref-json", default="")
    args = p.parse_args()
    asyncio.run(run_worker(args))


if __name__ == "__main__":
    main()
