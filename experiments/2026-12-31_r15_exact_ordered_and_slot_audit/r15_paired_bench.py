#!/usr/bin/env python3
"""Round 14 Paired Worker: compares stock_default, r13_splitk1, and r14_ordered
across matched seeds (1001..1003), offered rates (20, 25, 30 req/s), and both
PEFT and DeltaDB Native loaders with symmetric 32-tenant + logprobs=2 multi-batch warmup.

Fixes GPU utilization telemetry to query the exact active physical GPU index (-i <gpu_idx>),
preserves all mismatches with top-2 margin classification, and emits full per-request JSONL.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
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


class ResourceSampler:
    """Accurate per-GPU (active physical GPU index) + host CPU% sampler."""

    def __init__(self, gpu_index: int = 1, interval_sec: float = 0.5) -> None:
        self.gpu_index = gpu_index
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
                ["nvidia-smi", "-i", str(self.gpu_index), "--query-gpu=utilization.gpu,utilization.memory,memory.used", "--format=csv,noheader,nounits"],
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
            rec: Dict[str, Any] = {"t_mono": round(time.perf_counter(), 3)}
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
            "gpu_index": self.gpu_index, "n_samples": len(self.samples),
            "cpu_util_pct_mean": round(statistics.mean(cpus), 2) if cpus else None,
            "gpu_util_pct_mean": round(statistics.mean(gpus), 2) if gpus else None,
            "gpu_util_pct_max": round(max(gpus), 2) if gpus else None,
            "gpu_mem_used_gib_max": round(max(mems), 4) if mems else None,
        }


def extract_top2_margin(lp_dict) -> float:
    if not lp_dict:
        return 0.0
    items = sorted(lp_dict.values(), key=lambda x: x.logprob, reverse=True)
    return round(float(items[0].logprob - items[1].logprob), 6) if len(items) >= 2 else 0.0


async def run_paired(args: argparse.Namespace) -> None:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.layers.batch_invariant import vllm_is_batch_invariant
    import vllm

    staged = json.loads(Path("/tmp/r15_nvme/staged_manifest.json").read_text(encoding="utf-8"))
    tel_file = Path(os.environ["DELTADB_TELEMETRY_JSONL"])
    phys_gpu = int(os.environ.get("CUDA_VISIBLE_DEVICES", "1").split(",")[0])

    def count_tel_lines() -> int:
        if not tel_file.exists():
            return 0
        with open(tel_file, "rb") as f:
            return sum(1 for _ in f)

    t_init0 = time.perf_counter()
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model="/tmp/r5_m12/assets/qwen3-8b", dtype="bfloat16", enable_lora=True,
        max_loras=16, max_cpu_loras=16, max_lora_rank=16,
        max_model_len=2048, gpu_memory_utilization=0.65,
        enable_prefix_caching=False, enforce_eager=False,
    ))
    engine_init_sec = round(time.perf_counter() - t_init0, 3)

    compile_setup = {
        "mode": args.mode, "vllm_version": vllm.__version__, "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0), "physical_gpu_index": phys_gpu,
        "enforce_eager": False, "enable_prefix_caching": False,
        "vllm_batch_invariant": bool(vllm_is_batch_invariant()),
        "deltadb_lora_bi_mode": os.environ.get("DELTADB_LORA_BI_MODE", "default"),
        "engine_init_sec": engine_init_sec,
    }
    print(f"[R14 Paired:{args.mode}] Init {engine_init_sec}s | bi={compile_setup['vllm_batch_invariant']} lora_bi={compile_setup['deltadb_lora_bi_mode']}", flush=True)

    sp_32_lp = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True, logprobs=2)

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
            "ttft_ms": round((ft - t0) * 1000.0, 4),
            "tpot_ms": round(((t1 - ft) * 1000.0 / max(1, len(toks) - 1)) if len(toks) > 1 else 0.0, 4),
            "e2e_ms": round((t1 - t0) * 1000.0, 4),
            "n_tokens": len(toks), "token_ids": toks, "top2_margins": margins, "error": err,
        }

    def make_lr(loader: str, name: str, lid: int, entry: Dict[str, Any]) -> LoRARequest:
        if loader == "peft":
            return LoRARequest(name, lid, entry["peft_dir"])
        return LoRARequest(name, lid, "deltadb-state://" + entry["state_path"])

    # Symmetric 32-tenant + logprobs=2 multi-batch warmup covering BOTH loaders
    n_wu = len(staged["warmup_tenants"])
    wu_report: Dict[str, Any] = {"n_warmup_tenants": n_wu, "loaders": {}}
    t_wu0 = time.perf_counter()
    for li, loader in enumerate(("peft", "native")):
        t_wl = time.perf_counter()
        stages = {}
        for bsz in (1, 4, 8, 16, 32):
            tb = time.perf_counter()
            await asyncio.gather(*[
                stream_one(f"wu_{args.mode}_{loader}_b{bsz}_{j}", staged["prompts"][j % 4]["token_ids"], sp_32_lp,
                           make_lr(loader, f"wu_{loader}_{j%n_wu}", 900000 + li * 1000 + (j % n_wu), staged["warmup_tenants"][j % n_wu]))
                for j in range(bsz)
            ])
            stages[f"B{bsz}"] = round(time.perf_counter() - tb, 3)
        tz = time.perf_counter()
        wu_tr = make_zipf_trace(n_wu, 1.0, 64, 25.0, 4, 999)
        t_z0 = time.perf_counter()
        async def _wuz(ev):
            ws = (t_z0 + ev["arrival_sec"]) - time.perf_counter()
            if ws > 0:
                await asyncio.sleep(ws)
            return await stream_one(f"wu_{args.mode}_{loader}_z{ev['req_idx']}", staged["prompts"][ev["prompt_idx"]]["token_ids"], sp_32_lp,
                                    make_lr(loader, f"wu_{loader}_{ev['uid']}", 900000 + li * 1000 + ev["uid"], staged["warmup_tenants"][ev["uid"]]))
        await asyncio.gather(*[_wuz(ev) for ev in wu_tr])
        stages["zipf64"] = round(time.perf_counter() - tz, 3)
        wu_report["loaders"][loader] = {"elapsed_sec": round(time.perf_counter() - t_wl, 3), "stages_sec": stages}
        print(f"[R14 Paired:{args.mode}] Warmup {loader}: {wu_report['loaders'][loader]['elapsed_sec']}s ({stages})", flush=True)
    wu_report["total_warmup_sec"] = round(time.perf_counter() - t_wu0, 3)

    seeds = [int(x) for x in args.seeds.split(",")]
    rates = [float(x) for x in args.rates.split(",")]
    cond_order = args.cond_order.split(",")
    ns_base = int(args.ns_base)
    all_rows: List[Dict[str, Any]] = []
    per_rate: Dict[str, Any] = {}

    for r_i, rate_rps in enumerate(rates):
        rk = f"lam{int(rate_rps)}"
        per_trace: Dict[str, List[Dict[str, Any]]] = {c: [] for c in cond_order}
        recs_map: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {c: {} for c in cond_order}

        for s_i, seed in enumerate(seeds):
            trace = make_zipf_trace(64, 1.0, 128, rate_rps, 4, seed)
            for pos, cond in enumerate(cond_order):
                loader = "peft" if cond.startswith("peft") else "native"
                ns = ns_base + r_i * 200000 + s_i * 10000 + pos * 1000
                tel_b = count_tel_lines()
                active_map: Dict[int, str] = {}
                inf_max = [0]
                act_max = [0]
                sampler = ResourceSampler(gpu_index=phys_gpu, interval_sec=0.5)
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
                    tag = f"u{ev['uid']}_v{ev['version']}"
                    active_map[ev["req_idx"]] = tag
                    cur_inf = len(active_map)
                    cur_adp = len(set(active_map.values()))
                    if cur_inf > inf_max[0]:
                        inf_max[0] = cur_inf
                    if cur_adp > act_max[0]:
                        act_max[0] = cur_adp
                    try:
                        r = await stream_one(f"r14_{args.mode}_{rk}_s{seed}_{cond}_r{ev['req_idx']}",
                                             staged["prompts"][ev["prompt_idx"]]["token_ids"], sp_32_lp,
                                             make_lr(loader, f"r14_{args.mode}_{rk}_s{seed}_{cond}_{tag}", lid, e))
                    finally:
                        active_map.pop(ev["req_idx"], None)
                    return {
                        "mode": args.mode, "rate_rps": rate_rps, "seed": seed, "pos": pos, "condition": cond, "loader": loader,
                        "req_idx": ev["req_idx"], "uid": ev["uid"], "version": ev["version"], "adapter_id": lid,
                        "prompt_idx": ev["prompt_idx"], "scheduled_arrival_s": ev["arrival_sec"],
                        "submit_lag_ms": round(lag_ms, 4),
                        "user_ttft_ms": round(lag_ms + r["ttft_ms"], 4), "user_e2e_ms": round(lag_ms + r["e2e_ms"], 4),
                        "ttft_ms": r["ttft_ms"], "tpot_ms": r["tpot_ms"], "e2e_ms": r["e2e_ms"],
                        "n_tokens": r["n_tokens"], "token_ids": r["token_ids"], "top2_margins": r["top2_margins"],
                        "inflight_at_submit": cur_inf, "error": r["error"],
                    }

                outs = await asyncio.gather(*[_d(ev) for ev in trace])
                wall = time.perf_counter() - t0
                res_sys = sampler.stop_and_summarize()
                cold = count_tel_lines() - tel_b
                outs.sort(key=lambda x: x["req_idx"])
                for r in outs:
                    recs_map[cond][(seed, r["req_idx"])] = r
                    all_rows.append(r)

                tm = {
                    "mode": args.mode, "rate_rps": rate_rps, "seed": seed, "pos": pos, "condition": cond, "loader": loader,
                    "wall_sec": round(wall, 3), "throughput_rps": round(128.0 / wall, 3),
                    "cold_loads": cold, "inflight_max": inf_max[0], "distinct_active_adapters_max": act_max[0],
                    "failures": sum(1 for r in outs if r["n_tokens"] != 32 or r["error"] is not None),
                    "ttft": summarize_dist([r["user_ttft_ms"] for r in outs]),
                    "tpot": summarize_dist([r["tpot_ms"] for r in outs]),
                    "e2e": summarize_dist([r["user_e2e_ms"] for r in outs]),
                    "queue_lag_ms": summarize_dist([r["submit_lag_ms"] for r in outs]),
                    "sys_resources": res_sys,
                }
                per_trace[cond].append(tm)
                print(f"  [{args.mode:13s} {rk} s={seed}] {cond:8s} | rps={tm['throughput_rps']:5.2f} | TTFT={tm['ttft']['mean']:6.2f} (p95={tm['ttft']['p95']:6.1f}, p99={tm['ttft']['p99']:6.1f}) | TPOT={tm['tpot']['mean']:5.2f} | E2E={tm['e2e']['mean']:6.1f} | inf={inf_max[0]:2d} | gpu={res_sys['gpu_util_pct_mean']}%", flush=True)

        def _cmp(c1: str, c2: str) -> Dict[str, Any]:
            if c1 not in recs_map or c2 not in recs_map:
                return {}
            keys = sorted(recs_map[c1].keys())
            f1 = sum(1 for k in keys if recs_map[c1][k]["token_ids"][0] == recs_map[c2][k]["token_ids"][0])
            f32 = sum(1 for k in keys if recs_map[c1][k]["token_ids"] == recs_map[c2][k]["token_ids"])
            v2k = [k for k in keys if recs_map[c1][k]["version"] == 2]
            v2f = sum(1 for k in v2k if recs_map[c1][k]["token_ids"] == recs_map[c2][k]["token_ids"])
            divs = []
            for k in keys:
                ta, tb = recs_map[c1][k]["token_ids"], recs_map[c2][k]["token_ids"]
                if ta != tb:
                    td = next(i for i in range(len(ta)) if ta[i] != tb[i])
                    ma = recs_map[c1][k]["top2_margins"][td] if td < len(recs_map[c1][k]["top2_margins"]) else 0.0
                    mb = recs_map[c2][k]["top2_margins"][td] if td < len(recs_map[c2][k]["top2_margins"]) else 0.0
                    divs.append({"seed": k[0], "req_idx": k[1], "t_div": td, "margin_a": ma, "margin_b": mb, "near_tie_lt_0p05": bool(min(ma, mb) < 0.05)})
            return {
                "n_pairs": len(keys), "first1": f1, "first1_pct": round(100.0 * f1 / max(1, len(keys)), 2),
                "full32": f32, "full32_pct": round(100.0 * f32 / max(1, len(keys)), 2),
                "v2_full32": v2f, "v2_total": len(v2k), "n_divergent": len(divs),
                "near_tie_divergences": sum(1 for d in divs if d["near_tie_lt_0p05"]),
                "sample_divergences": divs[:8],
            }

        per_rate[rk] = {
            "rate_rps": rate_rps, "seeds": seeds, "cond_order": cond_order, "per_trace": per_trace,
            "consistency": {
                "peft_A_vs_peft_B": _cmp("peft_A", "peft_B"),
                "native_A_vs_native_B": _cmp("native_A", "native_B"),
                "native_A_vs_peft_A": _cmp("native_A", "peft_A"),
                "native_B_vs_peft_A": _cmp("native_B", "peft_A"),
            },
        }

    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    Path(args.out_json).write_text(json.dumps({
        "compile_setup": compile_setup, "warmup_report": wu_report,
        "per_rate": per_rate, "per_request_jsonl": Path(args.out_jsonl).name, "per_request_count": len(all_rows),
    }, indent=2), encoding="utf-8")
    try:
        engine.shutdown()
    except Exception:
        pass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--seeds", default="1001,1002,1003")
    p.add_argument("--rates", default="20,25,30")
    p.add_argument("--cond-order", default="peft_A,native_A,peft_B,native_B")
    p.add_argument("--ns-base", default="100000")
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-jsonl", required=True)
    asyncio.run(run_paired(p.parse_args()))


if __name__ == "__main__":
    main()
