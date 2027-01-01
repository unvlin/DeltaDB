#!/usr/bin/env python3
"""DeltaDB R17 P0: Real Live Multi-Writer MVCC (ModernBERT + MemDelta Writer)
Concurrent with vLLM 0.12.0 (`r15_exact_ordered`) Readers on H100.

Executes BOTH:
  - Part A: 3 Paired Trials (seeds 1701, 1702, 1703) x 4 Multi-Writer Regimes:
      1. `2w_disjoint`   (2 concurrent live writers on disjoint tenants u0..u3 vs u4..u7)
      2. `2w_contended`  (2 concurrent live writers contending on u0..u3 with Barrier(2) + APPEND/PURGE/dup)
      3. `4w_disjoint`   (4 concurrent live writers on disjoint tenant pairs u0..u7)
      4. `4w_contended`  (4 concurrent live writers contending on u0..u3 with Barrier(4) + APPEND/PURGE/dup)
  - Part B: 185s+ Sustained Concurrent 4-Writer + vLLM Reader Stress Workload (lambda=25 req/s)
      with live ModernBERT+MemDelta APPEND, PURGE (counterfactual replay), Barrier(4) races,
      duplicate op_id retries, forced mid-decode reader-pin races, and full independent serial
      WAL replay oracle + B=1 exact-token verification!
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import numpy as np
import torch

from deltadb_multiwriter_mvcc import (
    DeltaDBMultiWriterMVCCStore,
    StateBackend,
    sha256_bytes16,
    verify_independent_serial_replay,
    write_page_aligned,
)

TENANT_PROFILES = [
    ("Zurich", "strict vegetarian with peanut allergy", "Rust", "Neovim", "Ethiopian V60 pour-over", "alpine hiking"),
    ("Kyoto", "pescatarian", "C++", "Emacs", "ceremonial matcha latte", "road cycling"),
    ("Seattle", "vegan", "Python", "VS Code", "double espresso", "sea kayaking"),
    ("Munich", "Mediterranean", "Go", "Helix", "oat flat white", "indoor bouldering"),
    ("Toronto", "gluten-free", "TypeScript", "Zed", "nitro cold brew", "marathon running"),
    ("Singapore", "spicy Sichuan", "Java", "IntelliJ", "kopi-o kosong", "lap swimming"),
    ("Austin", "Tex-Mex vegetarian", "Zig", "Vim", "Colombian pour-over", "trail running"),
    ("Stockholm", "Nordic pescatarian", "Scala", "Sublime", "light-roast drip coffee", "cross-country skiing"),
]

PROMPT_TEXTS = [
    "Summarize the user's preferred programming language, editor, and morning beverage in one concise sentence.",
    "Recommend a weekend outdoor activity and a matching restaurant style tailored to this user's profile.",
    "Draft a brief travel checklist for a three-day work trip matching the user's dietary and coffee habits.",
    "Explain in two sentences how the user's technical workflow and hobbies complement each other.",
]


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
    }


def make_gpu_memdelta_backend(writer, compiler, pack_state_fn, device: torch.device) -> Tuple[StateBackend, Dict[str, Any]]:
    """Real live ModernBERT + MemDelta GPU backend.

    Uses a lightweight per-GPU compute lock around `compiler.encode_session` / `writer.update`
    ONLY for deterministic CUDA execution (NOT the store's `_commit_lock`! Encoding & state
    updates still execute strictly OUTSIDE `_commit_lock` and overlap with reader pinning,
    WAL fsync, and OCC CAS).
    """
    q_shape_holder: Dict[str, Any] = {"shape": None}
    gpu_encode_sem = threading.Semaphore(2)  # allow up to 2 concurrent GPU streams cleanly

    @torch.no_grad()
    def encode_fn(text: str) -> np.ndarray:
        with gpu_encode_sem:
            q_t = compiler.encode_session(text)
            q_np = q_t.detach().cpu().float().numpy()
            if q_shape_holder["shape"] is None:
                q_shape_holder["shape"] = tuple(q_np.shape)
            return np.ascontiguousarray(q_np, dtype=np.float32)

    def init_state_fn() -> Optional[torch.Tensor]:
        return None

    @torch.no_grad()
    def update_fn(h_prev: Optional[torch.Tensor], q_np: np.ndarray) -> torch.Tensor:
        with gpu_encode_sem:
            q_shaped = q_np.reshape(q_shape_holder["shape"]) if q_shape_holder["shape"] is not None else q_np
            q_t = torch.from_numpy(q_shaped).to(device)
            h_in = h_prev.to(device) if h_prev is not None else None
            h_out = writer.update(h_in, q_t)
            return h_out.detach().cpu().float()

    def pack_bytes_fn(h_cpu: Optional[torch.Tensor]) -> bytes:
        if h_cpu is None:
            return np.zeros((1, 22, 1, 8, 512), dtype=np.float32).tobytes()
        h_p = pack_state_fn(h_cpu, 22).contiguous()
        return h_p.numpy().tobytes()

    return StateBackend(encode_fn=encode_fn, init_state_fn=init_state_fn, update_fn=update_fn, pack_bytes_fn=pack_bytes_fn), q_shape_holder


def stage_head_and_bg_tenants(assets_dir: Path, nvme_dir: Path, device: torch.device) -> Dict[str, Any]:
    """Extract HyperLoRA head bundle for vLLM overlay + 8 warmup + 8 background tenants."""
    nvme_dir.mkdir(parents=True, exist_ok=True)
    if str(assets_dir) not in sys.path:
        sys.path.insert(0, str(assets_dir))
    from transformers import AutoTokenizer
    from memdelta._compiler import CompilerModel
    from memdelta.checkpoint import load_writer
    from memdelta.state import pack_state

    comp_path = assets_dir / "assets/compiler/pytorch_model.bin"
    comp_sha = hashlib.sha256(comp_path.read_bytes()).hexdigest()
    writer_path = assets_dir / "ckpt/writer.safetensors"
    qwen_path = str(assets_dir / "assets/qwen3-8b")
    mbert_path = str(assets_dir / "assets/modernbert")

    writer, _, _ = load_writer(writer_path, compiler_sha256=comp_sha, device=device)
    writer.eval()
    compiler = CompilerModel.from_checkpoint(
        str(comp_path), device=str(device), use_flash_attn=False,
        base_model_path=qwen_path, ctx_encoder_path=mbert_path,
    )

    head_pt = nvme_dir / "hyperlora_head_only.pt"
    if not head_pt.exists():
        lora_bias_gpu = compiler.head.get_head_bias() if compiler.config.head.use_bias else None
        bias_cpu = {m: {k: v.cpu() for k, v in d.items()} for m, d in lora_bias_gpu.items()} if lora_bias_gpu else None
        torch.save({
            "head": compiler.head.cpu().eval(),
            "bias": bias_cpu,
            "n_layers": 36, "rank": 16, "lora_alpha": 512,
            "compiler_sha256": comp_sha,
        }, head_pt)
        compiler.head.to(device).eval()

    tok = AutoTokenizer.from_pretrained(qwen_path, local_files_only=True)
    prompts = [{"prompt_idx": i, "text": t, "token_ids": tok.encode(t, add_special_tokens=True)} for i, t in enumerate(PROMPT_TEXTS)]

    # Build 8 warmup tenant states
    wu_dir = nvme_dir / "warmup"
    wu_dir.mkdir(parents=True, exist_ok=True)
    warmup_paths = []
    with torch.no_grad():
        for w in range(8):
            q_w = compiler.encode_session(f"Warmup user {w}: enjoys database systems and espresso.")
            h_w = writer.update(None, q_w.to(device))
            raw = pack_state(h_w.detach().cpu().float(), 22).contiguous().numpy().tobytes()
            p = wu_dir / f"wu_{w:02d}.bin"
            write_page_aligned(p, raw)
            warmup_paths.append(str(p))

    return {
        "writer": writer,
        "compiler": compiler,
        "pack_state": pack_state,
        "compiler_sha256": comp_sha,
        "head_pt": str(head_pt),
        "qwen_path": qwen_path,
        "prompts": prompts,
        "warmup_paths": warmup_paths,
    }


async def run_all_r17_multiwriter(args: argparse.Namespace) -> None:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    import vllm

    assets_dir = Path(args.assets_dir)
    nvme_dir = Path(args.nvme_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    staged = stage_head_and_bg_tenants(assets_dir, nvme_dir, device)
    os.environ["DELTADB_HEAD_BUNDLE"] = staged["head_pt"]

    t_init0 = time.perf_counter()
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=staged["qwen_path"], dtype="bfloat16", enable_lora=True,
        max_loras=16, max_cpu_loras=16, max_lora_rank=16,
        max_model_len=1024, gpu_memory_utilization=0.50,
        enable_prefix_caching=False, enforce_eager=False,
    ))
    engine_init_sec = round(time.perf_counter() - t_init0, 3)
    print(f"[R17 LiveMW] vLLM ({engine_init_sec}s) + co-resident ModernBERT + MemDelta ready on H100!", flush=True)

    sp_32 = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)

    async def stream_one(req_id: str, prompt_ids: List[int], lora_req) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ft = lt = None
        toks: List[int] = []
        err = None
        try:
            async for o in engine.generate(TokensPrompt(prompt_token_ids=prompt_ids), sp_32, request_id=req_id, lora_request=lora_req):
                now = time.perf_counter()
                if o.outputs and len(o.outputs[0].token_ids) > 0:
                    if ft is None:
                        ft = now
                    lt = now
                    toks = list(o.outputs[0].token_ids)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        t1 = lt or time.perf_counter()
        ft = ft or t1
        return {
            "ttft_ms": round((ft - t0) * 1000.0, 4),
            "tpot_ms": round(((t1 - ft) * 1000.0 / max(1, len(toks) - 1)) if len(toks) > 1 else 0.0, 4),
            "e2e_ms": round((t1 - t0) * 1000.0, 4),
            "n_tokens": len(toks), "token_ids": toks, "error": err,
        }

    # Warmup vLLM
    for bsz in (1, 4, 8, 16):
        await asyncio.gather(*[
            stream_one(
                f"wu_{bsz}_{j}", staged["prompts"][j % 4]["token_ids"],
                LoRARequest(f"wu_{j%8}", 950000 + (j % 8), "deltadb-state://" + staged["warmup_paths"][j % 8]),
            )
            for j in range(bsz)
        ])

    backend, _ = make_gpu_memdelta_backend(staged["writer"], staged["compiler"], staged["pack_state"], device)

    # Pre-encode initial session_0 and session_1 for tenants 0..7 so every tenant has >=2 sessions before any PURGE
    init_q = []
    init_h = []
    init_s1_text = []
    for u in range(8):
        city, diet, lang, editor, coffee, hobby = TENANT_PROFILES[u]
        s0 = f"User {u} lives in {city}, follows a {diet} diet, codes in {lang} using {editor}, drinks {coffee}, and enjoys {hobby}."
        s1 = f"User {u} secondary context: prefers morning deep-work blocks and concise technical summaries."
        q0 = backend.encode_fn(s0)
        h0 = backend.update_fn(None, q0)
        init_q.append(q0)
        init_h.append(h0)
        init_s1_text.append(s1)

    def _new_store(sdir: Path, base_aid: int) -> DeltaDBMultiWriterMVCCStore:
        if sdir.exists():
            shutil.rmtree(sdir)
        st = DeltaDBMultiWriterMVCCStore(sdir, backend, t0_mono=time.perf_counter(), base_adapter_id=base_aid)
        for u in range(8):
            st.seed_initial_tenant(u, init_q[u], init_h[u], op_id=f"init_u{u}")
            st.commit_append(u, init_s1_text[u], op_id=f"init_u{u}_s1", writer_id="seed", tag="seed_s1")
        return st

    async def verify_requests_against_b1_oracle(
        store_dir: Path,
        req_records: List[Dict[str, Any]],
        aid_offset: int,
    ) -> Dict[str, Any]:
        """Compute deterministic B=1 reference for every unique (state_path, prompt_idx) served."""
        unique_keys = sorted({(r["pinned_state_path"], r["pinned_state_sha256"], r["prompt_idx"]) for r in req_records})
        oracle_refs: Dict[Tuple[str, int], List[int]] = {}
        for idx, (spath, ssha, pidx) in enumerate(unique_keys):
            res = await stream_one(
                f"oracle_{aid_offset}_{idx}",
                staged["prompts"][pidx]["token_ids"],
                LoRARequest(f"ora_{aid_offset}_{idx}", aid_offset + idx, "deltadb-state://" + spath),
            )
            oracle_refs[(spath, pidx)] = res["token_ids"]
        exact = sum(1 for r in req_records if r["token_ids"] == oracle_refs[(r["pinned_state_path"], r["prompt_idx"])])
        return {
            "unique_state_prompt_pairs": len(unique_keys),
            "requests_checked": len(req_records),
            "exact_oracle_matches": exact,
            "exact_oracle_pct": round(100.0 * exact / max(1, len(req_records)), 4),
        }

    # =========================================================================
    # PART A: 3 Paired Trials (seeds 1701..1703) x 4 Multi-Writer Regimes
    # =========================================================================
    ckpt_dir = Path(args.afs_ckpt_dir) if args.afs_ckpt_dir else (out_dir / "mw_ckpts")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    regimes = [
        ("2w_disjoint", 2, False),
        ("2w_contended", 2, True),
        ("4w_disjoint", 4, False),
        ("4w_contended", 4, True),
    ]
    seeds = [1701, 1702, 1703]
    trial_duration_s = 15.0
    rate_rps = 25.0
    part_a_results: List[Dict[str, Any]] = []
    aid_cursor = 100000

    if args.only_part in ("all", "partA"):
        for seed in seeds:
            for reg_name, n_writers, contended in regimes:
                aid_cursor += 5000
                ckpt_file = ckpt_dir / f"partA_{reg_name}_s{seed}.json"
                if ckpt_file.exists():
                    prev = json.loads(ckpt_file.read_text(encoding="utf-8"))
                    part_a_results.append(prev)
                    print(f"[PartA:{reg_name}:s{seed}] RESUMED from {ckpt_file.name}", flush=True)
                    continue
                sdir = nvme_dir / f"partA_{reg_name}_s{seed}"
                store = _new_store(sdir, base_aid=aid_cursor)
                expected_ops = [f"init_u{u}" for u in range(8)] + [f"init_u{u}_s1" for u in range(8)]
                commit_recs: List[Dict[str, Any]] = []
                commit_lock = threading.Lock()
                stop_writers = threading.Event()

                # Build writer waves
                def _run_writer_pool() -> None:
                    wave = 0
                    while not stop_writers.is_set() and wave < 4:
                        bar = threading.Barrier(n_writers) if contended else None

                        def _w_task(wid: int, wv: int) -> List[Dict[str, Any]]:
                            local_recs = []
                            if contended:
                                u = (wv) % 4  # all writers contend on SAME tenant u!
                            else:
                                u = (wid * (8 // n_writers) + (wv % (8 // n_writers))) % 8
                            oid = f"{reg_name}_s{seed}_w{wid}_v{wv}"
                            if wv == 2 and wid == 0:
                                # Mix in live Counterfactual PURGE on session 0
                                r = store.commit_purge(
                                    uid=u, delete_sess_idx=0, op_id=oid, writer_id=f"w{wid}",
                                    tag=f"{reg_name}_wave{wv}", pre_compute_barrier=bar,
                                )
                            else:
                                msg = f"Update wave {wv} by writer {wid} for tenant {u}: prefers Kyoto tea and Rust async runtimes (seed {seed})."
                                r = store.commit_append(
                                    uid=u, session_text=msg, op_id=oid, writer_id=f"w{wid}",
                                    tag=f"{reg_name}_wave{wv}", pre_compute_barrier=bar,
                                )
                            local_recs.append(r)
                            # On wave 3, writer 0 also submits an intentional identical duplicate op_id retry!
                            if wv == 3 and wid == 0:
                                dup = store.commit_append(uid=u, session_text=msg, op_id=oid, writer_id=f"w{wid}_dup")
                                local_recs.append(dup)
                            return local_recs

                        with concurrent.futures.ThreadPoolExecutor(max_workers=n_writers) as ex:
                            futs = [ex.submit(_w_task, wid, wave) for wid in range(n_writers)]
                            for f in futs:
                                for r in f.result():
                                    with commit_lock:
                                        commit_recs.append(r)
                                        if not r.get("idempotent_hit"):
                                            expected_ops.append(r["op_id"])
                        wave += 1
                        stop_writers.wait(2.5)

                w_thread = threading.Thread(target=_run_writer_pool, daemon=True)
                w_thread.start()

                # Concurrent Poisson reader stream on vLLM
                rng = random.Random(seed)
                t_start = time.perf_counter()
                req_tasks: List[asyncio.Task] = []
                req_idx = 0

                async def _one_reader(ridx: int, u: int, pidx: int) -> Dict[str, Any]:
                    snap, admit_s = store.pin_snapshot(u)
                    try:
                        lr = LoRARequest(f"u{u}_v{snap.version}_s{snap.commit_seq}", snap.adapter_int_id, "deltadb-state://" + snap.state_path)
                        res = await stream_one(f"{reg_name}_s{seed}_r{ridx}", staged["prompts"][pidx]["token_ids"], lr)
                        return {
                            "req_idx": ridx, "uid": u, "prompt_idx": pidx,
                            "admit_s": admit_s,
                            "pinned_version": snap.version,
                            "pinned_commit_seq": snap.commit_seq,
                            "pinned_state_path": snap.state_path,
                            "pinned_state_sha256": snap.state_sha256,
                            "ttft_ms": res["ttft_ms"], "tpot_ms": res["tpot_ms"], "e2e_ms": res["e2e_ms"],
                            "token_ids": res["token_ids"], "error": res["error"],
                        }
                    finally:
                        store.unpin_snapshot(snap)

                next_arr = t_start
                while time.perf_counter() - t_start < trial_duration_s:
                    now = time.perf_counter()
                    if next_arr > now:
                        await asyncio.sleep(next_arr - now)
                    u = rng.randrange(8)
                    pidx = rng.randrange(4)
                    req_tasks.append(asyncio.create_task(_one_reader(req_idx, u, pidx)))
                    req_idx += 1
                    next_arr += rng.expovariate(rate_rps)

                req_outs = await asyncio.gather(*req_tasks)
                wall_s = time.perf_counter() - t_start
                stop_writers.set()
                w_thread.join(timeout=30.0)

                lstats = store.lock_stats()
                store.close()
                replay_chk = verify_independent_serial_replay(sdir, backend, expected_op_ids=expected_ops)
                oracle_chk = await verify_requests_against_b1_oracle(sdir, req_outs, aid_offset=aid_cursor + 2500)

                # Per-writer fairness & commit latency
                non_dup_commits = [c for c in commit_recs if not c.get("idempotent_hit")]
                per_writer_counts: Dict[str, int] = {}
                for c in non_dup_commits:
                    w = c.get("writer_id", "?")
                    per_writer_counts[w] = per_writer_counts.get(w, 0) + 1

                t_rec = {
                    "regime": reg_name, "seed": seed, "n_writers": n_writers, "contended": contended,
                    "wall_sec": round(wall_s, 3),
                    "reader_n_reqs": len(req_outs),
                    "reader_throughput_rps": round(len(req_outs) / wall_s, 3),
                    "reader_ttft_ms": summarize_dist([r["ttft_ms"] for r in req_outs]),
                    "reader_e2e_ms": summarize_dist([r["e2e_ms"] for r in req_outs]),
                    "reader_tpot_ms": summarize_dist([r["tpot_ms"] for r in req_outs]),
                    "writer_unique_commits": len(non_dup_commits),
                    "writer_commit_latency_ms": summarize_dist([c["commit_latency_ms"] for c in non_dup_commits]),
                    "writer_per_worker_commits": per_writer_counts,
                    "lock_stats": lstats,
                    "serial_replay_passed": replay_chk["passed"],
                    "serial_replay_wal_records": replay_chk["total_wal_records"],
                    "oracle_verification": oracle_chk,
                }
                part_a_results.append(t_rec)
                # Atomic per-trial checkpoint to persistent AFS!
                tmp_ck = ckpt_file.with_suffix(".tmp")
                tmp_ck.write_text(json.dumps(t_rec, indent=2), encoding="utf-8")
                os.replace(tmp_ck, ckpt_file)
                print(
                    f"[PartA:{reg_name}:s{seed}] reqs={len(req_outs)} thr={t_rec['reader_throughput_rps']}rps "
                    f"p99={t_rec['reader_e2e_ms']['p99']}ms commits={len(non_dup_commits)} "
                    f"retries={lstats['total_conflict_retries']} idemp={lstats['total_idempotent_hits']} "
                    f"replay={replay_chk['passed']} oracle={oracle_chk['exact_oracle_matches']}/{oracle_chk['requests_checked']}",
                    flush=True,
                )

    # =========================================================================
    # PART B: 185s+ Sustained Concurrent 4-Writer + vLLM Reader Stress Workload
    # =========================================================================
    part_b_summary: Dict[str, Any] = {}
    part_b_ckpt = ckpt_dir / "partB_sustained_4w_185s.json"
    if args.only_part in ("all", "partB"):
        if part_b_ckpt.exists():
            part_b_summary = json.loads(part_b_ckpt.read_text(encoding="utf-8"))
            print(f"[PartB:Sustained185s] RESUMED from {part_b_ckpt.name}", flush=True)
        else:
            aid_cursor += 20000
            stress_dir = nvme_dir / "partB_sustained_4w_185s"
            store_b = _new_store(stress_dir, base_aid=aid_cursor)
            expected_ops_b = [f"init_u{u}" for u in range(8)] + [f"init_u{u}_s1" for u in range(8)]
            commits_b: List[Dict[str, Any]] = []
            cb_lock = threading.Lock()
            stop_b = threading.Event()
            stress_duration_s = float(args.stress_duration_sec)

            def _sustained_4w_loop() -> None:
                wave = 0
                while not stop_b.is_set():
                    contended_wave = (wave % 2 == 1)  # alternate disjoint and Barrier(4) contended waves!
                    bar = threading.Barrier(4) if contended_wave else None

                    def _sw(wid: int, wv: int) -> List[Dict[str, Any]]:
                        out_l = []
                        u = (wv // 2) % 4 if contended_wave else ((wid * 2 + (wv % 2)) % 8)
                        oid = f"sustained_w{wid}_wave{wv}"
                        if wv > 0 and (wv % 5 == 0) and wid == 0:
                            r = store_b.commit_purge(uid=u, delete_sess_idx=0, op_id=oid, writer_id=f"w{wid}",
                                                     tag=f"sustained_purge_w{wv}", pre_compute_barrier=bar)
                        else:
                            msg = f"Sustained wave {wv} writer {wid} tenant {u}: updated schedule to Munich bouldering and Go microservices."
                            r = store_b.commit_append(uid=u, session_text=msg, op_id=oid, writer_id=f"w{wid}",
                                                      tag=f"sustained_app_w{wv}", pre_compute_barrier=bar)
                        out_l.append(r)
                        if wv % 4 == 2 and wid == 1:
                            # Intentional identical duplicate op_id retry
                            out_l.append(store_b.commit_append(uid=u, session_text=msg, op_id=oid, writer_id=f"w{wid}_dup"))
                        return out_l

                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                        futs = [ex.submit(_sw, wid, wave) for wid in range(4)]
                        for f in futs:
                            for r in f.result():
                                with cb_lock:
                                    commits_b.append(r)
                                    if not r.get("idempotent_hit"):
                                        expected_ops_b.append(r["op_id"])
                    wave += 1
                    if stop_b.wait(10.0):
                        break

            wb_thread = threading.Thread(target=_sustained_4w_loop, daemon=True)
            wb_thread.start()

            rng_b = random.Random(2027)
            t_b0 = time.perf_counter()
            next_arr_b = t_b0
            b_tasks: List[asyncio.Task] = []
            b_idx = 0

            async def _one_stress_reader(ridx: int, u: int, pidx: int) -> Dict[str, Any]:
                snap, admit_s = store_b.pin_snapshot(u)
                try:
                    lr = LoRARequest(f"sb_u{u}_v{snap.version}_s{snap.commit_seq}", snap.adapter_int_id, "deltadb-state://" + snap.state_path)
                    res = await stream_one(f"sb_{ridx}", staged["prompts"][pidx]["token_ids"], lr)
                    return {
                        "req_idx": ridx, "uid": u, "prompt_idx": pidx,
                        "admit_s": admit_s,
                        "pinned_version": snap.version,
                        "pinned_commit_seq": snap.commit_seq,
                        "pinned_state_path": snap.state_path,
                        "pinned_state_sha256": snap.state_sha256,
                        "ttft_ms": res["ttft_ms"], "tpot_ms": res["tpot_ms"], "e2e_ms": res["e2e_ms"],
                        "token_ids": res["token_ids"], "error": res["error"],
                    }
                finally:
                    store_b.unpin_snapshot(snap)

            while time.perf_counter() - t_b0 < stress_duration_s:
                now = time.perf_counter()
                if next_arr_b > now:
                    await asyncio.sleep(next_arr_b - now)
                u = rng_b.randrange(8)
                pidx = rng_b.randrange(4)
                b_tasks.append(asyncio.create_task(_one_stress_reader(b_idx, u, pidx)))
                b_idx += 1
                next_arr_b += rng_b.expovariate(rate_rps)

            b_outs = await asyncio.gather(*b_tasks)
            b_wall = time.perf_counter() - t_b0
            stop_b.set()
            wb_thread.join(timeout=30.0)
            b_lstats = store_b.lock_stats()
            store_b.close()

            # Save raw per-request & per-commit JSONLs for Part B
            with open(out_dir / "r17_mw_stress_per_request.jsonl", "w", encoding="utf-8") as f:
                for r in b_outs:
                    f.write(json.dumps(r) + "\n")
            with open(out_dir / "r17_mw_stress_commits.jsonl", "w", encoding="utf-8") as f:
                for c in commits_b:
                    f.write(json.dumps(c) + "\n")

            b_replay = verify_independent_serial_replay(stress_dir, backend, expected_op_ids=expected_ops_b)
            b_oracle = await verify_requests_against_b1_oracle(stress_dir, b_outs, aid_offset=aid_cursor + 50000)

            non_dup_b = [c for c in commits_b if not c.get("idempotent_hit")]
            per_w_b: Dict[str, int] = {}
            for c in non_dup_b:
                w = c.get("writer_id", "?")
                per_w_b[w] = per_w_b.get(w, 0) + 1

            part_b_summary = {
                "duration_sec": round(b_wall, 3),
                "n_writers": 4,
                "offered_rate_rps": rate_rps,
                "reader_n_reqs": len(b_outs),
                "reader_throughput_rps": round(len(b_outs) / b_wall, 3),
                "reader_ttft_ms": summarize_dist([r["ttft_ms"] for r in b_outs]),
                "reader_e2e_ms": summarize_dist([r["e2e_ms"] for r in b_outs]),
                "reader_tpot_ms": summarize_dist([r["tpot_ms"] for r in b_outs]),
                "writer_unique_commits": len(non_dup_b),
                "writer_append_commits": sum(1 for c in non_dup_b if c["op"] == "APPEND"),
                "writer_purge_commits": sum(1 for c in non_dup_b if c["op"] == "PURGE"),
                "writer_commit_latency_ms": summarize_dist([c["commit_latency_ms"] for c in non_dup_b]),
                "writer_per_worker_commits": per_w_b,
                "inflight_pins_observed_at_commit": sum(1 for c in non_dup_b if c.get("inflight_pins_on_prev_version", 0) > 0),
                "max_inflight_pins_at_commit": max((c.get("inflight_pins_on_prev_version", 0) for c in non_dup_b), default=0),
                "lock_stats": b_lstats,
                "serial_replay": {
                    "passed": b_replay["passed"],
                    "total_wal_records": b_replay["total_wal_records"],
                    "duplicate_op_ids": len(b_replay["duplicate_op_ids"]),
                    "missing_op_ids": len(b_replay["missing_op_ids"]),
                    "sha_mismatches": len(b_replay["sha_mismatches"]),
                },
                "oracle_verification": b_oracle,
            }
            print(
                f"[PartB:Sustained185s] dur={part_b_summary['duration_sec']}s reqs={len(b_outs)} "
                f"thr={part_b_summary['reader_throughput_rps']}rps p99={part_b_summary['reader_e2e_ms']['p99']}ms "
                f"commits={len(non_dup_b)} retries={b_lstats['total_conflict_retries']} idemp={b_lstats['total_idempotent_hits']} "
                f"replay={b_replay['passed']} oracle={b_oracle['exact_oracle_matches']}/{b_oracle['requests_checked']}",
                flush=True,
            )

            tmp_pb = part_b_ckpt.with_suffix('.tmp')
            tmp_pb.write_text(json.dumps(part_b_summary, indent=2), encoding='utf-8')
            os.replace(tmp_pb, part_b_ckpt)
            for fn in ('r17_mw_stress_per_request.jsonl', 'r17_mw_stress_commits.jsonl'):
                shutil.copy2(out_dir / fn, ckpt_dir / fn)

    master = {
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "engine_init_sec": engine_init_sec,
        "thread_worker_scope": "Single-node multi-threaded writers (2 and 4 threads) sharing one durable DeltaDBMultiWriterMVCCStore co-resident with vLLM 0.12.0 on one H100 80GB SXM5; multi-process/multi-node out of scope.",
        "part_a_paired_trials": part_a_results,
        "part_b_sustained_4writer_185s": part_b_summary,
    }
    (out_dir / "r17_live_multiwriter_master.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"[R17 LiveMW] SAVED {out_dir / 'r17_live_multiwriter_master.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", default="/tmp/r17_assets")
    ap.add_argument("--nvme-dir", default="/tmp/r17_nvme")
    ap.add_argument("--out-dir", default="/tmp/r17_out")
    ap.add_argument("--stress-duration-sec", type=float, default=188.0)
    ap.add_argument("--afs-ckpt-dir", default="")
    ap.add_argument("--only-part", choices=["all", "partA", "partB"], default="all")
    args = ap.parse_args()
    asyncio.run(run_all_r17_multiwriter(args))


if __name__ == "__main__":
    main()
