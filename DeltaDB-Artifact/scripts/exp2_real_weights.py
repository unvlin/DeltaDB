#!/usr/bin/env python3
"""
VLDB Benchmark (REAL Pretrained MemDelta Weights):
  - Loads real pretrained `writers/qwen3-8b/shared-multitask/seed_42/writer.safetensors`
  - Exp 2A: Checkpoint-Delta MVCC & Dual-Track GDPR Unlearning (Fast-Erase vs Full-Replay vs MVCC)
  - SelectiveWriteGate & DeltaWriter Diagnostics (pi, keep, beta on high-novelty vs redundant/chitchat)
  - Exp 2B: Residual-Triggered Hybrid Spillover Router with REAL pretrained weights

Runs purely on CPU (CUDA_VISIBLE_DEVICES="").
Outputs structured JSON to /tmp/deltadb-work/exp2_real_weights.json.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, "/tmp/deltadb-work/repo")
sys.path.insert(0, "/tmp/deltadb-work/pydeps")

from memdelta.checkpoint import digest as sha256_file, load_writer
from memdelta.state import pack_state, unpack_state
from memdelta.writer import MemDelta, _compare, _subtract

CKPT_PATH = Path("/tmp/deltadb-work/ckpt/writer.safetensors")
OUT_JSON = "/tmp/deltadb-work/exp2_real_weights.json"

ENCODER_LAYERS = 22
READER_LAYERS = 36
SLOTS = 8
D_LATENT = 512
PACKED_STATE_BYTES = ENCODER_LAYERS * SLOTS * D_LATENT * 4  # 360,448 B = 352 KiB
PACKED_STATE_KIB = PACKED_STATE_BYTES / 1024.0


def load_pretrained_memdelta() -> Tuple[MemDelta, Dict[str, Any]]:
    file_sha = sha256_file(CKPT_PATH)
    file_bytes = CKPT_PATH.stat().st_size
    with safe_open(str(CKPT_PATH), framework="pt", device="cpu") as r:
        meta = json.loads((r.metadata() or {}).get("memdelta", "{}"))
        n_keys = len(r.keys())

    compiler_sha = meta["run"]["compiler_sha256"]
    md, run, stage = load_writer(CKPT_PATH, compiler_sha256=compiler_sha, device="cpu")
    md.eval()

    n_params = sum(p.numel() for p in md.parameters())
    weight_stats = {
        "writer_gate_bias_mean": round(float(md.writer.gate.bias.mean().item()), 4),
        "writer_gate_bias_std": round(float(md.writer.gate.bias.std().item()), 4),
        "writer_beta_out_bias": [round(float(x), 4) for x in md.writer.beta_out.bias.tolist()],
        "writer_beta_out_sigmoid_at_bias": [
            round(float(torch.sigmoid(x).item()), 4) for x in md.writer.beta_out.bias
        ],
        "gate_skip_mlp_out_bias": round(float(md.gate.skip_mlp[-1].bias.item()), 4),
        "gate_skip_local_bias": round(float(md.gate.skip_local.bias.item()), 4),
    }

    ckpt_info = {
        "path": str(CKPT_PATH),
        "sha256": file_sha,
        "size_bytes": file_bytes,
        "num_tensors": n_keys,
        "num_parameters": n_params,
        "strict_load": True,
        "header": meta,
        "stage": stage,
        "weight_stats": weight_stats,
    }
    return md, ckpt_info


def generate_sessions(T: int, seed: int = 100, scale: float = 1.0) -> List[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed + T)
    sessions = []
    for _ in range(T):
        q_packed = torch.randn((1, ENCODER_LAYERS, 1, SLOTS, D_LATENT), generator=gen, dtype=torch.float32)
        q_packed = F.normalize(q_packed, dim=-1) * scale
        sessions.append(unpack_state(q_packed, reader_layers=READER_LAYERS))
    return sessions


def slot_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float(), b.float(), dim=-1).mean().item()


def fast_erase(h_T: torch.Tensor, q_k: torch.Tensor) -> torch.Tensor:
    keys = torch.cat((q_k, torch.zeros_like(q_k)), dim=-1)
    strengths = torch.zeros((*q_k.shape[:-1], 2), dtype=q_k.dtype, device=q_k.device)
    strengths[..., 0] = 1.0
    return _subtract(h_T, keys, strengths)


def replay_range(
    md: MemDelta,
    h_init: torch.Tensor | None,
    sessions: List[torch.Tensor],
    start: int,
    skip_idx: int,
) -> torch.Tensor:
    h = h_init
    for t in range(start, len(sessions)):
        if t == skip_idx:
            continue
        h = md.update(h, sessions[t])
    assert h is not None
    return h


def summarize_array(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std()), 5),
        "min": round(float(arr.min()), 5),
        "p10": round(float(np.percentile(arr, 10)), 5),
        "p50": round(float(np.percentile(arr, 50)), 5),
        "p90": round(float(np.percentile(arr, 90)), 5),
        "max": round(float(arr.max()), 5),
    }


def run_exp2a(md: MemDelta) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("Experiment 2A (REAL Pretrained Weights): MVCC & GDPR Unlearning")
    print("=" * 72)

    with torch.no_grad():
        w_sess = generate_sessions(5, seed=999)
        h_w = None
        for s in w_sess:
            h_w = md.update(h_w, s)
        _ = fast_erase(h_w, w_sess[2])
        _ = unpack_state(pack_state(h_w, ENCODER_LAYERS), READER_LAYERS)

    T_list = [50, 100, 200, 500]
    K_list = [10, 25, 50]
    del_fracs = [("early_0.2T", 0.2), ("mid_0.5T", 0.5), ("late_0.8T", 0.8)]

    results_2a: Dict[str, Any] = {
        "config": {
            "encoder_layers": ENCODER_LAYERS,
            "reader_layers": READER_LAYERS,
            "slots": SLOTS,
            "d_latent": D_LATENT,
            "packed_state_bytes": PACKED_STATE_BYTES,
            "packed_state_kib": PACKED_STATE_KIB,
            "T_list": T_list,
            "K_list": K_list,
            "deletion_positions": [f for _, f in del_fracs],
            "torch_threads": torch.get_num_threads(),
        },
        "by_T": [],
        "detailed_deletions": [],
    }

    with torch.no_grad():
        for T in T_list:
            sessions = generate_sessions(T, seed=2026)

            needed_ckpts = set()
            for K in K_list:
                for c in range(K, T, K):
                    needed_ckpts.add(c)

            ckpts_packed: Dict[int, torch.Tensor] = {}
            h = None
            pi_trace: List[float] = []
            t_ingest0 = time.perf_counter()
            for t in range(T):
                if t in needed_ckpts:
                    ckpts_packed[t] = pack_state(h, encoder_layers=ENCODER_LAYERS).clone()
                h, pi = md.step(h, sessions[t])
                if t > 0:
                    pi_trace.append(float(pi.mean().item()))
            t_ingest1 = time.perf_counter()
            h_T = h
            ingest_ms_per_session = (t_ingest1 - t_ingest0) * 1000.0 / T

            sample_ckpt = next(iter(ckpts_packed.values()))
            assert sample_ckpt.numel() * sample_ckpt.element_size() == PACKED_STATE_BYTES

            full_latencies = []
            fe_latencies = []
            fe_cos_del_before = []
            fe_cos_del_after = []
            fe_cos_other_before = []
            fe_cos_other_after = []
            fe_rel_l2_exact = []
            fe_l2_exact = []
            fe_norm_ratio = []

            mvcc_latencies: Dict[int, List[float]] = {K: [] for K in K_list}
            mvcc_replayed: Dict[int, List[int]] = {K: [] for K in K_list}
            mvcc_max_diffs: Dict[int, List[float]] = {K: [] for K in K_list}

            for label, frac in del_fracs:
                k = int(round(frac * T))
                k = max(1, min(T - 2, k))
                q_k = sessions[k]

                other_indices = [
                    idx for idx in np.linspace(0, T - 1, 12, dtype=int).tolist()
                    if idx != k
                ][:10]

                # 1. Full-Replay
                t0 = time.perf_counter()
                h_exact = replay_range(md, None, sessions, start=0, skip_idx=k)
                t1 = time.perf_counter()
                full_ms = (t1 - t0) * 1000.0
                full_latencies.append(full_ms)

                # 2. Fast-Erase
                t0 = time.perf_counter()
                for _ in range(20):
                    h_fe = fast_erase(h_T, q_k)
                t1 = time.perf_counter()
                fe_ms = (t1 - t0) * 1000.0 / 20.0
                fe_latencies.append(fe_ms)

                cos_del_b = slot_cosine(h_T, q_k)
                cos_del_a = slot_cosine(h_fe, q_k)
                cos_oth_b = float(np.mean([slot_cosine(h_T, sessions[j]) for j in other_indices]))
                cos_oth_a = float(np.mean([slot_cosine(h_fe, sessions[j]) for j in other_indices]))
                norm_ratio = float(h_fe.norm().item() / max(h_T.norm().item(), 1e-12))
                l2_to_exact = float((h_fe - h_exact).norm().item())
                rel_l2_to_exact = float(l2_to_exact / max(h_exact.norm().item(), 1e-12))

                fe_cos_del_before.append(cos_del_b)
                fe_cos_del_after.append(cos_del_a)
                fe_cos_other_before.append(cos_oth_b)
                fe_cos_other_after.append(cos_oth_a)
                fe_norm_ratio.append(norm_ratio)
                fe_l2_exact.append(l2_to_exact)
                fe_rel_l2_exact.append(rel_l2_to_exact)

                # 3. Checkpoint-Delta MVCC
                mvcc_pos_detail = {}
                for K in K_list:
                    c = (k // K) * K
                    t0 = time.perf_counter()
                    h_c = None if c == 0 else unpack_state(ckpts_packed[c], reader_layers=READER_LAYERS)
                    h_mvcc = replay_range(md, h_c, sessions, start=c, skip_idx=k)
                    t1 = time.perf_counter()
                    mvcc_ms = (t1 - t0) * 1000.0
                    max_diff = float((h_mvcc - h_exact).abs().max().item())
                    replayed_cnt = T - c - 1

                    mvcc_latencies[K].append(mvcc_ms)
                    mvcc_replayed[K].append(replayed_cnt)
                    mvcc_max_diffs[K].append(max_diff)
                    mvcc_pos_detail[str(K)] = {
                        "checkpoint_c": c,
                        "replayed_sessions": replayed_cnt,
                        "latency_ms": round(mvcc_ms, 3),
                        "speedup_vs_full": round(full_ms / max(mvcc_ms, 1e-6), 2),
                        "max_abs_diff": max_diff,
                    }

                results_2a["detailed_deletions"].append({
                    "T": T,
                    "position": label,
                    "k": k,
                    "full_replay_ms": round(full_ms, 3),
                    "fast_erase_ms": round(fe_ms, 4),
                    "fast_erase_speedup": round(full_ms / max(fe_ms, 1e-6), 1),
                    "cos_del_before": round(cos_del_b, 5),
                    "cos_del_after": round(cos_del_a, 6),
                    "cos_other_before": round(cos_oth_b, 5),
                    "cos_other_after": round(cos_oth_a, 5),
                    "norm_ratio": round(norm_ratio, 6),
                    "l2_dist_to_exact": round(l2_to_exact, 4),
                    "rel_l2_err_to_exact": round(rel_l2_to_exact, 5),
                    "mvcc_by_K": mvcc_pos_detail,
                })

            avg_full_ms = float(np.mean(full_latencies))
            avg_fe_ms = float(np.mean(fe_latencies))
            raw_kv_mib = T * 512.0 * 144.0 / 1024.0
            lora_ckpt_mib = 18.0

            mvcc_summary = {}
            for K in K_list:
                n_ckpts = T // K
                storage_mib = n_ckpts * PACKED_STATE_KIB / 1024.0
                avg_mvcc_ms = float(np.mean(mvcc_latencies[K]))
                mvcc_summary[str(K)] = {
                    "K": K,
                    "n_checkpoints": n_ckpts,
                    "storage_kib": round(n_ckpts * PACKED_STATE_KIB, 1),
                    "storage_mib": round(storage_mib, 3),
                    "vs_raw_kv_compression": round(raw_kv_mib / max(storage_mib, 1e-6), 1),
                    "vs_lora_ckpt_mib": round(n_ckpts * lora_ckpt_mib, 1),
                    "avg_replayed_sessions": round(float(np.mean(mvcc_replayed[K])), 1),
                    "avg_latency_ms": round(avg_mvcc_ms, 3),
                    "avg_speedup_vs_full": round(avg_full_ms / max(avg_mvcc_ms, 1e-6), 2),
                    "late_0.8T_speedup": round(full_latencies[2] / max(mvcc_latencies[K][2], 1e-6), 2),
                    "max_abs_diff": float(max(mvcc_max_diffs[K])),
                }

            other_before_mean = float(np.mean(fe_cos_other_before))
            other_after_mean = float(np.mean(fe_cos_other_after))
            other_ret_pct = (
                round(100.0 * other_after_mean / other_before_mean, 2)
                if abs(other_before_mean) > 1e-9
                else 100.0
            )

            fe_summary = {
                "avg_latency_ms": round(avg_fe_ms, 4),
                "avg_speedup_vs_full": round(avg_full_ms / max(avg_fe_ms, 1e-6), 1),
                "cos_del_before": round(float(np.mean(fe_cos_del_before)), 5),
                "cos_del_after": round(float(np.mean(fe_cos_del_after)), 6),
                "cos_other_before": round(other_before_mean, 5),
                "cos_other_after": round(other_after_mean, 5),
                "other_retention_pct": other_ret_pct,
                "avg_norm_ratio": round(float(np.mean(fe_norm_ratio)), 6),
                "avg_l2_dist_to_exact": round(float(np.mean(fe_l2_exact)), 4),
                "avg_rel_l2_err_to_exact": round(float(np.mean(fe_rel_l2_exact)), 5),
            }

            row = {
                "T": T,
                "ingest_ms_per_session": round(ingest_ms_per_session, 3),
                "ingest_pi_mean": round(float(np.mean(pi_trace)), 5),
                "full_replay_avg_ms": round(avg_full_ms, 3),
                "fast_erase": fe_summary,
                "raw_kv_mib": round(raw_kv_mib, 1),
                "mvcc_by_K": mvcc_summary,
            }
            results_2a["by_T"].append(row)

            m25 = mvcc_summary["25"]
            print(
                f"T={T:3d} | pi={row['ingest_pi_mean']:.4f} | Full={avg_full_ms:7.1f} ms | "
                f"FastErase={avg_fe_ms:.3f} ms ({fe_summary['avg_speedup_vs_full']:6.1f}x, "
                f"cos_del {fe_summary['cos_del_before']:.4f}->{fe_summary['cos_del_after']:.5f}, "
                f"other_ret={fe_summary['other_retention_pct']:.2f}%, relL2={fe_summary['avg_rel_l2_err_to_exact']:.4f}) | "
                f"MVCC(K=25)={m25['avg_latency_ms']:6.1f} ms ({m25['avg_speedup_vs_full']:.2f}x, "
                f"diff={m25['max_abs_diff']:.1e}, {m25['storage_mib']:.2f} MiB)"
            )

    return results_2a


def run_gate_diagnostics(md: MemDelta) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("Pretrained SelectiveWriteGate & DeltaWriter Diagnostics")
    print("=" * 72)

    with torch.no_grad():
        regimes_by_scale: Dict[str, Any] = {}
        for scale_name, scale_val in [("unit_norm_rms0.044", 1.0), ("std_norm_rms1.0", float(np.sqrt(D_LATENT)))]:
            base_sessions = generate_sessions(30, seed=1234, scale=scale_val)
            h = None
            for s in base_sessions:
                h = md.update(h, s)
            assert h is not None

            probe_gen = generate_sessions(40, seed=5678, scale=scale_val)
            h_unit = F.normalize(h, dim=-1) * scale_val
            last_q = base_sessions[-1]

            categories = {
                "high_novelty_orthogonal": [q for q in probe_gen],
                "high_novelty_salient_1.5x": [q * 1.5 for q in probe_gen],
                "redundant_exact_repeat_state": [h_unit for _ in range(40)],
                "redundant_near_dup_90pct": [
                    F.normalize(0.90 * h_unit + 0.10 * q, dim=-1) * scale_val for q in probe_gen
                ],
                "redundant_repeat_prev_turn": [
                    F.normalize(0.95 * last_q + 0.05 * q, dim=-1) * scale_val for q in probe_gen
                ],
                "low_energy_chitchat_0.2x": [q * 0.2 for q in probe_gen],
            }

            cat_stats = {}
            for cname, q_list in categories.items():
                pi_means = []
                delta_norms = []
                beta_means = []
                for q in q_list:
                    cand = md.writer(h, q)
                    pi = md.gate(h, q, cand)
                    h_new = (1 - pi) * h + pi * cand
                    pi_means.append(float(pi.mean().item()))
                    delta_norms.append(float((h_new - h).norm().item() / (h.norm().item() + 1e-6)))
                    q_norm, _, feats = _compare(h, q)
                    u = F.gelu(md.writer.in_proj(feats.to(q)))
                    beta = md.writer.beta_out(u).sigmoid()
                    beta_means.append(float(beta.mean().item()))
                cat_stats[cname] = {
                    "pi": summarize_array(pi_means),
                    "delta_norm": summarize_array(delta_norms),
                    "beta_mean": round(float(np.mean(beta_means)), 5),
                }
                print(
                    f"[{scale_name}] {cname:30s} | "
                    f"pi: mean={cat_stats[cname]['pi']['mean']:.4f} (p10={cat_stats[cname]['pi']['p10']:.4f}, p90={cat_stats[cname]['pi']['p90']:.4f}) | "
                    f"delta_norm={cat_stats[cname]['delta_norm']['mean']:.4f} | beta={cat_stats[cname]['beta_mean']:.4f}"
                )
            regimes_by_scale[scale_name] = cat_stats

    return regimes_by_scale


EXACT_ENTITY_RE = re.compile(
    r"(?:"
    r"\b(?:ORD|INV|FLT|ACCT|CONF|TKT|CASE|RM)-[A-Z0-9-]{3,}\b"
    r"|\b20\d{2}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}:\d{2}(?:\s?(?:AM|PM))?\b"
    r"|\$\d[\d,]*(?:\.\d{2})?\b"
    r"|\b\d{4,}\b"
    r")"
)


def make_exact_fact_record(idx: int) -> Tuple[str, str, str]:
    kind = idx % 5
    month = (idx % 12) + 1
    day = (idx % 28) + 1
    hour = 8 + (idx % 12)
    minute = (idx * 7) % 60
    amount = 45 + (idx * 17) % 4950
    cents = (idx * 13) % 100
    if kind == 0:
        key = f"ORD-{idx:06d}"
        text = f"User placed order {key} on 2026-{month:02d}-{day:02d} totaling ${amount:,}.{cents:02d}."
        query = f"What is the total and date for order {key}?"
    elif kind == 1:
        key = f"FLT-{1000 + idx}"
        text = f"Booked flight {key} departing 2026-{month:02d}-{day:02d} at {hour:02d}:{minute:02d} CONF-{(idx*31)%999999:06d}."
        query = f"departure schedule for flight {key}"
    elif kind == 2:
        key = f"INV-2026-{idx:05d}"
        text = f"Vendor invoice {key} due 2026-{month:02d}-{day:02d} amount ${amount:,}.{cents:02d} ACCT-{1000 + (idx % 9000)}."
        query = f"invoice {key} billing amount due date"
    elif kind == 3:
        key = f"TKT-{idx:06d}"
        text = f"Support ticket {key} escalated on 2026-{month:02d}-{day:02d} at {hour:02d}:{minute:02d} code {4000 + (idx % 5000)}."
        query = f"cluster failure details for ticket {key}"
    else:
        key = f"RM-{1000 + idx}"
        text = f"Scheduled architecture review in room {key} on 2026-{month:02d}-{day:02d} at {hour:02d}:{minute:02d} cap ${amount:,}.{cents:02d}."
        query = f"architecture review schedule in room {key}"
    return text, query, key


def make_conversational_turn(idx: int) -> str:
    templates = [
        "User prefers concise bullet-point technical summaries over long prose explanations.",
        "User likes dark-mode terminal themes and keyboard-driven workflows for daily coding.",
        "User generally favors Rust and Python for systems prototyping and avoids verbose boilerplate.",
        "User asked to keep tone direct, analytical, and focused on latency-memory tradeoffs.",
        "User enjoys trail running on weekends and prefers pour-over coffee in the morning.",
    ]
    return templates[idx % len(templates)] + f" (context variant {idx % 17})"


def eval_router_rule(routed: List[bool], gt: np.ndarray) -> Dict[str, Any]:
    tp = sum(1 for r, g in zip(routed, gt) if r and g)
    fp = sum(1 for r, g in zip(routed, gt) if r and not g)
    fn = sum(1 for r, g in zip(routed, gt) if not r and g)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "spilled_turns": int(sum(routed)),
        "spillover_rate_pct": round(100.0 * sum(routed) / len(routed), 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def run_exp2b(md: MemDelta) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("Experiment 2B (REAL Pretrained Weights): Residual-Triggered Spillover Router")
    print("=" * 72)

    n_stream = 500
    rng = np.random.default_rng(42)
    is_exact_fact = np.zeros(n_stream, dtype=bool)
    fact_indices = rng.choice(n_stream, size=int(0.15 * n_stream), replace=False)
    is_exact_fact[fact_indices] = True

    sessions = generate_sessions(n_stream, seed=777)

    h = None
    pi_scores: List[float] = []
    delta_norms: List[float] = []
    entity_flags: List[bool] = []
    router_latencies_ms: List[float] = []

    with torch.no_grad():
        for i in range(n_stream):
            if is_exact_fact[i]:
                text, _, _ = make_exact_fact_record(i)
                q_t = sessions[i] * 1.35
            else:
                text = make_conversational_turn(i)
                if h is not None:
                    h_unit = F.normalize(h, dim=-1)
                    q_t = F.normalize(0.4 * h_unit + 0.6 * sessions[i], dim=-1)
                else:
                    q_t = sessions[i]

            t0 = time.perf_counter()
            h_new, pi = md.step(h, q_t)
            pi_mean = float(pi.mean().item())
            if h is None:
                delta_norm = 1.0
            else:
                delta_norm = float((h_new - h).norm().item() / (h.norm().item() + 1e-6))
            has_ent = bool(EXACT_ENTITY_RE.search(text))
            t1 = time.perf_counter()

            h = h_new
            pi_scores.append(pi_mean)
            delta_norms.append(delta_norm)
            entity_flags.append(has_ent)
            router_latencies_ms.append((t1 - t0) * 1000.0)

    pi_exact = [p for p, g in zip(pi_scores, is_exact_fact) if g]
    pi_conv = [p for p, g in zip(pi_scores, is_exact_fact) if not g]
    dn_exact = [d for d, g in zip(delta_norms, is_exact_fact) if g]
    dn_conv = [d for d, g in zip(delta_norms, is_exact_fact) if not g]

    routed_legacy = [
        e or (p > 0.14 and d > 0.08)
        for e, p, d in zip(entity_flags, pi_scores, delta_norms)
    ]
    tau_pi = float(np.percentile(pi_scores[1:], 90))
    tau_dn = float(np.percentile(delta_norms[1:], 90))
    routed_adaptive = [
        e or (p > tau_pi and d > tau_dn)
        for e, p, d in zip(entity_flags, pi_scores, delta_norms)
    ]
    tau_pi85 = float(np.percentile(pi_scores[1:], 85))
    tau_dn85 = float(np.percentile(delta_norms[1:], 85))
    routed_residual_only = [
        (p > tau_pi85 and d > tau_dn85)
        for p, d in zip(pi_scores, delta_norms)
    ]

    summary = {
        "n_stream_turns": n_stream,
        "true_exact_fact_turns": int(is_exact_fact.sum()),
        "pi_exact_facts": summarize_array(pi_exact),
        "pi_conversational": summarize_array(pi_conv),
        "delta_norm_exact_facts": summarize_array(dn_exact),
        "delta_norm_conversational": summarize_array(dn_conv),
        "memdelta_plus_router_mean_ms": round(float(np.mean(router_latencies_ms)), 3),
        "memdelta_plus_router_p95_ms": round(float(np.percentile(router_latencies_ms, 95)), 3),
        "policy_legacy_or_entity": eval_router_rule(routed_legacy, is_exact_fact),
        "policy_adaptive_p90_or_entity": {
            "tau_pi_p90": round(tau_pi, 5),
            "tau_delta_norm_p90": round(tau_dn, 5),
            **eval_router_rule(routed_adaptive, is_exact_fact),
        },
        "policy_residual_only_p85": {
            "tau_pi_p85": round(tau_pi85, 5),
            "tau_delta_norm_p85": round(tau_dn85, 5),
            **eval_router_rule(routed_residual_only, is_exact_fact),
        },
    }

    print(
        f"Exact facts: pi={summary['pi_exact_facts']['mean']:.4f}, delta_norm={summary['delta_norm_exact_facts']['mean']:.4f} | "
        f"Conv: pi={summary['pi_conversational']['mean']:.4f}, delta_norm={summary['delta_norm_conversational']['mean']:.4f}"
    )
    for pname in ["policy_legacy_or_entity", "policy_adaptive_p90_or_entity", "policy_residual_only_p85"]:
        r = summary[pname]
        print(
            f"  {pname:30s}: spill={r['spillover_rate_pct']:5.1f}% | "
            f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}"
        )
    print(
        f"  MemDelta+Router latency: mean={summary['memdelta_plus_router_mean_ms']:.2f} ms/turn "
        f"(p95={summary['memdelta_plus_router_p95_ms']:.2f} ms)"
    )

    return summary


def main() -> None:
    torch.set_num_threads(4)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    t0 = time.perf_counter()
    md, ckpt_info = load_pretrained_memdelta()
    print(f"Loaded REAL pretrained MemDelta: {ckpt_info['num_parameters']:,} params, stage={ckpt_info['stage']}, steps={ckpt_info['header']['steps']}")
    print(f"Weight stats: {ckpt_info['weight_stats']}")

    res_2a = run_exp2a(md)
    res_gate = run_gate_diagnostics(md)
    res_2b = run_exp2b(md)
    t1 = time.perf_counter()

    payload = {
        "meta": {
            "host": os.uname().nodename,
            "device": "cpu",
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "total_wall_seconds": round(t1 - t0, 2),
        },
        "checkpoint": ckpt_info,
        "exp2a_mvcc_unlearning_real_weights": res_2a,
        "pretrained_gate_diagnostics": res_gate,
        "exp2b_spillover_router_real_weights": res_2b,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.chmod(OUT_JSON, 0o600)
    print(f"\nSaved structured results to {OUT_JSON} in {t1 - t0:.2f}s.")


if __name__ == "__main__":
    main()
