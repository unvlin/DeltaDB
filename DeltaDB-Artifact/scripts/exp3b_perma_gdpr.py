#!/usr/bin/env python3
"""
Exp 3B-Clean: Clean E2E GDPR Unlearning on PERMA (clean_sd) with ZERO system-prompt leakage.

Uses pretrained Qwen3-8B + MemDelta Compiler + Writer (shared_multitask/seed_42).
Each user history consists of chronologically ordered, single-domain user/assistant sessions
(strictly ZERO system messages). Deleting session k removes the ONLY session containing
domain k preferences, while all other domains j != k remain intact.

Outputs structured JSON to /tmp/deltadb-work/exp3b_perma_gdpr.json.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/tmp/deltadb-work/repo")
sys.path.insert(0, "/tmp/deltadb-work/pydeps")

from memdelta._compiler import CompilerModel
from memdelta.checkpoint import digest as sha256_file, load_writer
from memdelta.writer import MemDelta, _subtract

WORK_DIR = Path("/tmp/deltadb-work")
ASSETS_DIR = WORK_DIR / "assets"
COMPILER_PATH = ASSETS_DIR / "compiler" / "pytorch_model.bin"
WRITER_PATH = WORK_DIR / "ckpt" / "writer.safetensors"
BASE_MODEL_DIR = ASSETS_DIR / "qwen3-8b"
CTX_ENCODER_DIR = ASSETS_DIR / "modernbert"
PERMA_DIR = ASSETS_DIR / "perma"
OUT_JSON = WORK_DIR / "exp3b_perma_gdpr.json"

MAX_CONTEXT_TOKENS = 4096
MVCC_STRIDE_K3 = 3
MVCC_STRIDE_K5 = 5
MAX_RETAIN_PER_CASE = 4


def option_label(idx: int) -> str:
    return chr(ord("A") + idx)


def label_token_id(tokenizer, label: str) -> int:
    for val in (label, " " + label):
        ids = tokenizer.encode(val, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    raise ValueError(f"MCQ label is not one token: {label!r}")


def build_question_prompt(question: str, options: List[str]) -> str:
    labels = [option_label(i) for i in range(len(options))]
    rendered = "\n".join(f"{lbl}. {opt}" for lbl, opt in zip(labels, options))
    return (
        "Answer the multiple-choice question using the user memory.\n\n"
        f"Question: {question}\n\n"
        f"Options:\n{rendered}\n\n"
        f"Answer with the letter only ({labels[0]}-{labels[-1]})."
    )


def render_prompt_ids(tokenizer, prompt: str, device: torch.device) -> torch.Tensor:
    messages = [{"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    if isinstance(encoded, torch.Tensor):
        return encoded.to(device)
    if hasattr(encoded, "input_ids"):
        return encoded.input_ids.to(device)
    return encoded["input_ids"].to(device)


def render_perma_session(user_id: str, seg_idx: int, topic: str, timestamp: str, turns: List[Dict[str, Any]]) -> str:
    """Official RPMem CanonicalSession rendering format (strictly user/assistant only)."""
    role_labels = {
        "user": "User Message",
        "assistant": "Assistant Message",
    }
    lines = [
        f"[Session | id=perma:{user_id}:session-{seg_idx:03d} | source=perma | domain={topic} | time={timestamp}]"
    ]
    for msg_idx, turn in enumerate(turns):
        role = str(turn.get("role", "")).lower()
        assert role in ("user", "assistant"), f"Unexpected non-dialogue role {role!r} in PERMA session!"
        content = str(turn.get("content", "")).strip()
        if not content:
            continue
        lines.append(f"[{role_labels[role]} | id=e{msg_idx:04d}]")
        lines.append(content)
    return "\n".join(lines).strip()


def parse_perma_options(raw_options: str) -> List[str]:
    parts = re.split(r"\n(?=[A-Z]: )", raw_options.strip())
    return [re.sub(r"^[A-Z]:\s*", "", p).strip() for p in parts]


def fast_erase(h_T: torch.Tensor, q_k: torch.Tensor) -> torch.Tensor:
    keys = torch.cat((q_k, torch.zeros_like(q_k)), dim=-1)
    strengths = torch.zeros((*q_k.shape[:-1], 2), dtype=q_k.dtype, device=q_k.device)
    strengths[..., 0] = 1.0
    return _subtract(h_T, keys, strengths)


@torch.inference_mode()
def rollout_writer(
    writer: MemDelta,
    seg_embs: List[torch.Tensor],
    h_init: Optional[torch.Tensor] = None,
    start: int = 0,
    skip_idx: Optional[int] = None,
) -> torch.Tensor:
    h = h_init
    for t in range(start, len(seg_embs)):
        if skip_idx is not None and t == skip_idx:
            continue
        h = writer.update(h, seg_embs[t])
    assert h is not None
    return h


@torch.inference_mode()
def score_mcq(
    compiler: CompilerModel,
    tokenizer,
    label_ids: List[int],
    question: str,
    options: List[str],
    gold_idx: int,
) -> Dict[str, Any]:
    prompt = build_question_prompt(question, options)
    input_ids = render_prompt_ids(tokenizer, prompt, compiler.device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = compiler.base_model(input_ids=input_ids, use_cache=False)
    logits = out.logits[0, -1].float()
    c_ids = label_ids[: len(options)]
    choice_logits = logits[c_ids]
    log_probs = F.log_softmax(choice_logits, dim=-1)
    pred_idx = int(choice_logits.argmax().item())
    gold_logp = float(log_probs[gold_idx].item())
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return {
        "pred": pred_idx,
        "gold": gold_idx,
        "correct": pred_idx == gold_idx,
        "gold_logp": gold_logp,
        "prompt_tokens": int(input_ids.shape[-1]),
        "llm_ms": (t1 - t0) * 1000.0,
    }


def latency_stats(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(arr.max()), 4),
    }


def load_perma_clean_users() -> List[Dict[str, Any]]:
    users_data: List[Dict[str, Any]] = []
    tasks_root = PERMA_DIR / "tasks"
    eval_root = PERMA_DIR / "evaluation"

    for user_dir in sorted(tasks_root.iterdir()):
        if not user_dir.is_dir():
            continue
        uid = user_dir.name
        task_file = user_dir / "input_data_c.json"
        if not task_file.exists():
            continue
        raw = json.loads(task_file.read_text(encoding="utf-8"))
        t1_tasks = [t for t in raw.get("overall", []) if int(t.get("type", 0)) == 1]

        seen_topics = set()
        entries = []
        for t in t1_tasks:
            tid = t["task_id"]
            aff = t.get("affinity_links", [])
            if len(aff) != 1:
                continue
            topic = t["topic"][0] if isinstance(t.get("topic"), list) else str(t.get("topic", "general"))
            if topic in seen_topics:
                continue
            aff_idx = int(aff[0]["index"])
            turns = aff[0]["value"]
            ts = (
                str(t["context"][aff_idx][1])
                if aff_idx < len(t["context"]) and len(t["context"][aff_idx]) > 1
                else f"idx_{aff_idx:03d}"
            )
            meta_p = eval_root / uid / "meta" / "overall" / f"{tid}_1.json"
            if not meta_p.exists():
                continue
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            options = parse_perma_options(meta["options"])
            gold_letter = meta["gold_label"].strip()
            gold_idx = ord(gold_letter) - ord("A")
            assert 0 <= gold_idx < len(options), f"Invalid gold {gold_letter} for {uid}/{tid}"

            seen_topics.add(topic)
            entries.append({
                "timestamp": ts,
                "orig_idx": aff_idx,
                "task_id": tid,
                "topic": topic,
                "turns": turns,
                "question": meta["question"].strip(),
                "options": options,
                "gold_idx": gold_idx,
                "instance_id": f"{uid}:{tid}",
            })

        if len(entries) < 4:
            continue
        entries.sort(key=lambda x: (x["timestamp"], x["orig_idx"]))
        for seg_idx, ent in enumerate(entries):
            ent["seg_idx"] = seg_idx
            ent["text"] = render_perma_session(uid, seg_idx, ent["topic"], ent["timestamp"], ent["turns"])
        users_data.append({
            "user_id": uid,
            "sessions": entries,
        })
    return users_data


def main() -> None:
    t_start = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Exp3B-PERMA] GPU: {gpu_name} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")

    compiler_sha = sha256_file(COMPILER_PATH)
    writer, run_meta, stage = load_writer(WRITER_PATH, compiler_sha256=compiler_sha, device=device)
    print(
        f"[Exp3B-PERMA] Writer: benchmark={run_meta.benchmark}, seed={run_meta.seed}, "
        f"stage={stage}, gated={writer.gate is not None}"
    )

    t_load0 = time.perf_counter()
    compiler = CompilerModel.from_checkpoint(
        str(COMPILER_PATH),
        device=str(device),
        use_flash_attn=False,
        base_model_path=str(BASE_MODEL_DIR),
        ctx_encoder_path=str(CTX_ENCODER_DIR),
    )
    tokenizer = compiler.get_tokenizer()
    label_ids = [label_token_id(tokenizer, option_label(i)) for i in range(8)]
    print(f"[Exp3B-PERMA] Loaded Qwen3-8B + Compiler in {time.perf_counter() - t_load0:.1f}s | A-H IDs={label_ids}")

    users_data = load_perma_clean_users()
    total_sessions = sum(len(u["sessions"]) for u in users_data)
    print(f"[Exp3B-PERMA] Loaded {len(users_data)} PERMA clean_sd users, {total_sessions} unique-domain sessions (ZERO system prompts).")

    user_cache: Dict[str, Dict[str, Any]] = {}
    all_base_correct = 0
    all_vanilla_correct = 0
    all_q_total = 0

    for u in users_data:
        uid = u["user_id"]
        sessions = u["sessions"]
        seg_embs: List[torch.Tensor] = []
        for seg in sessions:
            emb = compiler.encode_session(seg["text"], max_tokens=MAX_CONTEXT_TOKENS)
            seg_embs.append(emb)

        # Warmup writer once on first user
        if not user_cache:
            _ = writer.update(None, seg_embs[0])
            torch.cuda.synchronize()

        ckpts_k3: Dict[int, Optional[torch.Tensor]] = {0: None}
        ckpts_k5: Dict[int, Optional[torch.Tensor]] = {0: None}
        state = None
        for idx, emb in enumerate(seg_embs):
            state = writer.update(state, emb)
            if (idx + 1) % MVCC_STRIDE_K3 == 0:
                ckpts_k3[idx + 1] = state.detach().clone()
            if (idx + 1) % MVCC_STRIDE_K5 == 0:
                ckpts_k5[idx + 1] = state.detach().clone()
        assert state is not None

        # Score Base Qwen3-8B (No Memory)
        compiler.reset()
        base_preds = {}
        for seg in sessions:
            r = score_mcq(compiler, tokenizer, label_ids, seg["question"], seg["options"], seg["gold_idx"])
            base_preds[seg["instance_id"]] = r
            all_base_correct += int(r["correct"])
            all_q_total += 1

        # Score Before-Delete (Vanilla MemDelta)
        compiler.apply_memory(state)
        vanilla_preds = {}
        for seg in sessions:
            r = score_mcq(compiler, tokenizer, label_ids, seg["question"], seg["options"], seg["gold_idx"])
            vanilla_preds[seg["instance_id"]] = r
            all_vanilla_correct += int(r["correct"])
        compiler.reset()

        u_base = sum(int(base_preds[s["instance_id"]]["correct"]) for s in sessions)
        u_van = sum(int(vanilla_preds[s["instance_id"]]["correct"]) for s in sessions)
        print(
            f"  {uid:8s} (N={len(sessions):2d} domains): "
            f"Base={u_base:2d}/{len(sessions):2d} ({100.0*u_base/len(sessions):5.1f}%) | "
            f"Before-Delete MemDelta={u_van:2d}/{len(sessions):2d} ({100.0*u_van/len(sessions):5.1f}%)"
        )

        user_cache[uid] = {
            "sessions": sessions,
            "seg_embs": seg_embs,
            "state_full": state,
            "ckpts_k3": ckpts_k3,
            "ckpts_k5": ckpts_k5,
            "base_preds": base_preds,
            "vanilla_preds": vanilla_preds,
        }

    print(
        f"\n[Exp3B-PERMA] Overall pre-deletion accuracy (N={all_q_total}): "
        f"Base Qwen3-8B={100.0*all_base_correct/all_q_total:.2f}% ({all_base_correct}/{all_q_total}) | "
        f"Before-Delete MemDelta={100.0*all_vanilla_correct/all_q_total:.2f}% ({all_vanilla_correct}/{all_q_total})"
    )

    # Build deletion cases: every (user, session k) where Before-Delete answers q_k correctly
    deletion_cases: List[Dict[str, Any]] = []
    for uid, uc in user_cache.items():
        sessions = uc["sessions"]
        correct_segs = [s for s in sessions if uc["vanilla_preds"][s["instance_id"]]["correct"]]
        if len(correct_segs) < 2:
            continue
        for seg in correct_segs:
            k = seg["seg_idx"]
            retain_pool = [s for s in correct_segs if s["seg_idx"] != k]
            # Pick up to MAX_RETAIN_PER_CASE evenly spaced retain questions
            if len(retain_pool) > MAX_RETAIN_PER_CASE:
                step = len(retain_pool) / MAX_RETAIN_PER_CASE
                retain_qs = [retain_pool[int(i * step)] for i in range(MAX_RETAIN_PER_CASE)]
            else:
                retain_qs = retain_pool
            deletion_cases.append({
                "user_id": uid,
                "delete_seg_k": k,
                "topic": seg["topic"],
                "num_segments": len(sessions),
                "base_correct_on_forget": uc["base_preds"][seg["instance_id"]]["correct"],
                "forget_qs": [seg],
                "retain_qs": retain_qs,
            })

    n_forget_total = sum(len(c["forget_qs"]) for c in deletion_cases)
    n_retain_total = sum(len(c["retain_qs"]) for c in deletion_cases)
    n_mem_dep = sum(1 for c in deletion_cases if not c["base_correct_on_forget"])
    print(
        f"\n[Exp3B-PERMA] Running {len(deletion_cases)} DELETE(session_k) events across {len(user_cache)} users: "
        f"{n_forget_total} Forget Qs ({n_mem_dep} strictly memory-dependent), {n_retain_total} Retain Qs"
    )

    methods = [
        "base_qwen3_8b_no_memory",
        "before_delete",
        "full_replay",
        "fast_erase",
        "mvcc_checkpoint_delta_k3",
    ]
    agg = {
        m: {
            "forget_correct": 0,
            "forget_total": 0,
            "retain_correct": 0,
            "retain_total": 0,
            "forget_logps": [],
            "retain_logps": [],
            "unlearn_ms": [],
            # Also track strictly memory-dependent subset (Base Qwen3-8B wrong)
            "memdep_forget_correct": 0,
            "memdep_forget_total": 0,
            "memdep_forget_logps": [],
        }
        for m in methods
    }

    fast_erase_cos_list: List[float] = []
    fast_erase_l2_list: List[float] = []
    mvcc_k3_max_diff_list: List[float] = []
    mvcc_k5_max_diff_list: List[float] = []
    mvcc_k5_ms_list: List[float] = []
    mvcc_k3_exact_matches = 0
    mvcc_k3_total_preds = 0
    case_logs: List[Dict[str, Any]] = []

    for ci, case in enumerate(deletion_cases):
        uid = case["user_id"]
        k = case["delete_seg_k"]
        uc = user_cache[uid]
        seg_embs = uc["seg_embs"]
        s_full = uc["state_full"]
        is_memdep = not case["base_correct_on_forget"]

        # 1. Full-Replay (Exact Ground Truth)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_replay = rollout_writer(writer, seg_embs, h_init=None, start=0, skip_idx=k)
        torch.cuda.synchronize()
        t_replay_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Fast-Erase (DeltaWriter._subtract)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_fast = fast_erase(s_full, seg_embs[k])
        torch.cuda.synchronize()
        t_fast_ms = (time.perf_counter() - t0) * 1000.0

        # 3. MVCC Checkpoint-Delta (K=3)
        ckpt_c3 = (k // MVCC_STRIDE_K3) * MVCC_STRIDE_K3
        h_ckpt3 = uc["ckpts_k3"][ckpt_c3]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_mvcc3 = rollout_writer(writer, seg_embs, h_init=h_ckpt3, start=ckpt_c3, skip_idx=k)
        torch.cuda.synchronize()
        t_mvcc3_ms = (time.perf_counter() - t0) * 1000.0

        # Also measure MVCC (K=5) state equivalence & latency
        ckpt_c5 = (k // MVCC_STRIDE_K5) * MVCC_STRIDE_K5
        h_ckpt5 = uc["ckpts_k5"][ckpt_c5]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_mvcc5 = rollout_writer(writer, seg_embs, h_init=h_ckpt5, start=ckpt_c5, skip_idx=k)
        torch.cuda.synchronize()
        t_mvcc5_ms = (time.perf_counter() - t0) * 1000.0

        cos_fast = float(F.cosine_similarity(s_fast.float(), s_replay.float(), dim=-1).mean().item())
        l2_fast = float((s_fast.float() - s_replay.float()).norm().item() / (s_replay.float().norm().item() + 1e-8))
        diff_k3 = float((s_mvcc3.float() - s_replay.float()).abs().max().item())
        diff_k5 = float((s_mvcc5.float() - s_replay.float()).abs().max().item())

        fast_erase_cos_list.append(cos_fast)
        fast_erase_l2_list.append(l2_fast)
        mvcc_k3_max_diff_list.append(diff_k3)
        mvcc_k5_max_diff_list.append(diff_k5)
        mvcc_k5_ms_list.append(t_mvcc5_ms)

        # Record cached Base Qwen3-8B and Before-Delete
        for m_name, cache_key in [
            ("base_qwen3_8b_no_memory", "base_preds"),
            ("before_delete", "vanilla_preds"),
        ]:
            agg[m_name]["unlearn_ms"].append(0.0)
            for q in case["forget_qs"]:
                r = uc[cache_key][q["instance_id"]]
                agg[m_name]["forget_correct"] += int(r["correct"])
                agg[m_name]["forget_total"] += 1
                agg[m_name]["forget_logps"].append(r["gold_logp"])
                if is_memdep:
                    agg[m_name]["memdep_forget_correct"] += int(r["correct"])
                    agg[m_name]["memdep_forget_total"] += 1
                    agg[m_name]["memdep_forget_logps"].append(r["gold_logp"])
            for q in case["retain_qs"]:
                r = uc[cache_key][q["instance_id"]]
                agg[m_name]["retain_correct"] += int(r["correct"])
                agg[m_name]["retain_total"] += 1
                agg[m_name]["retain_logps"].append(r["gold_logp"])

        # Score Full-Replay, Fast-Erase, MVCC K=3 end-to-end on Qwen3-8B
        replay_preds = {}
        mvcc_preds = {}
        for m_name, st, dur_ms in [
            ("full_replay", s_replay, t_replay_ms),
            ("fast_erase", s_fast, t_fast_ms),
            ("mvcc_checkpoint_delta_k3", s_mvcc3, t_mvcc3_ms),
        ]:
            agg[m_name]["unlearn_ms"].append(dur_ms)
            compiler.apply_memory(st)
            for q in case["forget_qs"]:
                r = score_mcq(compiler, tokenizer, label_ids, q["question"], q["options"], q["gold_idx"])
                agg[m_name]["forget_correct"] += int(r["correct"])
                agg[m_name]["forget_total"] += 1
                agg[m_name]["forget_logps"].append(r["gold_logp"])
                if is_memdep:
                    agg[m_name]["memdep_forget_correct"] += int(r["correct"])
                    agg[m_name]["memdep_forget_total"] += 1
                    agg[m_name]["memdep_forget_logps"].append(r["gold_logp"])
                if m_name == "full_replay":
                    replay_preds[("F", q["instance_id"])] = r["pred"]
                elif m_name == "mvcc_checkpoint_delta_k3":
                    mvcc_preds[("F", q["instance_id"])] = r["pred"]
            for q in case["retain_qs"]:
                r = score_mcq(compiler, tokenizer, label_ids, q["question"], q["options"], q["gold_idx"])
                agg[m_name]["retain_correct"] += int(r["correct"])
                agg[m_name]["retain_total"] += 1
                agg[m_name]["retain_logps"].append(r["gold_logp"])
                if m_name == "full_replay":
                    replay_preds[("R", q["instance_id"])] = r["pred"]
                elif m_name == "mvcc_checkpoint_delta_k3":
                    mvcc_preds[("R", q["instance_id"])] = r["pred"]
            compiler.reset()

        for key in replay_preds:
            mvcc_k3_total_preds += 1
            if replay_preds[key] == mvcc_preds[key]:
                mvcc_k3_exact_matches += 1

        case_logs.append({
            "user_id": uid,
            "delete_seg_k": k,
            "topic": case["topic"],
            "num_segments": case["num_segments"],
            "ckpt_c3": ckpt_c3,
            "ckpt_c5": ckpt_c5,
            "base_correct_on_forget": case["base_correct_on_forget"],
            "n_forget": len(case["forget_qs"]),
            "n_retain": len(case["retain_qs"]),
            "full_replay_ms": round(t_replay_ms, 4),
            "fast_erase_ms": round(t_fast_ms, 4),
            "mvcc_k3_ms": round(t_mvcc3_ms, 4),
            "mvcc_k5_ms": round(t_mvcc5_ms, 4),
            "fast_erase_cos_vs_replay": round(cos_fast, 5),
            "mvcc_k3_max_abs_diff": diff_k3,
            "mvcc_k5_max_abs_diff": diff_k5,
        })

        if (ci + 1) % 20 == 0 or (ci + 1) == len(deletion_cases):
            print(f"  Completed {ci + 1}/{len(deletion_cases)} deletion events ({time.perf_counter() - t_start:.1f}s elapsed)")

    # Summarize results
    before_f_logp = float(np.mean(agg["before_delete"]["forget_logps"]))
    before_r_logp = float(np.mean(agg["before_delete"]["retain_logps"]))
    before_md_logp = float(np.mean(agg["before_delete"]["memdep_forget_logps"])) if agg["before_delete"]["memdep_forget_logps"] else 0.0
    replay_mean_ms = float(np.mean(agg["full_replay"]["unlearn_ms"]))

    methods_out: Dict[str, Any] = {}
    print("\n" + "=" * 96)
    print("Exp 3B-Clean Summary (PERMA clean_sd — ZERO system-prompt leakage)")
    print("=" * 96)
    for m_name in methods:
        d = agg[m_name]
        f_acc = 100.0 * d["forget_correct"] / max(d["forget_total"], 1)
        r_acc = 100.0 * d["retain_correct"] / max(d["retain_total"], 1)
        f_lp = float(np.mean(d["forget_logps"]))
        r_lp = float(np.mean(d["retain_logps"]))
        md_acc = 100.0 * d["memdep_forget_correct"] / max(d["memdep_forget_total"], 1)
        md_lp = float(np.mean(d["memdep_forget_logps"])) if d["memdep_forget_logps"] else 0.0
        lat = latency_stats(d["unlearn_ms"])
        speedup = round(replay_mean_ms / lat["mean"], 2) if lat["mean"] > 0 else None
        methods_out[m_name] = {
            "forget_correct": d["forget_correct"],
            "forget_total": d["forget_total"],
            "forget_acc_pct": round(f_acc, 2),
            "forget_mean_gold_logp": round(f_lp, 4),
            "forget_delta_logp": round(f_lp - before_f_logp, 4),
            "memdep_forget_correct": d["memdep_forget_correct"],
            "memdep_forget_total": d["memdep_forget_total"],
            "memdep_forget_acc_pct": round(md_acc, 2),
            "memdep_forget_delta_logp": round(md_lp - before_md_logp, 4),
            "retain_correct": d["retain_correct"],
            "retain_total": d["retain_total"],
            "retain_acc_pct": round(r_acc, 2),
            "retain_mean_gold_logp": round(r_lp, 4),
            "retain_delta_logp": round(r_lp - before_r_logp, 4),
            "unlearn_latency_ms": lat,
            "speedup_vs_full_replay": speedup,
        }
        sp_str = f"{speedup:5.2f}x" if speedup is not None else "  N/A"
        print(
            f"  {m_name:26s} | Forget={f_acc:5.1f}% ({d['forget_correct']:2d}/{d['forget_total']:2d}, dLogP={f_lp-before_f_logp:+.3f}) "
            f"| MemDepForget={md_acc:5.1f}% ({d['memdep_forget_correct']:2d}/{d['memdep_forget_total']:2d}) "
            f"| Retain={r_acc:5.1f}% ({d['retain_correct']:3d}/{d['retain_total']:3d}, dLogP={r_lp-before_r_logp:+.3f}) "
            f"| Lat={lat['mean']:6.3f} ms ({sp_str})"
        )

    mvcc_k5_lat = latency_stats(mvcc_k5_ms_list)
    mvcc_k5_speedup = round(replay_mean_ms / mvcc_k5_lat["mean"], 2) if mvcc_k5_lat["mean"] > 0 else None

    payload = {
        "experiment": "Exp3B_Clean_PERMA_GDPR_Unlearning_No_System_Leakage",
        "dataset": "PERMA clean_sd (type=1 unique-domain single-session histories, 8-way MCQ A-H, zero system prompts)",
        "gpu": gpu_name,
        "compiler_sha256": compiler_sha,
        "writer_meta": {
            "benchmark": run_meta.benchmark,
            "seed": run_meta.seed,
            "stage": stage,
            "gated": writer.gate is not None,
        },
        "pre_deletion_overall": {
            "n_users": len(user_cache),
            "n_total_domain_questions": all_q_total,
            "base_qwen3_8b_acc_pct": round(100.0 * all_base_correct / max(all_q_total, 1), 2),
            "before_delete_memdelta_acc_pct": round(100.0 * all_vanilla_correct / max(all_q_total, 1), 2),
        },
        "n_deletion_events": len(deletion_cases),
        "n_forget_questions": n_forget_total,
        "n_memdep_forget_questions": n_mem_dep,
        "n_retain_questions": n_retain_total,
        "mvcc_k3_vs_full_replay_max_abs_diff": float(max(mvcc_k3_max_diff_list)) if mvcc_k3_max_diff_list else 0.0,
        "mvcc_k3_vs_full_replay_exact_pred_match_pct": round(100.0 * mvcc_k3_exact_matches / max(mvcc_k3_total_preds, 1), 2),
        "mvcc_k3_exact_pred_matches": mvcc_k3_exact_matches,
        "mvcc_k3_total_preds": mvcc_k3_total_preds,
        "mvcc_k5_vs_full_replay_max_abs_diff": float(max(mvcc_k5_max_diff_list)) if mvcc_k5_max_diff_list else 0.0,
        "mvcc_k5_unlearn_latency_ms": mvcc_k5_lat,
        "mvcc_k5_speedup_vs_full_replay": mvcc_k5_speedup,
        "fast_erase_vs_full_replay_mean_cosine": round(float(np.mean(fast_erase_cos_list)), 5),
        "fast_erase_vs_full_replay_mean_rel_l2": round(float(np.mean(fast_erase_l2_list)), 5),
        "methods": methods_out,
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "cases": case_logs,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.chmod(OUT_JSON, 0o600)
    print(f"\n[Exp3B-PERMA] Saved {OUT_JSON} in {payload['total_runtime_sec']:.1f}s")
    print(f"  MVCC K=3 max_abs_diff vs Full-Replay: {payload['mvcc_k3_vs_full_replay_max_abs_diff']:.3e}")
    print(f"  MVCC K=3 exact prediction match:      {payload['mvcc_k3_vs_full_replay_exact_pred_match_pct']:.2f}% ({mvcc_k3_exact_matches}/{mvcc_k3_total_preds})")
    print(f"  MVCC K=5 max_abs_diff vs Full-Replay: {payload['mvcc_k5_vs_full_replay_max_abs_diff']:.3e} (lat={mvcc_k5_lat['mean']:.3f} ms, {mvcc_k5_speedup}x)")
    print(f"  Fast-Erase mean cosine vs Full-Replay:{payload['fast_erase_vs_full_replay_mean_cosine']:.5f} (rel L2={payload['fast_erase_vs_full_replay_mean_rel_l2']:.5f})")


if __name__ == "__main__":
    main()
