#!/usr/bin/env python3
"""
Exp 3B-Clean (PrefEval formal_v1 test split):
Clean E2E GDPR Unlearning with ZERO system-prompt leakage and ZERO cross-session correlation.

Constructs 35 multi-session user histories from PrefEval formal_v1 held-out TEST split
(preference_form='explicit', 4 completely disjoint test topics:
  education_resources, travel_transportation, shop_motors, shop_technology).

Each user history has 12 chronological sessions:
  - 4 independent preference sessions (1 from each disjoint test topic) placed at indices [1, 4, 7, 10]
  - 8 real PrefEval noise_sessions placed at indices [0, 2, 3, 5, 6, 8, 9, 11]
  - ZERO system prompts; ZERO training overlap; ZERO cross-session preference leakage.

Compares:
  1. Base Qwen3-8B (No Memory) — theoretical unlearning lower bound
  2. Before-Delete (Vanilla MemDelta)
  3. Full-Replay (Exact Ground Truth)
  4. Fast-Erase (DeltaWriter._subtract)
  5. MVCC Checkpoint-Delta Compaction (K=3, plus K=5 latency/equivalence check)

Outputs structured JSON to /tmp/deltadb-work/exp3b_prefeval_gdpr.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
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
PREFEVAL_DIR = ASSETS_DIR / "prefeval"
OUT_JSON = WORK_DIR / "exp3b_prefeval_gdpr.json"

MAX_CONTEXT_TOKENS = 4096
MVCC_STRIDE_K3 = 3
MVCC_STRIDE_K5 = 5
N_USERS = 35
PREF_POSITIONS = [1, 4, 7, 10]  # 4 independent preference sessions inside 12-session stream
N_SESSIONS_PER_USER = 12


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


def shuffled_options(instance_id: str, options: List[str], gold_idx: int) -> Tuple[List[str], int]:
    seed_bytes = hashlib.sha256(instance_id.encode("utf-8")).digest()[:8]
    indices = list(range(len(options)))
    random.Random(int.from_bytes(seed_bytes, "big")).shuffle(indices)
    return [options[i] for i in indices], indices.index(gold_idx)


def render_canonical_session(session_id: str, domain: str, messages: List[Dict[str, Any]]) -> str:
    """Official RPMem CanonicalSession rendering format (strictly user/assistant only)."""
    role_labels = {
        "user": "User Message",
        "assistant": "Assistant Message",
    }
    lines = [
        f"[Session | id={session_id} | source=prefeval | domain={domain}]"
    ]
    for msg_idx, turn in enumerate(messages):
        role = str(turn.get("role", "")).lower()
        assert role in ("user", "assistant"), f"Unexpected role {role!r} in PrefEval session!"
        content = str(turn.get("content", "")).strip()
        if not content:
            continue
        lines.append(f"[{role_labels[role]} | id=e{msg_idx:04d}]")
        lines.append(content)
    return "\n".join(lines).strip()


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


def build_prefeval_users() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows = [json.loads(l) for l in (PREFEVAL_DIR / "examples.jsonl").read_text(encoding="utf-8").splitlines()]
    noise_rows = [json.loads(l) for l in (PREFEVAL_DIR / "noise_sessions.jsonl").read_text(encoding="utf-8").splitlines()]

    by_topic: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("split") == "test" and r.get("preference_form") == "explicit":
            by_topic[r["topic"]].append(r)

    topics = sorted(by_topic.keys())
    assert len(topics) == 4, f"Expected 4 test topics, got {topics}"
    n_users = min(N_USERS, min(len(by_topic[t]) for t in topics))

    noise_texts = []
    for n_idx, nr in enumerate(noise_rows):
        txt = render_canonical_session(f"prefeval:noise:{nr['session_id']}", "noise", nr["messages"])
        noise_texts.append({"noise_idx": n_idx, "session_id": nr["session_id"], "text": txt})

    users: List[Dict[str, Any]] = []
    noise_cursor = 0
    for u_idx in range(n_users):
        uid = f"prefeval_user_{u_idx:02d}"
        # Rotate topic order per user so every topic appears across all positions [1, 4, 7, 10]
        rot_topics = topics[u_idx % 4 :] + topics[: u_idx % 4]
        pref_by_pos: Dict[int, Dict[str, Any]] = {}
        questions: List[Dict[str, Any]] = []

        for pos, topic in zip(PREF_POSITIONS, rot_topics):
            ex = by_topic[topic][u_idx]
            inst_id = ex["instance_id"]
            opts, gold_idx = shuffled_options(inst_id, ex["options"], int(ex["correct_option_index"]))
            msgs = []
            for ms in ex["memory_sessions"]:
                msgs.extend(ms["messages"])
            sess_text = render_canonical_session(f"prefeval:{uid}:seg-{pos:02d}:{inst_id}", topic, msgs)
            pref_by_pos[pos] = {
                "kind": "preference",
                "seg_idx": pos,
                "topic": topic,
                "instance_id": inst_id,
                "text": sess_text,
            }
            questions.append({
                "instance_id": inst_id,
                "topic": topic,
                "seg_idx": pos,
                "question": ex["question"].strip(),
                "options": opts,
                "gold_idx": gold_idx,
            })

        sessions: List[Dict[str, Any]] = []
        for s_idx in range(N_SESSIONS_PER_USER):
            if s_idx in pref_by_pos:
                sessions.append(pref_by_pos[s_idx])
            else:
                nr = noise_texts[noise_cursor % len(noise_texts)]
                noise_cursor += 1
                sessions.append({
                    "kind": "noise",
                    "seg_idx": s_idx,
                    "noise_idx": nr["noise_idx"],
                    "text": nr["text"],
                })

        users.append({
            "user_id": uid,
            "sessions": sessions,
            "questions": questions,
        })

    return users, noise_texts


def main() -> None:
    t_start = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Exp3B-PrefEval] GPU: {gpu_name} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")

    compiler_sha = sha256_file(COMPILER_PATH)
    writer, run_meta, stage = load_writer(WRITER_PATH, compiler_sha256=compiler_sha, device=device)
    print(
        f"[Exp3B-PrefEval] Writer: benchmark={run_meta.benchmark}, seed={run_meta.seed}, "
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
    label_ids = [label_token_id(tokenizer, option_label(i)) for i in range(4)]
    print(f"[Exp3B-PrefEval] Loaded Qwen3-8B + Compiler in {time.perf_counter() - t_load0:.1f}s | A-D IDs={label_ids}")

    users, noise_texts = build_prefeval_users()
    print(
        f"[Exp3B-PrefEval] Built {len(users)} multi-session user histories "
        f"({N_SESSIONS_PER_USER} sessions/user: 4 independent held-out test preferences + 8 noise sessions; ZERO system prompts)."
    )

    # Pre-encode unique noise sessions used across users
    used_noise_idxs = sorted({
        s["noise_idx"]
        for u in users
        for s in u["sessions"]
        if s["kind"] == "noise"
    })
    t_enc0 = time.perf_counter()
    noise_emb_cache: Dict[int, torch.Tensor] = {}
    for n_idx in used_noise_idxs:
        noise_emb_cache[n_idx] = compiler.encode_session(noise_texts[n_idx]["text"], max_tokens=MAX_CONTEXT_TOKENS)
    print(f"[Exp3B-PrefEval] Encoded {len(used_noise_idxs)} unique noise sessions in {time.perf_counter() - t_enc0:.1f}s")

    # Warmup writer once
    _ = writer.update(None, next(iter(noise_emb_cache.values())))
    torch.cuda.synchronize()

    user_cache: Dict[str, Dict[str, Any]] = {}
    all_base_correct = 0
    all_vanilla_correct = 0
    all_q_total = 0

    for u in users:
        uid = u["user_id"]
        seg_embs: List[torch.Tensor] = []
        for s in u["sessions"]:
            if s["kind"] == "noise":
                seg_embs.append(noise_emb_cache[s["noise_idx"]])
            else:
                seg_embs.append(compiler.encode_session(s["text"], max_tokens=MAX_CONTEXT_TOKENS))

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

        # Base Qwen3-8B (No Memory)
        compiler.reset()
        base_preds = {}
        for q in u["questions"]:
            r = score_mcq(compiler, tokenizer, label_ids, q["question"], q["options"], q["gold_idx"])
            base_preds[q["instance_id"]] = r
            all_base_correct += int(r["correct"])
            all_q_total += 1

        # Before-Delete (Vanilla MemDelta)
        compiler.apply_memory(state)
        vanilla_preds = {}
        for q in u["questions"]:
            r = score_mcq(compiler, tokenizer, label_ids, q["question"], q["options"], q["gold_idx"])
            vanilla_preds[q["instance_id"]] = r
            all_vanilla_correct += int(r["correct"])
        compiler.reset()

        user_cache[uid] = {
            "sessions": u["sessions"],
            "questions": u["questions"],
            "seg_embs": seg_embs,
            "state_full": state,
            "ckpts_k3": ckpts_k3,
            "ckpts_k5": ckpts_k5,
            "base_preds": base_preds,
            "vanilla_preds": vanilla_preds,
        }

    print(
        f"\n[Exp3B-PrefEval] Overall pre-deletion accuracy ({len(users)} users, N={all_q_total} held-out test Qs): "
        f"Base Qwen3-8B={100.0*all_base_correct/all_q_total:.2f}% ({all_base_correct}/{all_q_total}) | "
        f"Before-Delete MemDelta={100.0*all_vanilla_correct/all_q_total:.2f}% ({all_vanilla_correct}/{all_q_total})"
    )

    # Build deletion cases: every (user, preference session k) where Before-Delete answers q_k correctly
    deletion_cases: List[Dict[str, Any]] = []
    for uid, uc in user_cache.items():
        correct_qs = [q for q in uc["questions"] if uc["vanilla_preds"][q["instance_id"]]["correct"]]
        if len(correct_qs) < 2:
            continue
        for q in correct_qs:
            k = q["seg_idx"]
            retain_qs = [rq for rq in correct_qs if rq["seg_idx"] != k]
            deletion_cases.append({
                "user_id": uid,
                "delete_seg_k": k,
                "topic": q["topic"],
                "num_segments": len(uc["sessions"]),
                "base_correct_on_forget": uc["base_preds"][q["instance_id"]]["correct"],
                "forget_qs": [q],
                "retain_qs": retain_qs,
            })

    n_forget_total = sum(len(c["forget_qs"]) for c in deletion_cases)
    n_retain_total = sum(len(c["retain_qs"]) for c in deletion_cases)
    n_mem_dep = sum(1 for c in deletion_cases if not c["base_correct_on_forget"])
    print(
        f"[Exp3B-PrefEval] Running {len(deletion_cases)} DELETE(session_k) events across {len(user_cache)} users: "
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

        # 1. Full-Replay
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_replay = rollout_writer(writer, seg_embs, h_init=None, start=0, skip_idx=k)
        torch.cuda.synchronize()
        t_replay_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Fast-Erase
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

        # 4. MVCC Checkpoint-Delta (K=5) state equivalence + latency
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

        # Cached Base & Before-Delete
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

        # Post-delete E2E Qwen3-8B scoring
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

        if (ci + 1) % 25 == 0 or (ci + 1) == len(deletion_cases):
            print(f"  Completed {ci + 1}/{len(deletion_cases)} deletion events ({time.perf_counter() - t_start:.1f}s elapsed)")

    before_f_logp = float(np.mean(agg["before_delete"]["forget_logps"]))
    before_r_logp = float(np.mean(agg["before_delete"]["retain_logps"]))
    before_md_logp = float(np.mean(agg["before_delete"]["memdep_forget_logps"])) if agg["before_delete"]["memdep_forget_logps"] else 0.0
    replay_mean_ms = float(np.mean(agg["full_replay"]["unlearn_ms"]))

    methods_out: Dict[str, Any] = {}
    print("\n" + "=" * 100)
    print("Exp 3B-Clean Summary (PrefEval formal_v1 TEST split — ZERO system-prompt leakage)")
    print("=" * 100)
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
            f"  {m_name:26s} | Forget={f_acc:5.1f}% ({d['forget_correct']:3d}/{d['forget_total']:3d}, dLogP={f_lp-before_f_logp:+.3f}) "
            f"| MemDepForget={md_acc:5.1f}% ({d['memdep_forget_correct']:2d}/{d['memdep_forget_total']:2d}) "
            f"| Retain={r_acc:5.1f}% ({d['retain_correct']:3d}/{d['retain_total']:3d}, dLogP={r_lp-before_r_logp:+.3f}) "
            f"| Lat={lat['mean']:6.3f} ms ({sp_str})"
        )

    mvcc_k5_lat = latency_stats(mvcc_k5_ms_list)
    mvcc_k5_speedup = round(replay_mean_ms / mvcc_k5_lat["mean"], 2) if mvcc_k5_lat["mean"] > 0 else None

    payload = {
        "experiment": "Exp3B_Clean_PrefEval_GDPR_Unlearning_No_System_Leakage",
        "dataset": "PrefEval formal_v1 held-out TEST split (explicit, 4 disjoint topics, 12 sessions/user: 4 pref + 8 noise, zero system prompts)",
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
            "n_sessions_per_user": N_SESSIONS_PER_USER,
            "pref_positions": PREF_POSITIONS,
            "n_total_questions": all_q_total,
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
    print(f"\n[Exp3B-PrefEval] Saved {OUT_JSON} in {payload['total_runtime_sec']:.1f}s")
    print(f"  MVCC K=3 max_abs_diff vs Full-Replay: {payload['mvcc_k3_vs_full_replay_max_abs_diff']:.3e}")
    print(f"  MVCC K=3 exact prediction match:      {payload['mvcc_k3_vs_full_replay_exact_pred_match_pct']:.2f}% ({mvcc_k3_exact_matches}/{mvcc_k3_total_preds})")
    print(f"  MVCC K=5 max_abs_diff vs Full-Replay: {payload['mvcc_k5_vs_full_replay_max_abs_diff']:.3e} (lat={mvcc_k5_lat['mean']:.3f} ms, {mvcc_k5_speedup}x)")
    print(f"  Fast-Erase mean cosine vs Full-Replay:{payload['fast_erase_vs_full_replay_mean_cosine']:.5f} (rel L2={payload['fast_erase_vs_full_replay_mean_rel_l2']:.5f})")


if __name__ == "__main__":
    main()
