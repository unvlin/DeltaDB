#!/usr/bin/env python3
"""
Experiment 3: Real Pretrained Qwen3-8B + MemDelta Compiler + Writer
  - Exp 3A: PersonaMem-v2 Real E2E Accuracy (Base Qwen3-8B vs Vanilla MemDelta vs DeltaDB-Hybrid)
  - Exp 3B: Real E2E GDPR Unlearning (Before-Delete vs Full-Replay vs Fast-Erase vs MVCC Checkpoint-Delta)

Outputs structured JSON to /tmp/deltadb-work/exp3_e2e_accuracy.json.
"""

from __future__ import annotations

import ast
import csv
import glob
import hashlib
import json
import os
import random
import re
import shutil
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
sys.path.insert(0, "/tmp/deltadb-edgevdb/r1/python")

from memdelta._compiler import CompilerModel
from memdelta.checkpoint import digest as sha256_file, load_writer
from memdelta.state import pack_state
from memdelta.writer import MemDelta, _subtract
import edgevdb

EDGEVDB_SO = "/tmp/deltadb-edgevdb/r1/build/core/libedgevdb_shared.so"
edgevdb._find_library = lambda: EDGEVDB_SO
edgevdb.set_log_level(3)

WORK_DIR = Path("/tmp/deltadb-work")
ASSETS_DIR = WORK_DIR / "assets"
COMPILER_PATH = ASSETS_DIR / "compiler" / "pytorch_model.bin"
WRITER_PATH = WORK_DIR / "ckpt" / "writer.safetensors"
BASE_MODEL_DIR = ASSETS_DIR / "qwen3-8b"
CTX_ENCODER_DIR = ASSETS_DIR / "modernbert"
BENCHMARK_CSV = ASSETS_DIR / "personamem_v2" / "benchmark.csv"
CHAT_DIR = ASSETS_DIR / "personamem_v2" / "chat_history_32k"
OUT_JSON = WORK_DIR / "exp3_e2e_accuracy.json"

ENCODER_LAYERS = 22
MAX_CONTEXT_TOKENS = 4096
HYBRID_MAX_EVIDENCE_TOKENS = 256
MVCC_CHECKPOINT_STRIDE = 3


def fast_hash_embed_384(text: str) -> List[float]:
    """Deterministic 384-dim feature-hashing bag-of-words/bigrams embedding (L2-normalized)."""
    vec = np.zeros(384, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec.tolist()
    for i, tok in enumerate(tokens):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % 384
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
        if i + 1 < len(tokens):
            bg = tok + "_" + tokens[i + 1]
            hb = int(hashlib.md5(bg.encode("utf-8")).hexdigest()[:8], 16)
            vec[hb % 384] += 0.5 if ((hb >> 8) & 1) == 0 else -0.5
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()


def dir_size_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return total



def sanitize_ascii(text: str) -> str:
    """Replace non-ASCII chars so C++ fixed-byte buffers never split multi-byte UTF-8."""
    return text.encode("ascii", "replace").decode("ascii").replace("?", " ")

def option_label(idx: int) -> str:
    return chr(ord("A") + idx)


def label_token_id(tokenizer, label: str) -> int:
    for val in (label, " " + label):
        ids = tokenizer.encode(val, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    raise ValueError(f"MCQ label is not one token: {label!r}")


def build_question_prompt(question: str, options: List[str], evidence: Optional[str] = None) -> str:
    labels = [option_label(i) for i in range(len(options))]
    rendered = "\n".join(f"{lbl}. {opt}" for lbl, opt in zip(labels, options))
    if evidence:
        return (
            "Relevant excerpts from past conversations:\n"
            f"{evidence}\n\n"
            "Answer the multiple-choice question using the user memory and the relevant excerpts above.\n\n"
            f"Question: {question}\n\n"
            f"Options:\n{rendered}\n\n"
            f"Answer with the letter only ({labels[0]}-{labels[-1]})."
        )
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


def parse_user_query(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("{"):
        try:
            obj = ast.literal_eval(raw)
            if isinstance(obj, dict) and "content" in obj:
                return str(obj["content"]).strip()
        except Exception:
            pass
    return raw


def parse_incorrect_answers(raw: str) -> List[str]:
    raw = raw.strip()
    try:
        vals = json.loads(raw)
        if isinstance(vals, list):
            return [str(v).strip() for v in vals]
    except Exception:
        pass
    vals = ast.literal_eval(raw)
    return [str(v).strip() for v in vals]


def shuffled_options(instance_id: str, correct_ans: str, incorrect_ans: List[str]) -> Tuple[List[str], int]:
    options = [correct_ans.strip()] + incorrect_ans
    seed_bytes = hashlib.sha256(instance_id.encode("utf-8")).digest()[:8]
    indices = list(range(len(options)))
    random.Random(int.from_bytes(seed_bytes, "big")).shuffle(indices)
    return [options[i] for i in indices], indices.index(0)


def render_canonical_segment(persona_id: str, seg_idx: int, events: List[Tuple[int, str, str]]) -> str:
    """Official RPMem CanonicalSession rendering format."""
    role_labels = {
        "system": "System Message",
        "user": "User Message",
        "assistant": "Assistant Message",
    }
    lines = [
        f"[Session | id=personamem-v2:persona-{persona_id}:history:segment-{seg_idx:03d} | "
        "source=personamem_v2 | domain=personalization]"
    ]
    for msg_idx, role, content in events:
        lines.append(f"[{role_labels.get(role, 'User Message')} | id=e{msg_idx:04d}]")
        lines.append(content)
    return "\n".join(lines).strip()


def segment_persona_history(
    persona_id: str,
    chat_history: List[Dict[str, Any]],
    ctx_tok,
    reader_tok,
    max_tokens: int = MAX_CONTEXT_TOKENS,
) -> List[Dict[str, Any]]:
    """Pack chronological messages into disjoint <=max_tokens segments matching CompilerModel.encode_session."""
    allowed = {"system", "user", "assistant"}
    cleaned: List[Tuple[int, str, str]] = []
    for idx, msg in enumerate(chat_history):
        role = str(msg.get("role", ""))
        content = str(msg.get("content", "")).strip()
        if role in allowed and content:
            cleaned.append((idx, role, content))

    segments: List[Dict[str, Any]] = []
    cur: List[Tuple[int, str, str]] = []

    def fits(ev_list: List[Tuple[int, str, str]], seg_idx: int) -> bool:
        txt = render_canonical_segment(persona_id, seg_idx, ev_list)
        n_ctx = len(ctx_tok.encode(txt, add_special_tokens=True))
        if n_ctx > max_tokens:
            return False
        n_rdr = len(reader_tok.encode(txt, add_special_tokens=False))
        return n_rdr <= max_tokens

    # Precompute approximate per-event token cost (upper bound) to avoid O(N^2) tokenization
    ev_lens = [
        max(
            len(ctx_tok.encode(c, add_special_tokens=False)),
            len(reader_tok.encode(c, add_special_tokens=False)),
        ) + 16
        for _, _, c in cleaned
    ]
    cur_est = 48
    for ev, elen in zip(cleaned, ev_lens):
        cand = cur + [ev]
        need_check = (cur_est + elen) > (max_tokens - 64)
        if cur and need_check and not fits(cand, len(segments)):
            txt = render_canonical_segment(persona_id, len(segments), cur)
            segments.append({
                "seg_idx": len(segments),
                "text": txt,
                "msg_indices": [x[0] for x in cur],
                "roles": [x[1] for x in cur],
            })
            cur = [ev]
            cur_est = 48 + elen
        else:
            cur = cand
            cur_est += elen
        if len(cur) == 1 and cur_est > (max_tokens - 64) and not fits(cur, len(segments)):
            m_idx, role, content = cur[0]
            ids = ctx_tok.encode(content, add_special_tokens=False)[: max_tokens - 128]
            cur = [(m_idx, role, ctx_tok.decode(ids, skip_special_tokens=True))]
            cur_est = max_tokens - 64

    if cur:
        txt = render_canonical_segment(persona_id, len(segments), cur)
        segments.append({
            "seg_idx": len(segments),
            "text": txt,
            "msg_indices": [x[0] for x in cur],
            "roles": [x[1] for x in cur],
        })
    return segments


def build_turn_chunks_for_edgevdb(chat_history: List[Dict[str, Any]]) -> List[Tuple[int, str]]:
    """Pair non-system (user, assistant) dialogue turns into concise searchable chunks."""
    chunks: List[Tuple[int, str]] = []
    i = 0
    n = len(chat_history)
    while i < n:
        msg = chat_history[i]
        role = str(msg.get("role", ""))
        content = str(msg.get("content", "")).strip()
        if role == "system" or not content:
            i += 1
            continue
        if role == "user" and i + 1 < n and str(chat_history[i + 1].get("role", "")) == "assistant":
            asst = str(chat_history[i + 1].get("content", "")).strip()
            text = f"User: {content}\nAssistant: {asst}"
            chunks.append((i, text))
            i += 2
        else:
            chunks.append((i, f"{role.capitalize()}: {content}"))
            i += 1
    return chunks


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
    evidence: Optional[str] = None,
) -> Dict[str, Any]:
    prompt = build_question_prompt(question, options, evidence=evidence)
    input_ids = render_prompt_ids(tokenizer, prompt, compiler.device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = compiler.base_model(input_ids=input_ids, use_cache=False)
    logits = out.logits[0, -1].float()
    choice_logits = logits[label_ids]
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
        "choice_logits": [round(float(x), 4) for x in choice_logits.tolist()],
        "prompt_tokens": int(input_ids.shape[-1]),
        "llm_ms": (t1 - t0) * 1000.0,
    }


def extract_snippet_anchor(raw_snippet: str) -> str:
    """Extract clean text from benchmark.csv related_conversation_snippet JSON."""
    raw = raw_snippet.strip()
    if not raw:
        return ""
    try:
        arr = json.loads(raw)
        if isinstance(arr, list):
            parts = []
            for item in arr:
                if isinstance(item, dict) and item.get("content"):
                    parts.append(str(item["content"]).strip())
            return "\n".join(parts)
    except Exception:
        pass
    return raw


def locate_evidence_segment(
    segments: List[Dict[str, Any]],
    snippet_text: str,
    preference_text: str,
    evdb_seg_dir: str,
) -> Tuple[int, str]:
    """Locate segment k containing the ground-truth evidence using substring check + EdgeVDB BM25."""
    anchor = snippet_text.strip()[:100].strip()
    if len(anchor) >= 25:
        for seg in segments:
            if anchor in seg["text"]:
                return seg["seg_idx"], "exact_snippet_match"

    shutil.rmtree(evdb_seg_dir, ignore_errors=True)
    db = edgevdb.EdgeVDB(
        evdb_seg_dir,
        retrieval_mode=0,
        ranker_mode=1,
        enable_page_index=0,
        enable_knowledge_graph=0,
        hnsw_M=16,
        hnsw_ef_construction=64,
        hnsw_ef_search=32,
    )
    for seg in segments:
        asc = sanitize_ascii(seg["text"])
        db.insert_chunk(asc, fast_hash_embed_384(asc), doc_id=seg["seg_idx"], page_number=0)
    query = sanitize_ascii((snippet_text[:400] + " " + preference_text).strip())
    res = db.query_bm25(query, top_k=1)
    best_idx = int(res[0].doc_id) if res else 1
    db.close()
    shutil.rmtree(evdb_seg_dir, ignore_errors=True)
    return best_idx, "edgevdb_bm25"


def latency_stats(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(arr.max()), 3),
    }


def main() -> None:
    t_start = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required for Exp 3"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Exp3] Using GPU: {gpu_name} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")

    compiler_sha = sha256_file(COMPILER_PATH)
    print(f"[Exp3] Compiler SHA-256: {compiler_sha}")
    writer, run_meta, stage = load_writer(WRITER_PATH, compiler_sha256=compiler_sha, device=device)
    print(f"[Exp3] Loaded MemDelta Writer: benchmark={run_meta.benchmark}, seed={run_meta.seed}, stage={stage}, gated={writer.gate is not None}")

    t_load0 = time.perf_counter()
    compiler = CompilerModel.from_checkpoint(
        str(COMPILER_PATH),
        device=str(device),
        use_flash_attn=False,
        base_model_path=str(BASE_MODEL_DIR),
        ctx_encoder_path=str(CTX_ENCODER_DIR),
    )
    tokenizer = compiler.get_tokenizer()
    ctx_tokenizer = compiler.get_ctx_tokenizer()
    label_ids = [label_token_id(tokenizer, option_label(i)) for i in range(4)]
    print(f"[Exp3] Loaded CompilerModel (Qwen3-8B + ModernBERT + Perceiver + HyperLoRAHead) in {time.perf_counter() - t_load0:.1f}s")
    print(f"[Exp3] MCQ label token IDs (A-D): {label_ids}")

    chat_files = sorted(glob.glob(str(CHAT_DIR / "*.json")))
    chat_by_basename = {os.path.basename(p): p for p in chat_files}
    questions_by_persona: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    with open(BENCHMARK_CSV, encoding="utf-8") as f:
        for row_idx, row in enumerate(csv.DictReader(f)):
            bname = os.path.basename(row["chat_history_32k_link"])
            if bname not in chat_by_basename:
                continue
            pid = str(row["persona_id"])
            inst_id = f"p{pid}_r{row_idx}"
            q_text = parse_user_query(row["user_query"])
            inc_ans = parse_incorrect_answers(row["incorrect_answers"])
            options, gold_idx = shuffled_options(inst_id, row["correct_answer"], inc_ans)
            questions_by_persona[pid].append({
                "instance_id": inst_id,
                "persona_id": pid,
                "chat_file": chat_by_basename[bname],
                "question": q_text,
                "options": options,
                "gold_idx": gold_idx,
                "pref_type": row["pref_type"],
                "who": row["who"],
                "updated": row["updated"],
                "sensitive_info": row["sensitive_info"],
                "preference": row["preference"],
                "related_snippet": extract_snippet_anchor(row["related_conversation_snippet"]),
            })

    persona_ids = sorted(questions_by_persona.keys())
    total_q = sum(len(v) for v in questions_by_persona.values())
    print(f"[Exp3] Loaded {len(persona_ids)} personas, {total_q} PersonaMem-v2 questions.")

    lora_bytes_measured = None
    packed_state_bytes = None
    persona_cache: Dict[str, Dict[str, Any]] = {}

    results_3a: Dict[str, List[Dict[str, Any]]] = {
        "base_qwen3_8b": [],
        "vanilla_memdelta": [],
        "deltadb_hybrid": [],
    }
    evdb_retrieval_latencies_ms: List[float] = []
    evdb_disk_bytes_per_user: List[int] = []
    encode_latencies_ms: List[float] = []
    writer_step_latencies_ms: List[float] = []
    apply_lora_latencies_ms: List[float] = []

    print("\n" + "=" * 72)
    print("Exp 3A: PersonaMem-v2 Real E2E Accuracy (10 Personas, N=%d)" % total_q)
    print("=" * 72)

    for pid in persona_ids:
        qs = questions_by_persona[pid]
        chat_data = json.load(open(qs[0]["chat_file"], encoding="utf-8"))
        chat_history = chat_data["chat_history"]

        segments = segment_persona_history(pid, chat_history, ctx_tokenizer, tokenizer, MAX_CONTEXT_TOKENS)
        seg_embs: List[torch.Tensor] = []
        for seg in segments:
            torch.cuda.synchronize()
            te0 = time.perf_counter()
            emb = compiler.encode_session(seg["text"], max_tokens=MAX_CONTEXT_TOKENS)
            torch.cuda.synchronize()
            encode_latencies_ms.append((time.perf_counter() - te0) * 1000.0)
            seg_embs.append(emb)

        checkpoints: Dict[int, Optional[torch.Tensor]] = {0: None}
        state = None
        for idx, emb in enumerate(seg_embs):
            torch.cuda.synchronize()
            tw0 = time.perf_counter()
            state = writer.update(state, emb)
            torch.cuda.synchronize()
            writer_step_latencies_ms.append((time.perf_counter() - tw0) * 1000.0)
            if (idx + 1) % MVCC_CHECKPOINT_STRIDE == 0:
                checkpoints[idx + 1] = state.detach().clone()
        assert state is not None

        if packed_state_bytes is None:
            packed = pack_state(state.detach().cpu().float(), ENCODER_LAYERS)
            packed_state_bytes = packed.numel() * packed.element_size()

        if lora_bytes_measured is None:
            with torch.inference_mode():
                param = next(compiler.head.parameters())
                lora_dict = compiler.head(state.to(device=param.device, dtype=param.dtype))
                lora_bytes_measured = sum(
                    t.numel() * t.element_size()
                    for layer_d in lora_dict.values()
                    for t in (layer_d.values() if isinstance(layer_d, dict) else [layer_d])
                    if isinstance(t, torch.Tensor)
                )

        evdb_dir = str(WORK_DIR / f"_evdb_exp3_p{pid}")
        shutil.rmtree(evdb_dir, ignore_errors=True)
        db = edgevdb.EdgeVDB(
            evdb_dir,
            retrieval_mode=0,
            ranker_mode=1,
            enable_page_index=0,
            enable_knowledge_graph=0,
            hnsw_M=16,
            hnsw_ef_construction=100,
            hnsw_ef_search=50,
        )
        turn_chunks = build_turn_chunks_for_edgevdb(chat_history)
        chunk_map = {doc_i: chunk_txt for doc_i, (_, chunk_txt) in enumerate(turn_chunks)}
        for doc_i, (msg_i, chunk_txt) in enumerate(turn_chunks):
            asc = sanitize_ascii(chunk_txt)
            db.insert_chunk(asc, fast_hash_embed_384(asc), doc_id=doc_i, page_number=msg_i)
        db.save()
        evdb_disk_bytes_per_user.append(dir_size_bytes(evdb_dir))

        # Method 1: Base Qwen3-8B (No Memory)
        compiler.reset()
        base_preds = {}
        for q in qs:
            res = score_mcq(compiler, tokenizer, label_ids, q["question"], q["options"], q["gold_idx"])
            res["instance_id"] = q["instance_id"]
            res["persona_id"] = pid
            res["pref_type"] = q["pref_type"]
            res["who"] = q["who"]
            res["updated"] = q["updated"]
            res["e2e_ms"] = res["llm_ms"]
            results_3a["base_qwen3_8b"].append(res)
            base_preds[q["instance_id"]] = res

        # Method 2: Vanilla MemDelta
        torch.cuda.synchronize()
        ta0 = time.perf_counter()
        compiler.apply_memory(state)
        torch.cuda.synchronize()
        apply_lora_latencies_ms.append((time.perf_counter() - ta0) * 1000.0)

        vanilla_preds = {}
        for q in qs:
            res = score_mcq(compiler, tokenizer, label_ids, q["question"], q["options"], q["gold_idx"])
            res["instance_id"] = q["instance_id"]
            res["persona_id"] = pid
            res["pref_type"] = q["pref_type"]
            res["who"] = q["who"]
            res["updated"] = q["updated"]
            res["e2e_ms"] = res["llm_ms"]
            results_3a["vanilla_memdelta"].append(res)
            vanilla_preds[q["instance_id"]] = res

        # Method 3: DeltaDB-Hybrid (MemDelta LoRA + EdgeVDB Top-2 <= 256 tok)
        for q in qs:
            q_asc = sanitize_ascii(q["question"])
            q_emb = fast_hash_embed_384(q_asc)
            tr0 = time.perf_counter()
            hits = db.query_vector(q_emb, query_text=q_asc, top_k=2)
            hit_doc_ids = [int(h.doc_id) for h in hits]
            tr1 = time.perf_counter()
            ret_ms = (tr1 - tr0) * 1000.0
            evdb_retrieval_latencies_ms.append(ret_ms)

            snippets = []
            tok_budget = HYBRID_MAX_EVIDENCE_TOKENS
            for h_idx, d_id in enumerate(hit_doc_ids):
                if tok_budget <= 16:
                    break
                raw_txt = chunk_map.get(d_id, "")
                ids = tokenizer.encode(raw_txt, add_special_tokens=False)
                if len(ids) > tok_budget:
                    ids = ids[:tok_budget]
                snippets.append(f"[{h_idx + 1}] {tokenizer.decode(ids, skip_special_tokens=True)}")
                tok_budget -= len(ids)
            evidence_str = "\n".join(snippets) if snippets else None

            res = score_mcq(compiler, tokenizer, label_ids, q["question"], q["options"], q["gold_idx"], evidence=evidence_str)
            res["instance_id"] = q["instance_id"]
            res["persona_id"] = pid
            res["pref_type"] = q["pref_type"]
            res["who"] = q["who"]
            res["updated"] = q["updated"]
            res["retrieval_ms"] = ret_ms
            res["e2e_ms"] = ret_ms + res["llm_ms"]
            results_3a["deltadb_hybrid"].append(res)

        compiler.reset()
        db.close()
        shutil.rmtree(evdb_dir, ignore_errors=True)

        p_base = 100.0 * sum(r["correct"] for r in base_preds.values()) / len(qs)
        p_van = 100.0 * sum(r["correct"] for r in vanilla_preds.values()) / len(qs)
        p_hyb = 100.0 * sum(r["correct"] for r in results_3a["deltadb_hybrid"][-len(qs):]) / len(qs)
        print(
            f"  Persona {pid:>3s} ({len(segments):2d} segs, {len(qs):2d} Qs): "
            f"Base={p_base:5.1f}% | MemDelta={p_van:5.1f}% | DeltaDB-Hybrid={p_hyb:5.1f}%",
            flush=True,
        )

        persona_cache[pid] = {
            "segments": segments,
            "seg_embs": seg_embs,
            "state_full": state,
            "checkpoints": checkpoints,
            "questions": qs,
            "base_preds": base_preds,
            "vanilla_preds": vanilla_preds,
        }

    def summarize_method(rows: List[Dict[str, Any]], mem_mib: float) -> Dict[str, Any]:
        acc = 100.0 * sum(r["correct"] for r in rows) / len(rows)
        by_cat = {}
        for cat in sorted({r["pref_type"] for r in rows}):
            sub = [r for r in rows if r["pref_type"] == cat]
            by_cat[cat] = {
                "n": len(sub),
                "correct": sum(r["correct"] for r in sub),
                "accuracy_pct": round(100.0 * sum(r["correct"] for r in sub) / len(sub), 2),
            }
        by_who = {}
        for w in sorted({r["who"] for r in rows}):
            sub = [r for r in rows if r["who"] == w]
            by_who[w] = {"n": len(sub), "accuracy_pct": round(100.0 * sum(r["correct"] for r in sub) / len(sub), 2)}
        by_upd = {}
        for u in sorted({r["updated"] for r in rows}):
            sub = [r for r in rows if r["updated"] == u]
            by_upd[u] = {"n": len(sub), "accuracy_pct": round(100.0 * sum(r["correct"] for r in sub) / len(sub), 2)}
        return {
            "n": len(rows),
            "correct": sum(r["correct"] for r in rows),
            "accuracy_pct": round(acc, 2),
            "e2e_latency_ms": latency_stats([r["e2e_ms"] for r in rows]),
            "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in rows])), 1),
            "per_user_memory_mib": round(mem_mib, 4),
            "by_pref_type": by_cat,
            "by_who": by_who,
            "by_updated": by_upd,
        }

    packed_kib = packed_state_bytes / 1024.0
    packed_mib = packed_state_bytes / (1024.0 * 1024.0)
    lora_mib = lora_bytes_measured / (1024.0 * 1024.0)
    evdb_mean_mib = float(np.mean(evdb_disk_bytes_per_user)) / (1024.0 * 1024.0)

    exp3a_summary = {
        "n_personas": len(persona_ids),
        "n_questions": total_q,
        "packed_state_kib": round(packed_kib, 2),
        "mounted_lora_mib": round(lora_mib, 2),
        "edgevdb_mean_disk_mib": round(evdb_mean_mib, 4),
        "edgevdb_retrieval_ms": latency_stats(evdb_retrieval_latencies_ms),
        "encode_segment_ms": latency_stats(encode_latencies_ms),
        "writer_step_ms": latency_stats(writer_step_latencies_ms),
        "apply_lora_ms": latency_stats(apply_lora_latencies_ms),
        "methods": {
            "base_qwen3_8b": summarize_method(results_3a["base_qwen3_8b"], 0.0),
            "vanilla_memdelta": summarize_method(results_3a["vanilla_memdelta"], packed_mib),
            "deltadb_hybrid": summarize_method(results_3a["deltadb_hybrid"], packed_mib + evdb_mean_mib),
        },
    }

    print("\n--- Exp 3A Overall Summary ---")
    for m_name, m_data in exp3a_summary["methods"].items():
        print(
            f"  {m_name:18s}: Acc={m_data['accuracy_pct']:5.2f}% ({m_data['correct']}/{m_data['n']}) | "
            f"E2E={m_data['e2e_latency_ms']['mean']:6.2f} ms (p95={m_data['e2e_latency_ms']['p95']:6.2f} ms) | "
            f"Mem/User={m_data['per_user_memory_mib']:.4f} MiB"
        )
    print(f"  EdgeVDB Retrieval: mean={exp3a_summary['edgevdb_retrieval_ms']['mean']:.3f} ms, p95={exp3a_summary['edgevdb_retrieval_ms']['p95']:.3f} ms")
    print(f"  MemDelta State={packed_kib:.1f} KiB -> Mounted LoRA={lora_mib:.2f} MiB (apply={exp3a_summary['apply_lora_ms']['mean']:.2f} ms)")

    # =========================================================================
    # Exp 3B: Real E2E GDPR Unlearning on Pretrained Qwen3-8B + MemDelta
    # =========================================================================
    print("\n" + "=" * 72)
    print("Exp 3B: Real E2E GDPR Unlearning on Pretrained Qwen3-8B + MemDelta")
    print("=" * 72)

    deletion_cases: List[Dict[str, Any]] = []
    seg_locator_dir = str(WORK_DIR / "_evdb_seg_loc")

    for pid in persona_ids:
        pc = persona_cache[pid]
        segments = pc["segments"]
        if len(segments) < 3:
            continue
        q_to_seg: Dict[str, Tuple[int, str]] = {}
        for q in pc["questions"]:
            if not pc["vanilla_preds"][q["instance_id"]]["correct"]:
                continue
            seg_k, match_src = locate_evidence_segment(
                segments, q["related_snippet"], q["preference"], seg_locator_dir
            )
            q_to_seg[q["instance_id"]] = (seg_k, match_src)

        seg_groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for q in pc["questions"]:
            if q["instance_id"] in q_to_seg:
                k, _ = q_to_seg[q["instance_id"]]
                if k > 0:
                    seg_groups[k].append(q)

        ranked_segs = sorted(
            seg_groups.items(),
            key=lambda kv: (
                sum(not pc["base_preds"][q["instance_id"]]["correct"] for q in kv[1]),
                len(kv[1]),
            ),
            reverse=True,
        )

        picked_for_persona = 0
        for seg_k, f_qs in ranked_segs:
            if picked_for_persona >= 2:
                break
            mem_dep = [q for q in f_qs if not pc["base_preds"][q["instance_id"]]["correct"]]
            forget_qs = mem_dep if mem_dep else f_qs[:2]
            retain_qs = [
                q for q in pc["questions"]
                if q["instance_id"] in q_to_seg and q_to_seg[q["instance_id"]][0] != seg_k
            ][:4]
            if not retain_qs:
                continue
            deletion_cases.append({
                "persona_id": pid,
                "delete_seg_k": seg_k,
                "num_segments": len(segments),
                "match_source": q_to_seg[forget_qs[0]["instance_id"]][1],
                "forget_qs": forget_qs,
                "retain_qs": retain_qs,
            })
            picked_for_persona += 1

    deletion_cases = deletion_cases[:20]
    n_forget_total = sum(len(c["forget_qs"]) for c in deletion_cases)
    n_retain_total = sum(len(c["retain_qs"]) for c in deletion_cases)
    print(f"[Exp3B] Selected {len(deletion_cases)} DELETE(session_k) events: {n_forget_total} Forget Qs, {n_retain_total} Retain Qs")

    methods_3b = ["before_delete", "full_replay", "fast_erase", "mvcc_checkpoint_delta"]
    agg_3b = {
        m: {
            "forget_correct": 0,
            "forget_total": 0,
            "retain_correct": 0,
            "retain_total": 0,
            "forget_logps": [],
            "retain_logps": [],
            "unlearn_ms": [],
        }
        for m in methods_3b
    }
    fast_erase_cos_list = []
    fast_erase_l2_list = []
    mvcc_max_abs_diff_list = []
    mvcc_exact_pred_matches = 0
    mvcc_total_preds = 0
    case_logs = []

    for case in deletion_cases:
        pid = case["persona_id"]
        k = case["delete_seg_k"]
        pc = persona_cache[pid]
        seg_embs = pc["seg_embs"]
        s_full = pc["state_full"]
        checkpoints = pc["checkpoints"]

        states = {"before_delete": (s_full, 0.0)}

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_replay = rollout_writer(writer, seg_embs, h_init=None, start=0, skip_idx=k)
        torch.cuda.synchronize()
        t_replay_ms = (time.perf_counter() - t0) * 1000.0
        states["full_replay"] = (s_replay, t_replay_ms)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_fast = fast_erase(s_full, seg_embs[k])
        torch.cuda.synchronize()
        t_fast_ms = (time.perf_counter() - t0) * 1000.0
        states["fast_erase"] = (s_fast, t_fast_ms)

        ckpt_c = (k // MVCC_CHECKPOINT_STRIDE) * MVCC_CHECKPOINT_STRIDE
        h_ckpt = checkpoints[ckpt_c]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_mvcc = rollout_writer(writer, seg_embs, h_init=h_ckpt, start=ckpt_c, skip_idx=k)
        torch.cuda.synchronize()
        t_mvcc_ms = (time.perf_counter() - t0) * 1000.0
        states["mvcc_checkpoint_delta"] = (s_mvcc, t_mvcc_ms)

        cos_fast = float(F.cosine_similarity(s_fast.float(), s_replay.float(), dim=-1).mean().item())
        l2_fast = float((s_fast.float() - s_replay.float()).norm().item() / (s_replay.float().norm().item() + 1e-8))
        mvcc_max_diff = float((s_mvcc.float() - s_replay.float()).abs().max().item())
        fast_erase_cos_list.append(cos_fast)
        fast_erase_l2_list.append(l2_fast)
        mvcc_max_abs_diff_list.append(mvcc_max_diff)

        replay_preds_for_case = {}
        mvcc_preds_for_case = {}
        for m_name in methods_3b:
            st, dur_ms = states[m_name]
            agg_3b[m_name]["unlearn_ms"].append(dur_ms)
            compiler.apply_memory(st)
            for q in case["forget_qs"]:
                r = score_mcq(compiler, tokenizer, label_ids, q["question"], q["options"], q["gold_idx"])
                agg_3b[m_name]["forget_correct"] += int(r["correct"])
                agg_3b[m_name]["forget_total"] += 1
                agg_3b[m_name]["forget_logps"].append(r["gold_logp"])
                if m_name == "full_replay":
                    replay_preds_for_case[("F", q["instance_id"])] = r["pred"]
                elif m_name == "mvcc_checkpoint_delta":
                    mvcc_preds_for_case[("F", q["instance_id"])] = r["pred"]
            for q in case["retain_qs"]:
                r = score_mcq(compiler, tokenizer, label_ids, q["question"], q["options"], q["gold_idx"])
                agg_3b[m_name]["retain_correct"] += int(r["correct"])
                agg_3b[m_name]["retain_total"] += 1
                agg_3b[m_name]["retain_logps"].append(r["gold_logp"])
                if m_name == "full_replay":
                    replay_preds_for_case[("R", q["instance_id"])] = r["pred"]
                elif m_name == "mvcc_checkpoint_delta":
                    mvcc_preds_for_case[("R", q["instance_id"])] = r["pred"]
            compiler.reset()

        for key in replay_preds_for_case:
            mvcc_total_preds += 1
            if replay_preds_for_case[key] == mvcc_preds_for_case[key]:
                mvcc_exact_pred_matches += 1

        case_logs.append({
            "persona_id": pid,
            "delete_seg_k": k,
            "num_segments": case["num_segments"],
            "ckpt_c": ckpt_c,
            "n_forget": len(case["forget_qs"]),
            "n_retain": len(case["retain_qs"]),
            "full_replay_ms": round(t_replay_ms, 3),
            "fast_erase_ms": round(t_fast_ms, 3),
            "mvcc_ms": round(t_mvcc_ms, 3),
            "fast_erase_cos_vs_replay": round(cos_fast, 5),
            "mvcc_max_abs_diff": mvcc_max_diff,
        })

    exp3b_methods_out = {}
    before_f_logp = float(np.mean(agg_3b["before_delete"]["forget_logps"]))
    before_r_logp = float(np.mean(agg_3b["before_delete"]["retain_logps"]))
    for m_name in methods_3b:
        d = agg_3b[m_name]
        f_acc = 100.0 * d["forget_correct"] / max(d["forget_total"], 1)
        r_acc = 100.0 * d["retain_correct"] / max(d["retain_total"], 1)
        f_lp = float(np.mean(d["forget_logps"]))
        r_lp = float(np.mean(d["retain_logps"]))
        exp3b_methods_out[m_name] = {
            "forget_correct": d["forget_correct"],
            "forget_total": d["forget_total"],
            "forget_acc_pct": round(f_acc, 2),
            "retain_correct": d["retain_correct"],
            "retain_total": d["retain_total"],
            "retain_acc_pct": round(r_acc, 2),
            "forget_mean_gold_logp": round(f_lp, 4),
            "forget_delta_logp": round(f_lp - before_f_logp, 4),
            "retain_mean_gold_logp": round(r_lp, 4),
            "retain_delta_logp": round(r_lp - before_r_logp, 4),
            "unlearn_latency_ms": latency_stats(d["unlearn_ms"]),
        }
        print(
            f"  {m_name:22s}: ForgetAcc={f_acc:5.1f}% ({d['forget_correct']}/{d['forget_total']}, dLogP={f_lp-before_f_logp:+.3f}) | "
            f"RetainAcc={r_acc:5.1f}% ({d['retain_correct']}/{d['retain_total']}, dLogP={r_lp-before_r_logp:+.3f}) | "
            f"Latency={exp3b_methods_out[m_name]['unlearn_latency_ms']['mean']:.3f} ms"
        )

    exp3b_summary = {
        "n_deletion_events": len(deletion_cases),
        "n_forget_questions": n_forget_total,
        "n_retain_questions": n_retain_total,
        "mvcc_checkpoint_stride": MVCC_CHECKPOINT_STRIDE,
        "mvcc_vs_full_replay_max_abs_diff": float(max(mvcc_max_abs_diff_list)) if mvcc_max_abs_diff_list else 0.0,
        "mvcc_vs_full_replay_exact_pred_match_pct": round(100.0 * mvcc_exact_pred_matches / max(mvcc_total_preds, 1), 2),
        "fast_erase_vs_full_replay_mean_cosine": round(float(np.mean(fast_erase_cos_list)), 5),
        "fast_erase_vs_full_replay_mean_rel_l2": round(float(np.mean(fast_erase_l2_list)), 5),
        "methods": exp3b_methods_out,
        "cases": case_logs,
    }

    payload = {
        "experiment": "Exp3_Real_Qwen3_8B_MemDelta_E2E_Accuracy_and_GDPR_Unlearning",
        "gpu": gpu_name,
        "compiler_sha256": compiler_sha,
        "writer_meta": {
            "benchmark": run_meta.benchmark,
            "seed": run_meta.seed,
            "stage": stage,
            "gated": writer.gate is not None,
        },
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "exp3a_personamem_v2": exp3a_summary,
        "exp3b_gdpr_unlearning": exp3b_summary,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Exp3] Saved full results to {OUT_JSON} in {payload['total_runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()
