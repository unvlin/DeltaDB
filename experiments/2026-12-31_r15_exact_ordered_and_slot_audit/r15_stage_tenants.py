#!/usr/bin/env python3
"""Stage real pretrained MemDelta tenants (64 v1 + 8 v2 + 16 warmup) once into /tmp/r15_nvme."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from safetensors.torch import save_file

PAGE_SIZE = 4096
DIVERSE_PROMPTS = [
    ("p0_travel_meal_tools", "Based on what you remember about me, recommend a weekend trip, a meal option, and a developer tool setup tailored to my preferences."),
    ("p1_architecture_review", "I am designing a low-latency distributed key-value service for my team. Given my programming language and tooling preferences, suggest a concrete tech stack, editor workflow, and three reliability pitfalls to avoid."),
    ("p2_weekend_itinerary", "Plan a detailed Saturday itinerary starting from my morning coffee routine, including an outdoor activity near where I live and a safe dinner recommendation that respects my dietary needs."),
    ("p3_concise_profile", "Summarize my city, diet, primary programming language, preferred editor, coffee drink, and favorite weekend hobby in one structured bullet list."),
]
TENANT_PROFILES = [
    ("Zurich", "strict vegetarian with peanut allergy", "Rust", "Neovim", "Ethiopian V60 pour-over", "alpine hiking"),
    ("Kyoto", "pescatarian", "C++", "Emacs", "ceremonial matcha latte", "road cycling"),
    ("Seattle", "vegan", "Python", "VS Code", "double espresso", "sea kayaking"),
    ("Munich", "Mediterranean", "Go", "Helix", "oat flat white", "indoor bouldering"),
    ("Toronto", "gluten-free", "TypeScript", "Zed", "nitro cold brew", "marathon running"),
    ("Singapore", "spicy Sichuan", "Java", "IntelliJ", "kopi-o kosong", "lap swimming"),
    ("Austin", "Tex-Mex vegetarian", "Zig", "Vim", "Colombian pour-over", "trail running"),
    ("Stockholm", "Nordic pescatarian", "Scala", "Sublime", "light-roast drip coffee", "cross-country skiing"),
    ("London", "dairy-free", "OCaml", "Neovim", "cortado", "rowing"),
    ("Tokyo", "low-carb", "Rust", "VS Code", "hand-drip siphon coffee", "day hiking"),
    ("Paris", "vegetarian", "Python", "Emacs", "espresso lungo", "urban sketching"),
    ("Sydney", "high-protein", "Go", "Zed", "long black", "coastal surfing"),
    ("Berlin", "vegan", "C++", "Helix", "aeropress", "gravel cycling"),
    ("Boston", "shellfish-free", "TypeScript", "VS Code", "iced americano", "sailing"),
    ("Vancouver", "vegetarian", "Rust", "Neovim", "cappuccino", "backcountry skiing"),
    ("Seoul", "pescatarian", "Python", "IntelliJ", "iced Americano", "mountain hiking"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_page_aligned(path: Path, raw_bytes: bytes) -> int:
    orig_len = len(raw_bytes)
    pad = (PAGE_SIZE - (orig_len % PAGE_SIZE)) % PAGE_SIZE
    with open(path, "wb") as f:
        f.write(raw_bytes)
        if pad:
            f.write(b"\x00" * pad)
        f.flush()
        os.fsync(f.fileno())
    return orig_len


def export_peft_dir(peft_dir: Path, A_bf16_cpu: torch.Tensor, B_bf16_cpu: torch.Tensor, base_dir: str) -> None:
    peft_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA", "auto_mapping": None, "base_model_name_or_path": base_dir,
        "revision": None, "task_type": "CAUSAL_LM", "inference_mode": True,
        "r": 16, "target_modules": ["down_proj"], "lora_alpha": 512,
        "lora_dropout": 0.0, "fan_in_fan_out": False, "bias": "none",
        "use_rslora": False, "modules_to_save": None, "init_lora_weights": True,
    }
    (peft_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tensors = {}
    for layer in range(int(A_bf16_cpu.shape[1])):
        pref = f"base_model.model.model.layers.{layer}.mlp.down_proj"
        tensors[f"{pref}.lora_A.weight"] = A_bf16_cpu[0, layer].contiguous()
        tensors[f"{pref}.lora_B.weight"] = B_bf16_cpu[0, layer].transpose(0, 1).contiguous()
    st_path = peft_dir / "adapter_model.safetensors"
    save_file(tensors, str(st_path))
    fd = os.open(str(st_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    stage_dir = Path("/tmp/r5_m12")
    nvme_dir = Path("/tmp/r15_nvme")
    manifest_path = nvme_dir / "staged_manifest.json"
    if manifest_path.exists():
        print(f"[Stage] Already staged at {manifest_path}", flush=True)
        return

    repo_dir = stage_dir / "repo"
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from memdelta._compiler import CompilerModel
    from memdelta._compiler.lora.merger import combine_lora
    from memdelta.checkpoint import load_writer
    from memdelta.state import pack_state, unpack_state

    assets = stage_dir / "assets"
    base_dir, mb_dir = assets / "qwen3-8b", assets / "modernbert"
    comp_path = assets / "compiler" / "pytorch_model.bin"
    writer_path = stage_dir / "ckpt" / "writer.safetensors"
    device = torch.device("cuda:0")
    compiler_sha = sha256_file(comp_path)
    writer_sha = sha256_file(writer_path)

    print("[Stage] Building 64 v1 + 8 v2 + 16 warmup real MemDelta tenants...", flush=True)
    writer, _, _ = load_writer(writer_path, compiler_sha256=compiler_sha, device=device)
    writer.eval()
    compiler = CompilerModel.from_checkpoint(
        str(comp_path), device=str(device), use_flash_attn=False,
        base_model_path=str(base_dir), ctx_encoder_path=str(mb_dir),
    )
    tokenizer = compiler.get_tokenizer()
    param = next(compiler.head.parameters())
    lora_bias_gpu = compiler.head.get_head_bias() if compiler.config.head.use_bias else None

    prompts = []
    for pname, ptxt in DIVERSE_PROMPTS:
        enc = tokenizer.apply_chat_template([{"role": "user", "content": ptxt}], add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
        ids = (enc[0] if isinstance(enc, torch.Tensor) else enc["input_ids"][0]).tolist()
        prompts.append({"name": pname, "token_ids": ids, "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()})

    nvme_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "head": compiler.head.cpu().eval(),
        "bias": {m: {k: v.cpu() for k, v in d.items()} for m, d in lora_bias_gpu.items()} if lora_bias_gpu else None,
        "n_layers": 36, "rank": 16, "lora_alpha": 512,
    }, str(nvme_dir / "hyperlora_head_only.pt"))
    compiler.head.to(device).eval()

    def _stage_one(tag: str, h_t: torch.Tensor) -> Dict[str, Any]:
        h_p = pack_state(h_t.detach().cpu().float(), 22).contiguous()
        l_priv = compiler.head(unpack_state(h_p.to(device), 36).to(device=param.device, dtype=param.dtype))
        l_comb = combine_lora(l_priv, torch.tensor([1], device=device), lora_bias=lora_bias_gpu)
        A_cpu = l_comb["down_proj"]["A"].to(torch.bfloat16).cpu()
        B_cpu = l_comb["down_proj"]["B"].to(torch.bfloat16).cpu()
        sp = nvme_dir / f"state_{tag}.bin"
        slen = write_page_aligned(sp, h_p.numpy().tobytes())
        pdir = nvme_dir / f"peft_{tag}"
        export_peft_dir(pdir, A_cpu, B_cpu, str(base_dir))
        return {"tag": tag, "state_path": str(sp), "state_len": slen, "peft_dir": str(pdir)}

    tenants_v1, tenants_v2, warmup_tenants = [], {}, []
    for idx in range(96):
        city, diet, lang, editor, coffee, hobby = TENANT_PROFILES[idx % 16]
        is_wu = idx >= 64
        tag = f"wu_{idx - 64:02d}" if is_wu else f"u{idx:03d}_v1"
        sess = f"[Session | id={tag}:s01]\n[User] I live in {city} (user {idx}), follow a {diet} diet, build systems in {lang} with {editor}, drink {coffee}, and enjoy {hobby} on weekends.\n[Assistant] Noted preferences for user {idx} in {city}."
        h1 = writer.update(None, compiler.encode_session(sess))
        e1 = _stage_one(tag, h1)
        e1["uid"] = idx if not is_wu else idx - 64
        if is_wu:
            warmup_tenants.append(e1)
        else:
            tenants_v1.append(e1)
            if idx < 8:
                s2 = f"[Session | id=u{idx:03d}:s02]\n[User] Update for user {idx}: I relocated to Lisbon, switched to Elixir and Helix, and now prefer espresso with pastel de nata and coastal surfing.\n[Assistant] Updated profile for user {idx} to Lisbon/Elixir/surfing."
                h2 = writer.update(h1, compiler.encode_session(s2))
                e2 = _stage_one(f"u{idx:03d}_v2", h2)
                e2["uid"] = idx
                tenants_v2[str(idx)] = e2

    del compiler, writer
    gc.collect()
    torch.cuda.empty_cache()
    manifest = {
        "staged_sec": round(time.perf_counter() - t0, 2),
        "compiler_sha256": compiler_sha,
        "writer_sha256": writer_sha,
        "prompts": prompts,
        "tenants_v1": tenants_v1,
        "tenants_v2": tenants_v2,
        "warmup_tenants": warmup_tenants,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Stage] Done in {manifest['staged_sec']}s -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
