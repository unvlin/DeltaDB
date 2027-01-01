"""Isolated runtime overlay (PYTHONPATH=/tmp/r8_overlay) for vLLM 0.12.0 EngineCore GPU worker.

Activated ONLY when DELTADB_VLLM_OVERLAY=1 is set in the experiment process environment.
Does NOT modify any file in the installed vLLM venv.

Upgrades in Round 8:
  1. Logs worker-side PyTorch allocator (allocated/reserved/max_allocated) AND device-level
     torch.cuda.mem_get_info() (total - free) + worker_pid + UTC ISO timestamps on every load.
  2. Logs exact adapter payload bytes, tensor device, dtype, scaling, zero_d2h_adapter_export,
     and gpu_slot_copy_into_vllm=True (explicitly NOT claiming zero-copy).
  3. On dedicated `audit_*` LoRA names (Part 1 only, zero overhead on timed runs), dumps loaded
     LoRAModel effective weights (lora_a, lora_b, scaling, dtype, nbytes) to /tmp/r8_out/audit_*.pt
     for exact byte/dtype/max_abs_diff comparison across PEFT, Mat18M, and Native GPU State.
"""

from __future__ import annotations

import ctypes
import datetime
import json
import mmap
import os
import sys
import time
from pathlib import Path

if os.environ.get("DELTADB_VLLM_OVERLAY") == "1":
    PAGE_SIZE = 4096
    _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
    POSIX_FADV_DONTNEED = 4

    def _drop_page_cache(path: Path) -> None:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            sz = os.fstat(fd).st_size
            _LIBC.posix_fadvise(fd, ctypes.c_longlong(0), ctypes.c_longlong(sz), ctypes.c_int(POSIX_FADV_DONTNEED))
        finally:
            os.close(fd)

    def _read_odirect(path: Path, orig_len: int) -> bytes:
        _drop_page_cache(path)
        aligned_len = ((orig_len + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        fd = os.open(str(path), os.O_RDONLY | os.O_DIRECT)
        try:
            buf = mmap.mmap(-1, aligned_len, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            try:
                mv = memoryview(buf)
                got = 0
                while got < aligned_len:
                    n = os.preadv(fd, [mv[got:]], got)
                    if n <= 0:
                        break
                    got += n
                return bytes(mv[:orig_len])
            finally:
                mv.release()
                buf.close()
        finally:
            os.close(fd)

    def _install_overlay() -> None:
        try:
            import numpy as np
            import torch
            from vllm.lora.lora_weights import LoRALayerWeights
            from vllm.lora.models import LoRAModel
            from vllm.lora.worker_manager import WorkerLoRAManager
        except Exception:
            return

        if getattr(WorkerLoRAManager, "_deltadb_r8_overlay_installed", False):
            return

        orig_load_adapter = WorkerLoRAManager._load_adapter
        state_cache = {"loaded": False, "head": None, "bias": None, "param": None, "combine_lora": None, "unpack_state": None}
        tel_path = Path(os.environ.get("DELTADB_TELEMETRY_JSONL", "/tmp/r8_out/worker_loader_telemetry.jsonl"))
        audit_dir = Path(os.environ.get("DELTADB_AUDIT_DIR", "/tmp/r8_out/tensor_audit"))
        head_bundle_path = Path(os.environ.get("DELTADB_HEAD_BUNDLE", "/tmp/r8_nvme/hyperlora_head_only.pt"))
        repo_path = os.environ.get("DELTADB_MEMDELTA_REPO", "/tmp/r5_m12/repo")

        n_layers = 36
        rank = 16
        state_len = 22 * 8 * 512 * 4      # 360,448 B (352 KiB)
        state_shape = (1, 22, 1, 8, 512)
        a_bytes = n_layers * rank * 12288 * 2
        b_bytes = n_layers * 4096 * rank * 2
        mat18m_len = a_bytes + b_bytes     # 18,874,368 B (18 MiB)

        def _ensure_head():
            if state_cache["loaded"]:
                return
            if repo_path not in sys.path:
                sys.path.insert(0, repo_path)
            from memdelta._compiler.lora.merger import combine_lora
            from memdelta.state import unpack_state

            device = torch.device("cuda:0")
            bundle = torch.load(str(head_bundle_path), map_location="cpu", weights_only=False)
            head = bundle["head"].to(device).eval()
            bias = {m: {k: v.to(device) for k, v in d.items()} for m, d in bundle["bias"].items()} if bundle["bias"] else None
            state_cache["head"] = head
            state_cache["bias"] = bias
            state_cache["param"] = next(head.parameters())
            state_cache["combine_lora"] = combine_lora
            state_cache["unpack_state"] = unpack_state
            state_cache["loaded"] = True

        def _worker_mem_snapshot() -> dict:
            free_b, total_b = torch.cuda.mem_get_info(0)
            used_b = total_b - free_b
            return {
                "worker_pid": os.getpid(),
                "worker_cuda_allocated_gib": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 4),
                "worker_cuda_reserved_gib": round(torch.cuda.memory_reserved(0) / (1024 ** 3), 4),
                "worker_cuda_max_allocated_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 4),
                "device_mem_used_gib": round(used_b / (1024 ** 3), 4),
                "device_mem_total_gib": round(total_b / (1024 ** 3), 4),
            }

        def _inspect_lora_model(lora_model) -> dict:
            total_bytes = 0
            first_dev = "unknown"
            first_dtype = "unknown"
            first_scaling = None
            n_mod = 0
            for _, lw in lora_model.loras.items():
                if lw is None:
                    continue
                n_mod += 1
                la = lw.lora_a
                lb = lw.lora_b
                if first_dev == "unknown" and la is not None:
                    first_dev = str(la.device)
                    first_dtype = str(la.dtype)
                    first_scaling = float(getattr(lw, "scaling", 1.0))
                if la is not None:
                    total_bytes += la.numel() * la.element_size()
                if lb is not None:
                    total_bytes += lb.numel() * lb.element_size()
            return {
                "n_lora_modules": n_mod,
                "adapter_payload_bytes": total_bytes,
                "tensor_device": first_dev,
                "tensor_dtype": first_dtype,
                "lora_scaling_field": first_scaling,
            }

        def _maybe_dump_audit(lora_name: str, loader: str, lora_model) -> None:
            if not lora_name.startswith("audit_"):
                return
            audit_dir.mkdir(parents=True, exist_ok=True)
            layers_dump = {}
            for mname, lw in sorted(lora_model.loras.items()):
                if lw is None:
                    continue
                layers_dump[mname] = {
                    "lora_a": lw.lora_a.detach().cpu(),
                    "lora_b": lw.lora_b.detach().cpu(),
                    "scaling": float(getattr(lw, "scaling", 1.0)),
                    "lora_alpha": getattr(lw, "lora_alpha", None),
                    "rank": getattr(lw, "rank", None),
                    "device_before_cpu": str(lw.lora_a.device),
                    "dtype": str(lw.lora_a.dtype),
                }
            torch.save({"lora_name": lora_name, "loader": loader, "layers": layers_dump}, str(audit_dir / f"{lora_name}.pt"))

        def _log_tel(rec: dict) -> None:
            tel_path.parent.mkdir(parents=True, exist_ok=True)
            with open(tel_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        def patched_load_adapter(self, lora_request):
            lp = str(lora_request.lora_path)
            lid = int(lora_request.lora_int_id)
            lname = str(lora_request.lora_name)
            utc_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

            if lp.startswith("deltadb-state://"):
                _ensure_head()
                device = torch.device("cuda:0")
                fpath = Path(lp[len("deltadb-state://"):])
                t0 = time.perf_counter()
                raw = _read_odirect(fpath, state_len)
                s_cpu = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(state_shape))
                t1 = time.perf_counter()

                with torch.no_grad():
                    s_gpu = s_cpu.to(device, non_blocking=False)
                    h_unp = state_cache["unpack_state"](s_gpu, n_layers)
                    hp = state_cache["param"]
                    l_priv = state_cache["head"](h_unp.to(device=hp.device, dtype=hp.dtype))
                    l_comb = state_cache["combine_lora"](l_priv, torch.tensor([1], device=device), lora_bias=state_cache["bias"])
                    A_gpu = l_comb["down_proj"]["A"][0].to(torch.bfloat16).contiguous()
                    B_gpu = l_comb["down_proj"]["B"][0].transpose(1, 2).to(torch.bfloat16).contiguous()
                    B_gpu.mul_(32.0)
                    loras = {
                        f"model.layers.{layer}.mlp.down_proj": LoRALayerWeights(
                            module_name=f"model.layers.{layer}.mlp.down_proj",
                            rank=rank, lora_alpha=512,
                            lora_a=A_gpu[layer], lora_b=B_gpu[layer], scaling=1.0,
                        )
                        for layer in range(n_layers)
                    }
                    lora_model = LoRAModel(lid, rank, loras)
                    torch.cuda.synchronize()
                t2 = time.perf_counter()

                _maybe_dump_audit(lname, "deltadb_native_gpu_state", lora_model)
                meta = _inspect_lora_model(lora_model)
                mem = _worker_mem_snapshot()
                _log_tel({
                    "wall_utc_iso": utc_iso,
                    "lora_int_id": lid,
                    "lora_name": lname,
                    "loader": "deltadb_native_gpu_state",
                    "zero_file_export": True,
                    "zero_d2h_adapter_export": True,
                    "gpu_slot_copy_into_vllm": True,
                    "nvme_read_ms": round((t1 - t0) * 1000.0, 4),
                    "gpu_decode_and_build_ms": round((t2 - t1) * 1000.0, 4),
                    "total_load_adapter_ms": round((t2 - t0) * 1000.0, 4),
                    **meta,
                    **mem,
                })
                return lora_model

            elif lp.startswith("deltadb-mat18m://"):
                device = torch.device("cuda:0")
                fpath = Path(lp[len("deltadb-mat18m://"):])
                t0 = time.perf_counter()
                raw = _read_odirect(fpath, mat18m_len)
                arr = np.frombuffer(raw, dtype=np.uint8).copy()
                flat_u8 = torch.from_numpy(arr)
                t1 = time.perf_counter()

                with torch.no_grad():
                    A_gpu = flat_u8[:a_bytes].view(torch.bfloat16).reshape(n_layers, rank, 12288).to(device, non_blocking=False)
                    B_gpu = flat_u8[a_bytes:].view(torch.bfloat16).reshape(n_layers, 4096, rank).to(device, non_blocking=False)
                    B_gpu.mul_(32.0)
                    loras = {
                        f"model.layers.{layer}.mlp.down_proj": LoRALayerWeights(
                            module_name=f"model.layers.{layer}.mlp.down_proj",
                            rank=rank, lora_alpha=512,
                            lora_a=A_gpu[layer], lora_b=B_gpu[layer], scaling=1.0,
                        )
                        for layer in range(n_layers)
                    }
                    lora_model = LoRAModel(lid, rank, loras)
                    torch.cuda.synchronize()
                t2 = time.perf_counter()

                _maybe_dump_audit(lname, "vllm_mem_mat18m_nvme", lora_model)
                meta = _inspect_lora_model(lora_model)
                mem = _worker_mem_snapshot()
                _log_tel({
                    "wall_utc_iso": utc_iso,
                    "lora_int_id": lid,
                    "lora_name": lname,
                    "loader": "vllm_mem_mat18m_nvme",
                    "zero_file_export": True,
                    "zero_d2h_adapter_export": True,
                    "gpu_slot_copy_into_vllm": True,
                    "nvme_read_ms": round((t1 - t0) * 1000.0, 4),
                    "h2d_and_build_ms": round((t2 - t1) * 1000.0, 4),
                    "total_load_adapter_ms": round((t2 - t0) * 1000.0, 4),
                    **meta,
                    **mem,
                })
                return lora_model

            else:
                st_file = Path(lp) / "adapter_model.safetensors"
                if st_file.exists():
                    _drop_page_cache(st_file)
                t0 = time.perf_counter()
                lora_model = orig_load_adapter(self, lora_request)
                t1 = time.perf_counter()

                _maybe_dump_audit(lname, "vllm_peft_nvme", lora_model)
                meta = _inspect_lora_model(lora_model)
                mem = _worker_mem_snapshot()
                _log_tel({
                    "wall_utc_iso": utc_iso,
                    "lora_int_id": lid,
                    "lora_name": lname,
                    "loader": "vllm_peft_nvme",
                    "zero_file_export": False,
                    "zero_d2h_adapter_export": False,
                    "gpu_slot_copy_into_vllm": True,
                    "total_load_adapter_ms": round((t1 - t0) * 1000.0, 4),
                    **meta,
                    **mem,
                })
                return lora_model

        WorkerLoRAManager._load_adapter = patched_load_adapter
        WorkerLoRAManager._deltadb_r8_overlay_installed = True

    _install_overlay()
