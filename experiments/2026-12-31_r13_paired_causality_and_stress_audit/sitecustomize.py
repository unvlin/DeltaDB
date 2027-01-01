"""Isolated runtime overlay (PYTHONPATH=/tmp/r13_overlay) for vLLM 0.12.0 EngineCore GPU worker.

Activated ONLY when DELTADB_VLLM_OVERLAY=1 is set. Zero edits to installed vLLM venv.

Round 13 Mechanism — Causal Isolation of Fixed-Tile split_k=1 Batch-Invariant LoRA Execution:
  - DELTADB_LORA_BATCH_INVARIANT=1 overrides `vllm.lora.ops.triton_ops.utils.get_lora_op_configs`
    symmetrically for ALL loaders (PEFT, DeltaDB Native) to enforce constant tiles and `split_k=1`.
  - Can be toggled independently from `VLLM_BATCH_INVARIANT=1` to run all 4 factorial cells:
      (0,0) default_async, (0,1) fixed_lora_only, (1,0) bi_only, (1,1) bi_lora.
  - Records worker-side & device-level memory telemetry + cold adapter load latency per load.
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

if os.environ.get("DELTADB_LORA_BATCH_INVARIANT") == "1":
    try:
        import vllm.lora.ops.triton_ops.utils as _lu
        import vllm.lora.ops.triton_ops.lora_shrink_op as _ls
        import vllm.lora.ops.triton_ops.lora_expand_op as _le

        _orig_lora_cfg = _lu.get_lora_op_configs

        def _fixed_lora_op_configs(*args, **kwargs):
            cfg = dict(_orig_lora_cfg(*args, **kwargs))
            op_type = args[0] if args else kwargs.get("op_type")
            if op_type == "shrink":
                cfg["block_m"] = 32
                cfg["block_n"] = 16
                cfg["block_k"] = 64
                cfg["split_k"] = 1
                cfg["num_warps"] = 4
                cfg["num_stages"] = 2
            elif op_type == "expand":
                cfg["block_m"] = 32
                cfg["block_n"] = 64
                cfg["block_k"] = 16
                cfg["num_warps"] = 4
                cfg["num_stages"] = 2
            return cfg

        _lu.get_lora_op_configs = _fixed_lora_op_configs
        _ls.get_lora_op_configs = _fixed_lora_op_configs
        _le.get_lora_op_configs = _fixed_lora_op_configs
    except Exception:
        pass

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

        if getattr(WorkerLoRAManager, "_deltadb_r13_overlay_installed", False):
            return

        orig_load_adapter = WorkerLoRAManager._load_adapter
        state_cache = {"loaded": False, "head": None, "bias": None, "param": None, "combine_lora": None, "unpack_state": None}
        tel_path = Path(os.environ.get("DELTADB_TELEMETRY_JSONL", "/tmp/r13_out/worker_loader_telemetry.jsonl"))
        head_bundle_path = Path(os.environ.get("DELTADB_HEAD_BUNDLE", "/tmp/r13_nvme/hyperlora_head_only.pt"))
        repo_path = os.environ.get("DELTADB_MEMDELTA_REPO", "/tmp/r5_m12/repo")

        n_layers = 36
        rank = 16
        state_len = 22 * 8 * 512 * 4
        state_shape = (1, 22, 1, 8, 512)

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
                "device_mem_used_gib": round(used_b / (1024 ** 3), 4),
            }

        def _log_tel(rec: dict) -> None:
            tel_path.parent.mkdir(parents=True, exist_ok=True)
            with open(tel_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        def patched_load_adapter(self, lora_request):
            lp = str(lora_request.lora_path)
            lid = int(lora_request.lora_int_id)
            lname = str(lora_request.lora_name)
            utc_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
            mode_tag = os.environ.get("DELTADB_R13_MODE", "unknown")

            if lp.startswith("deltadb-state://"):
                _ensure_head()
                device = torch.device("cuda:0")
                fpath = Path(lp[len("deltadb-state://"):])
                t0 = time.perf_counter()
                raw = _read_odirect(fpath, state_len)
                s_cpu = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(state_shape))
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
                _log_tel({
                    "wall_utc_iso": utc_iso, "mode": mode_tag, "lora_int_id": lid, "lora_name": lname,
                    "loader": "deltadb_native_gpu_state", "tensor_device": str(A_gpu.device),
                    "zero_d2h_adapter_export": True, "gpu_slot_copy_into_vllm": True,
                    "vllm_batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT") == "1",
                    "lora_batch_invariant_overlay": os.environ.get("DELTADB_LORA_BATCH_INVARIANT") == "1",
                    "total_load_adapter_ms": round((t2 - t0) * 1000.0, 4),
                    **_worker_mem_snapshot(),
                })
                return lora_model

            else:
                st_file = Path(lp) / "adapter_model.safetensors"
                if st_file.exists():
                    _drop_page_cache(st_file)
                t0 = time.perf_counter()
                lora_model = orig_load_adapter(self, lora_request)
                t1 = time.perf_counter()
                _log_tel({
                    "wall_utc_iso": utc_iso, "mode": mode_tag, "lora_int_id": lid, "lora_name": lname,
                    "loader": "vllm_peft_nvme", "tensor_device": "cpu",
                    "zero_d2h_adapter_export": False, "gpu_slot_copy_into_vllm": True,
                    "vllm_batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT") == "1",
                    "lora_batch_invariant_overlay": os.environ.get("DELTADB_LORA_BATCH_INVARIANT") == "1",
                    "total_load_adapter_ms": round((t1 - t0) * 1000.0, 4),
                    **_worker_mem_snapshot(),
                })
                return lora_model

        WorkerLoRAManager._load_adapter = patched_load_adapter
        WorkerLoRAManager._deltadb_r13_overlay_installed = True

    _install_overlay()
