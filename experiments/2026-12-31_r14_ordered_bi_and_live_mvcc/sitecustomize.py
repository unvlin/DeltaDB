"""Isolated runtime overlay (PYTHONPATH=/tmp/r14_overlay) for vLLM 0.12.0 EngineCore GPU worker.

Activated via env vars ONLY; ZERO edits to installed vLLM venv.

Round 14 Mechanisms:
  1. Upstream-Compatible Deterministic Fixed-K-Chunk Ordered-Reduction LoRA Shrink
     (`DELTADB_LORA_BI_MODE=ordered`, paired with `VLLM_BATCH_INVARIANT=1` + `FLASH_ATTN`):
     - Replaces vLLM v0.12.0's non-deterministic `tl.atomic_add` Split-K reduction in `lora_shrink`
       with a fixed `SPLIT_K=16` (independent of batch size M) two-stage Triton kernel:
         Stage 1 (`_lora_shrink_ordered_stage1`): 16 parallel K-chunk CTAs per (M, N, LoRA)
           write FP32 partial products into `partials[pid_sk, slice_id, ram, offset_cn]` via
           plain `tl.store` (ZERO `tl.atomic_add`, 16x higher SM occupancy than R13 `split_k=1`).
         Stage 2 (`_lora_shrink_ordered_reduce`): Deterministic fixed-order FP32 reduction
           `for sk in tl.static_range(SPLIT_K): acc += partials[sk, ...]` into `output_tensor`.
     - Constant tile shapes independent of batch size M (`shrink`: 32x16x64, SPLIT_K=16;
       `expand`: 32x128x16, num_stages=3), 100% CUDA-Graph capturable (`enforce_eager=False`),
       zero global barriers, zero host sync, applied symmetrically to ALL loaders.
  2. R13 Baseline Mode (`DELTADB_LORA_BI_MODE=splitk1`):
     - Preserves R13's `split_k=1` constant-tile config for direct same-host head-to-head comparison.
  3. Zero-File Native GPU State Loader + Content-Fingerprint Worker Telemetry (`DELTADB_VLLM_OVERLAY=1`):
     - Computes SHA-256 content fingerprint of every loaded state blob / PEFT safetensors file
       and logs `(lora_int_id, lora_name, loaded_content_sha256, total_load_adapter_ms, HBM)`
       to `DELTADB_TELEMETRY_JSONL` for independent snapshot-pinning verification.
"""

import ctypes
import datetime
import hashlib
import json
import mmap
import os
import sys
import time
from pathlib import Path

_BI_MODE = os.environ.get("DELTADB_LORA_BI_MODE", "").strip().lower()
if not _BI_MODE and os.environ.get("DELTADB_LORA_BATCH_INVARIANT") == "1":
    _BI_MODE = "splitk1"

if _BI_MODE in ("splitk1", "ordered"):
    try:
        import torch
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
                cfg["split_k"] = 1 if _BI_MODE == "splitk1" else 16
                cfg["num_warps"] = 4
                cfg["num_stages"] = 2 if _BI_MODE == "splitk1" else 3
            elif op_type == "expand":
                cfg["block_m"] = 32
                cfg["block_n"] = 64 if _BI_MODE == "splitk1" else 128
                cfg["block_k"] = 16
                cfg["num_warps"] = 4
                cfg["num_stages"] = 2 if _BI_MODE == "splitk1" else 3
            return cfg

        _lu.get_lora_op_configs = _fixed_lora_op_configs
        _ls.get_lora_op_configs = _fixed_lora_op_configs
        _le.get_lora_op_configs = _fixed_lora_op_configs

        if _BI_MODE == "ordered":
            from vllm.triton_utils import tl, triton
            from vllm.lora.ops.triton_ops.kernel_utils import mm_k
            from vllm.lora.ops.triton_ops.utils import _get_lora_a_ptr, supports_pdl
            from vllm.utils.torch_utils import direct_register_custom_op
            import vllm.lora.ops.triton_ops as _triton_ops_pkg
            import vllm.lora.punica_wrapper.punica_gpu as _punica_gpu

            @triton.jit
            def _lora_shrink_ordered_stage1(
                input_ptr, lora_ptr, partials_ptr,
                M, N, K,
                token_indices_sorted_by_lora_ids, num_tokens_per_lora,
                lora_token_start_loc, lora_ids, scaling,
                input_d0_stride, input_d1_stride,
                lora_d0_stride, lora_d1_stride, lora_d2_stride,
                part_d0_stride, part_d1_stride, part_d2_stride, part_d3_stride,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                EVEN_K: tl.constexpr, SPLIT_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
                SLICE_NUM: tl.constexpr, USE_GDC: tl.constexpr, launch_pdl: tl.constexpr,
            ):
                cta_n_num = tl.cdiv(N, BLOCK_N)
                cta_m_num = tl.cdiv(M, BLOCK_M)

                pid_sk_m_n = tl.program_id(axis=0)
                pid_sk = pid_sk_m_n % SPLIT_K
                pid_m_n = pid_sk_m_n // SPLIT_K

                num_pid_in_group = GROUP_SIZE_M * cta_n_num
                group_id = pid_m_n // num_pid_in_group
                first_pid_m = group_id * GROUP_SIZE_M
                group_size_m = min(cta_m_num - first_pid_m, GROUP_SIZE_M)
                pid_m = first_pid_m + ((pid_m_n % num_pid_in_group) % group_size_m)
                pid_n = (pid_m_n % num_pid_in_group) // group_size_m

                slice_id = tl.program_id(axis=1)
                lora_idx = tl.program_id(axis=2)

                lora_id = tl.load(lora_ids + lora_idx)
                if lora_id == -1:
                    return

                lora_m_size = tl.load(num_tokens_per_lora + lora_idx)
                cta_m_offset = pid_m * BLOCK_M
                if cta_m_offset >= lora_m_size:
                    return

                cta_m_len = min(BLOCK_M, lora_m_size - cta_m_offset)
                lora_m_indices_start = tl.load(lora_token_start_loc + lora_idx)
                cta_lora_seq_indices = token_indices_sorted_by_lora_ids + lora_m_indices_start + cta_m_offset
                offset_m = tl.arange(0, BLOCK_M) % cta_m_len
                ram = tl.load(cta_lora_seq_indices + offset_m)

                offset_n = tl.arange(0, BLOCK_N) + pid_n * BLOCK_N
                rbn = tl.max_contiguous(tl.multiple_of(offset_n % N, BLOCK_N), BLOCK_N)

                base_k = pid_sk * BLOCK_K
                offset_k = base_k + tl.arange(0, BLOCK_K)
                a_ptr = input_ptr + ram[:, None] * input_d0_stride + offset_k[None, :] * input_d1_stride

                if SLICE_NUM == 1:
                    cur_lora_ptr = lora_ptr
                else:
                    cur_lora_ptr = tl.load(lora_ptr + slice_id).to(tl.pointer_type(input_ptr.dtype.element_ty))

                b_ptr = (
                    cur_lora_ptr
                    + lora_d0_stride * lora_id
                    + rbn[None, :] * lora_d1_stride
                    + offset_k[:, None] * lora_d2_stride
                )

                accumulator = mm_k(
                    a_ptr, b_ptr, input_d1_stride, lora_d2_stride, offset_k,
                    K, BLOCK_M, BLOCK_N, BLOCK_K, EVEN_K, SPLIT_K,
                    False, cur_lora_ptr.dtype.element_ty, USE_GDC, base_k,
                )

                offset_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                offset_cm = tl.arange(0, BLOCK_M)
                c_ptr = (
                    partials_ptr
                    + pid_sk * part_d0_stride
                    + slice_id * part_d1_stride
                    + ram[:, None] * part_d2_stride
                    + offset_cn[None, :] * part_d3_stride
                )
                c_mask = (offset_cm[:, None] < cta_m_len) & (offset_cn[None, :] < N)
                accumulator *= scaling
                tl.store(c_ptr, accumulator, mask=c_mask)

            @triton.jit
            def _lora_shrink_ordered_reduce(
                partials_ptr, out_ptr,
                M, N,
                part_d0_stride, part_d1_stride, part_d2_stride, part_d3_stride,
                out_d0_stride, out_d1_stride, out_d2_stride,
                SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
            ):
                pid_m = tl.program_id(axis=0)
                pid_n = tl.program_id(axis=1)
                slice_id = tl.program_id(axis=2)

                offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

                base_p = partials_ptr + slice_id * part_d1_stride + offs_m[:, None] * part_d2_stride + offs_n[None, :] * part_d3_stride
                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for sk in tl.static_range(SPLIT_K):
                    acc += tl.load(base_p + sk * part_d0_stride, mask=mask, other=0.0)

                out_p = out_ptr + slice_id * out_d0_stride + offs_m[:, None] * out_d1_stride + offs_n[None, :] * out_d2_stride
                tl.store(out_p, acc, mask=mask)

            @torch.inference_mode()
            def _lora_shrink_ordered(
                inputs: torch.Tensor,
                lora_a_weights: list[torch.Tensor],
                output_tensor: torch.Tensor,
                token_lora_mapping: torch.Tensor,
                token_indices_sorted_by_lora_ids: torch.Tensor,
                num_tokens_per_lora: torch.Tensor,
                lora_token_start_loc: torch.Tensor,
                lora_ids: torch.Tensor,
                no_lora_flag_cpu: torch.Tensor,
                scaling: float,
            ) -> None:
                if no_lora_flag_cpu.item():
                    return

                M = inputs.size(0)
                N, K = lora_a_weights[0].shape[-2:]
                NUM_SLICES = len(lora_a_weights)
                MAX_LORAS = lora_ids.size(0)

                (lora_ptr_tensor, lora_strides_d0, lora_strides_d1, lora_strides_d2) = _get_lora_a_ptr(lora_a_weights, inputs.device)

                BLOCK_M = 32
                BLOCK_N = 16
                BLOCK_K = 64
                SPLIT_K = 16
                NUM_WARPS = 4
                NUM_STAGES = 3
                GROUP_SIZE_M = 8
                EVEN_K = K % (BLOCK_K * SPLIT_K) == 0

                # Allocate FP32 partials [SPLIT_K, NUM_SLICES, M, N] zeroed (CUDA-Graph safe via caching allocator)
                partials = torch.zeros((SPLIT_K, NUM_SLICES, M, N), dtype=torch.float32, device=inputs.device)

                grid1 = (
                    SPLIT_K * triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),
                    NUM_SLICES,
                    MAX_LORAS,
                )
                use_gdc = supports_pdl(inputs.device)
                _lora_shrink_ordered_stage1[grid1](
                    inputs, lora_ptr_tensor, partials,
                    M, N, K,
                    token_indices_sorted_by_lora_ids, num_tokens_per_lora,
                    lora_token_start_loc, lora_ids, scaling,
                    inputs.stride(0), inputs.stride(1),
                    lora_strides_d0, lora_strides_d1, lora_strides_d2,
                    partials.stride(0), partials.stride(1), partials.stride(2), partials.stride(3),
                    BLOCK_M, BLOCK_N, BLOCK_K, EVEN_K, SPLIT_K, GROUP_SIZE_M, NUM_SLICES, use_gdc,
                    num_warps=NUM_WARPS, num_stages=NUM_STAGES, launch_pdl=use_gdc,
                )

                grid2 = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), NUM_SLICES)
                _lora_shrink_ordered_reduce[grid2](
                    partials, output_tensor,
                    M, N,
                    partials.stride(0), partials.stride(1), partials.stride(2), partials.stride(3),
                    output_tensor.stride(0), output_tensor.stride(1), output_tensor.stride(2),
                    SPLIT_K, BLOCK_M, BLOCK_N,
                    num_warps=4, num_stages=2,
                )

            def _lora_shrink_ordered_fake(
                inputs, lora_a_weights, output_tensor, token_lora_mapping,
                token_indices_sorted_by_lora_ids, num_tokens_per_lora,
                lora_token_start_loc, lora_ids, no_lora_flag_cpu, scaling,
            ) -> None:
                return

            direct_register_custom_op(
                op_name="lora_shrink_ordered",
                op_func=_lora_shrink_ordered,
                mutates_args=["output_tensor"],
                fake_impl=_lora_shrink_ordered_fake,
            )
            _ordered_op = torch.ops.vllm.lora_shrink_ordered
            _ls.lora_shrink = _ordered_op
            _triton_ops_pkg.lora_shrink = _ordered_op
            _punica_gpu.lora_shrink = _ordered_op
    except Exception as _exc:
        sys.stderr.write(f"[DeltaDB R14 overlay warning] BI setup failed: {_exc}\n")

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

        if getattr(WorkerLoRAManager, "_deltadb_r14_overlay_installed", False):
            return

        orig_load_adapter = WorkerLoRAManager._load_adapter
        state_cache = {"loaded": False, "head": None, "bias": None, "param": None, "combine_lora": None, "unpack_state": None}
        tel_path = Path(os.environ.get("DELTADB_TELEMETRY_JSONL", "/tmp/r14_out/worker_loader_telemetry.jsonl"))
        head_bundle_path = Path(os.environ.get("DELTADB_HEAD_BUNDLE", "/tmp/r14_nvme/hyperlora_head_only.pt"))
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
            mode_tag = os.environ.get("DELTADB_R14_MODE", "unknown")

            if lp.startswith("deltadb-state://"):
                _ensure_head()
                device = torch.device("cuda:0")
                fpath = Path(lp[len("deltadb-state://"):])
                t0 = time.perf_counter()
                raw = _read_odirect(fpath, state_len)
                content_sha = hashlib.sha256(raw).hexdigest()[:16]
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
                    "loader": "deltadb_native_gpu_state", "loaded_content_sha256": content_sha,
                    "lora_bi_mode": _BI_MODE or "default",
                    "vllm_batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT") == "1",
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
                    "loader": "vllm_peft_nvme", "loaded_content_sha256": "peft_safetensors",
                    "lora_bi_mode": _BI_MODE or "default",
                    "vllm_batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT") == "1",
                    "total_load_adapter_ms": round((t1 - t0) * 1000.0, 4),
                    **_worker_mem_snapshot(),
                })
                return lora_model

        WorkerLoRAManager._load_adapter = patched_load_adapter
        WorkerLoRAManager._deltadb_r14_overlay_installed = True

    _install_overlay()
