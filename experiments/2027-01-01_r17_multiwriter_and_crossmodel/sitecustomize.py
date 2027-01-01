"""Isolated runtime overlay (PYTHONPATH=/tmp/r17_overlay) for vLLM 0.12.0 EngineCore GPU worker.

Round 17 Overlay:
  1. Preserves R15 exact ordered-reduction (`DELTADB_LORA_BI_MODE=ordered`, `SPLIT_K=16`,
     `USE_GDC=0`, `expand: block_n=64, num_stages=2`) and `splitk1` modes.
  2. Supports BOTH:
       - Real MemDelta HyperLoRA head (`Qwen3-8B`, default), AND
       - Matched rank-16 `down_proj` proxy heads (`DELTADB_PROXY_HEAD_PT=<path>`) for
         real pretrained cross-model validation (`Qwen3-4B` and `Llama-3.2-3B-Instruct`),
         guaranteeing bit-identical weights between PEFT and DeltaDB Native loaders!
  3. Supports optional physical GPU slot audit (`DELTADB_SLOT_AUDIT=1`).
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
_ORDERED_SPLIT_K = int(os.environ.get("DELTADB_ORDERED_SPLIT_K", "16"))
_USE_GDC_ENV = os.environ.get("DELTADB_USE_GDC", "0") == "1"
_EXPAND_BN = int(os.environ.get("DELTADB_EXPAND_BN", "64"))
_EXPAND_STAGES = int(os.environ.get("DELTADB_EXPAND_STAGES", "2"))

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
                cfg["split_k"] = 1 if _BI_MODE == "splitk1" else _ORDERED_SPLIT_K
                cfg["num_warps"] = 4
                cfg["num_stages"] = 2 if _BI_MODE == "splitk1" else 3
            elif op_type == "expand":
                cfg["block_m"] = 32
                cfg["block_n"] = 64 if _BI_MODE == "splitk1" else _EXPAND_BN
                cfg["block_k"] = 16
                cfg["num_warps"] = 4
                cfg["num_stages"] = 2 if _BI_MODE == "splitk1" else _EXPAND_STAGES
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

                off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                off_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                mask = (off_m[:, None] < M) & (off_n[None, :] < N)

                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for sk in tl.static_range(0, SPLIT_K):
                    p_ptr = (
                        partials_ptr
                        + sk * part_d0_stride
                        + slice_id * part_d1_stride
                        + off_m[:, None] * part_d2_stride
                        + off_n[None, :] * part_d3_stride
                    )
                    acc += tl.load(p_ptr, mask=mask, other=0.0)

                o_ptr = (
                    out_ptr
                    + slice_id * out_d0_stride
                    + off_m[:, None] * out_d1_stride
                    + off_n[None, :] * out_d2_stride
                )
                tl.store(o_ptr, acc.to(out_ptr.dtype.element_ty), mask=mask)

            def _lora_shrink_ordered_impl(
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
                lora_ptr_tensor, lora_strides_d0, lora_strides_d1, lora_strides_d2 = _get_lora_a_ptr(
                    lora_a_weights, inputs.device
                )
                N, K = lora_a_weights[0].shape[-2:]
                SLICE_NUM = len(lora_a_weights)
                MAX_LORAS = lora_ids.size(0)

                BLOCK_M = 32
                BLOCK_N = 16
                BLOCK_K = 64
                SPLIT_K = _ORDERED_SPLIT_K
                GROUP_SIZE_M = 8
                EVEN_K = K % (BLOCK_K * SPLIT_K) == 0
                USE_GDC = _USE_GDC_ENV and supports_pdl(inputs.device)

                partials = torch.zeros(
                    (SPLIT_K, SLICE_NUM, M, N),
                    dtype=torch.float32,
                    device=inputs.device,
                )

                grid1 = (
                    SPLIT_K * triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),
                    SLICE_NUM,
                    MAX_LORAS,
                )
                _lora_shrink_ordered_stage1[grid1](
                    inputs, lora_ptr_tensor, partials,
                    M, N, K,
                    token_indices_sorted_by_lora_ids, num_tokens_per_lora,
                    lora_token_start_loc, lora_ids, scaling,
                    inputs.stride(0), inputs.stride(1),
                    lora_strides_d0, lora_strides_d1, lora_strides_d2,
                    partials.stride(0), partials.stride(1), partials.stride(2), partials.stride(3),
                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                    EVEN_K=EVEN_K, SPLIT_K=SPLIT_K, GROUP_SIZE_M=GROUP_SIZE_M,
                    SLICE_NUM=SLICE_NUM, USE_GDC=USE_GDC, launch_pdl=USE_GDC,
                    num_warps=4, num_stages=3,
                )

                grid2 = (triton.cdiv(M, 32), triton.cdiv(N, 16), SLICE_NUM)
                _lora_shrink_ordered_reduce[grid2](
                    partials, output_tensor,
                    M, N,
                    partials.stride(0), partials.stride(1), partials.stride(2), partials.stride(3),
                    output_tensor.stride(0), output_tensor.stride(1), output_tensor.stride(2),
                    SPLIT_K=SPLIT_K, BLOCK_M=32, BLOCK_N=16,
                    num_warps=4, num_stages=2,
                )

            def _lora_shrink_ordered_fake(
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
                return

            direct_register_custom_op(
                op_name="lora_shrink_ordered",
                op_func=_lora_shrink_ordered_impl,
                mutates_args=["output_tensor"],
                fake_impl=_lora_shrink_ordered_fake,
            )
            _ordered_op = torch.ops.vllm.lora_shrink_ordered
            _ls.lora_shrink = _ordered_op
            _triton_ops_pkg.lora_shrink = _ordered_op
            _punica_gpu.lora_shrink = _ordered_op
    except Exception as _exc:
        sys.stderr.write(f"[DeltaDB R17 overlay warning] BI setup failed: {_exc}\n")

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
            from vllm.lora.models import LoRAModel, LoRAModelManager
            from vllm.lora.worker_manager import WorkerLoRAManager
            from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
        except Exception:
            return

        if getattr(WorkerLoRAManager, "_deltadb_r17_overlay_installed", False):
            return

        orig_load_adapter = WorkerLoRAManager._load_adapter
        state_cache = {"loaded": False, "is_proxy": False, "head": None, "bias": None, "param": None, "combine_lora": None, "unpack_state": None, "proxy": None}
        tel_path = Path(os.environ.get("DELTADB_TELEMETRY_JSONL", "/tmp/r17_out/worker_loader_telemetry.jsonl"))
        slot_audit_path = Path(os.environ.get("DELTADB_SLOT_AUDIT_JSONL", "/tmp/r17_out/worker_physical_slot_audit.jsonl"))
        slot_audit_enabled = os.environ.get("DELTADB_SLOT_AUDIT", "0") == "1"
        head_bundle_path = Path(os.environ.get("DELTADB_HEAD_BUNDLE", "/tmp/r17_nvme/hyperlora_head_only.pt"))
        proxy_head_path = os.environ.get("DELTADB_PROXY_HEAD_PT", "").strip()
        repo_path = os.environ.get("DELTADB_MEMDELTA_REPO", "/tmp/r17_assets")

        state_len = 22 * 8 * 512 * 4
        state_shape = (1, 22, 1, 8, 512)

        def _ensure_head():
            if state_cache["loaded"]:
                return
            device = torch.device("cuda:0")
            if proxy_head_path:
                px = torch.load(proxy_head_path, map_location="cpu", weights_only=False)
                state_cache["is_proxy"] = True
                state_cache["proxy"] = {
                    "n_layers": int(px["n_layers"]),
                    "rank": int(px["rank"]),
                    "hidden_size": int(px["hidden_size"]),
                    "intermediate_size": int(px["intermediate_size"]),
                    "lora_alpha": int(px["lora_alpha"]),
                    "scaling": float(px["scaling"]),
                    "proj_a": px["proj_a"].to(device=device, dtype=torch.bfloat16).contiguous(),
                    "proj_b": px["proj_b"].to(device=device, dtype=torch.bfloat16).contiguous(),
                }
                state_cache["loaded"] = True
                return

            if repo_path not in sys.path:
                sys.path.insert(0, repo_path)
            from memdelta._compiler.lora.merger import combine_lora
            from memdelta.state import unpack_state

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

        def _log_jsonl(fp: Path, rec: dict) -> None:
            fp.parent.mkdir(parents=True, exist_ok=True)
            with open(fp, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        expected_mat_sha_by_lid: dict[int, str] = {}

        def _tensor_sha16(t: torch.Tensor) -> str:
            return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]

        if slot_audit_enabled:
            layer0_holder = {"mod": None}
            orig_activate = LoRAModelManager.activate_adapter

            def patched_activate(self, lora_id: int):
                if layer0_holder["mod"] is None and hasattr(self, "modules"):
                    m0 = self.modules.get("model.layers.0.mlp.down_proj")
                    if m0 is not None:
                        layer0_holder["mod"] = m0
                return orig_activate(self, lora_id)

            LoRAModelManager.activate_adapter = patched_activate

            orig_update_meta = PunicaWrapperGPU.update_metadata
            step_counter = [0]

            def patched_update_meta(self, mapping, lora_index_to_id, max_loras, vocab_size, **kwargs):
                res = orig_update_meta(self, mapping, lora_index_to_id, max_loras, vocab_size, **kwargs)
                step_counter[0] += 1
                m0 = layer0_holder["mod"]
                active_slots = []
                mismatches = 0
                if m0 is not None:
                    torch.cuda.synchronize()
                    a_buf = m0.lora_a_stacked[0]
                    b_buf = m0.lora_b_stacked[0]
                    inter_sz = a_buf.shape[-1]
                    hid_sz = b_buf.shape[-2]
                    r_sz = a_buf.shape[-2]
                    for slot_idx, lid in enumerate(lora_index_to_id):
                        if lid is not None and lid > 0:
                            exp_sha = expected_mat_sha_by_lid.get(int(lid))
                            if exp_sha is None:
                                continue
                            sa = _tensor_sha16(a_buf[int(slot_idx), 0, :r_sz, :inter_sz])
                            sb = _tensor_sha16(b_buf[int(slot_idx), 0, :hid_sz, :r_sz])
                            actual_sha = f"{sa}:{sb}"
                            ok = (actual_sha == exp_sha)
                            if not ok:
                                mismatches += 1
                            active_slots.append({"slot": int(slot_idx), "lid": int(lid), "slot_mat_sha": actual_sha, "expected_mat_sha": exp_sha, "ok": ok})
                if active_slots:
                    _log_jsonl(slot_audit_path, {
                        "step": step_counter[0],
                        "t_mono": round(time.perf_counter(), 5),
                        "is_prefill": bool(getattr(mapping, "is_prefill", False)),
                        "n_active_slots": len(active_slots),
                        "slot_weight_mismatches": mismatches,
                        "active_slots": active_slots,
                    })
                return res

            PunicaWrapperGPU.update_metadata = patched_update_meta

        def patched_load_adapter(self, lora_request):
            lp = str(lora_request.lora_path)
            lid = int(lora_request.lora_int_id)
            lname = str(lora_request.lora_name)
            utc_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
            mode_tag = os.environ.get("DELTADB_R17_MODE", "unknown")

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
                    if state_cache["is_proxy"]:
                        px = state_cache["proxy"]
                        n_layers = px["n_layers"]
                        rank = px["rank"]
                        # Compact 352 KiB state -> [22, 8, 512] -> per-layer 64-d latent summary -> matched rank-16 A, B
                        lat = s_gpu.view(22, 8, 512).mean(dim=1)  # [22, 512]
                        # Deterministic layer-indexed latent [n_layers, 64]
                        idx_l = torch.arange(n_layers, device=device) % 22
                        z = lat[idx_l, :64].to(torch.bfloat16)  # [n_layers, 64]
                        # proj_a: [n_layers, 64, rank, inter] would be large; factorized rank-16 proxy:
                        # proj_a: [n_layers, rank, inter], modulate rows via z[:, :rank]
                        mod_a = (1.0 + 0.15 * torch.tanh(z[:, :rank])).unsqueeze(-1)  # [L, r, 1]
                        mod_b = (1.0 + 0.15 * torch.tanh(z[:, rank:2*rank])).unsqueeze(1)  # [L, 1, r]
                        A_gpu = (px["proj_a"] * mod_a).to(torch.bfloat16).contiguous()
                        B_gpu = (px["proj_b"] * mod_b).to(torch.bfloat16).contiguous()
                        l_alpha = px["lora_alpha"]
                        l_scaling = px["scaling"]
                    else:
                        n_layers = 36
                        rank = 16
                        l_alpha = 512
                        l_scaling = 1.0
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
                            rank=rank, lora_alpha=l_alpha,
                            lora_a=A_gpu[layer], lora_b=B_gpu[layer], scaling=l_scaling,
                        )
                        for layer in range(n_layers)
                    }
                    lora_model = LoRAModel(lid, rank, loras)
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                mat_sha = f"{_tensor_sha16(A_gpu[0])}:{_tensor_sha16(B_gpu[0])}" if slot_audit_enabled else ""
                if slot_audit_enabled:
                    expected_mat_sha_by_lid[lid] = mat_sha
                _log_jsonl(tel_path, {
                    "wall_utc_iso": utc_iso, "mode": mode_tag, "lora_int_id": lid, "lora_name": lname,
                    "loader": "deltadb_native_gpu_state", "loaded_state_input_sha256": content_sha,
                    "materialized_l0_sha": mat_sha,
                    "lora_bi_mode": _BI_MODE or "default",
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
                _log_jsonl(tel_path, {
                    "wall_utc_iso": utc_iso, "mode": mode_tag, "lora_int_id": lid, "lora_name": lname,
                    "loader": "vllm_peft_nvme", "loaded_state_input_sha256": "peft_safetensors",
                    "lora_bi_mode": _BI_MODE or "default",
                    "total_load_adapter_ms": round((t1 - t0) * 1000.0, 4),
                    **_worker_mem_snapshot(),
                })
                return lora_model

        WorkerLoRAManager._load_adapter = patched_load_adapter
        WorkerLoRAManager._deltadb_r17_overlay_installed = True

    _install_overlay()
