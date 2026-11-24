import logging
import os
from contextvars import ContextVar
from functools import cache

import torch

from hcu_sglang.utils.detection import is_hcu_native_fp8_supported

_WINDOW_LEFT = 4095
_SKIP_FULL_KV = ContextVar("minimax_dspark_skip_full_kv", default=None)
LOGGER = logging.getLogger(__name__)


class _DraftSwaForward:
    def __init__(self, fallback, page_size):
        self.fallback = fallback
        self.page_size = page_size
        self.kernel = None

    def __call__(
        self, q_extend, k_extend, v_extend, o_extend, k_buffer, v_buffer,
        qo_indptr, kv_indptr, kv_indices, custom_mask, is_causal, mask_indptr,
        max_len_extend, k_scale, v_scale, sm_scale, *, logit_cap=0,
        sliding_window_size=-1, sinks=None, window_kv_offsets=None,
        xai_temperature_len=-1, max_bs=None,
    ):
        bs = qo_indptr.numel() - 1
        rows = bs * 7
        if (
            sliding_window_size != _WINDOW_LEFT
            or custom_mask is not None
            or sinks is not None
            or logit_cap
            or (xai_temperature_len is not None and xai_temperature_len > 0)
            or max_len_extend != 7
            or bs <= 0
            or kv_indptr.shape != qo_indptr.shape
            or not kv_indices.numel()
            or not q_extend.is_cuda
            or q_extend.dtype != torch.bfloat16
            or q_extend.shape != o_extend.shape
            or q_extend.shape != (rows, 64, 128)
            or any(t.shape != (rows, 4, 128) or t.dtype != q_extend.dtype
                   for t in (k_extend, v_extend))
            or k_buffer.shape != v_buffer.shape
            or k_buffer.dtype != v_buffer.dtype
            or k_buffer.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
            or any(t.ndim != 3 or t.shape[1:] != (4, 128) or t.stride(-1) != 1
                   for t in (k_buffer, v_buffer))
            or any(t.stride(-1) != 1 for t in (q_extend, k_extend, v_extend, o_extend))
        ):
            if self.fallback is None:
                return False
            return self.fallback(
                q_extend, k_extend, v_extend, o_extend, k_buffer, v_buffer,
                qo_indptr, kv_indptr, kv_indices, custom_mask, is_causal, mask_indptr,
                max_len_extend, k_scale, v_scale, sm_scale, logit_cap=logit_cap,
                sliding_window_size=sliding_window_size, sinks=sinks,
                window_kv_offsets=window_kv_offsets,
                xai_temperature_len=xai_temperature_len, max_bs=max_bs,
            )

        if self.kernel is None:
            from ...kernels.minimax_draft_swa import VerifyMLA

            self.kernel = VerifyMLA(
                max(bs, max_bs or 0), 64, 128, 128, 7,
                device=q_extend.device, kv_group_num=16,
            )
        self.kernel.grow_buffers(bs)
        self.kernel(
            q_extend, k_extend, v_extend, k_buffer, v_buffer,
            qo_indptr, kv_indptr, kv_indices, sm_scale,
            o_out=o_extend, k_scale=k_scale, v_scale=v_scale,
            is_causal=is_causal, page_size=self.page_size,
            sliding_window_size=sliding_window_size,
        )
        return True


def _enable_draft_swa(_result, backend, model_runner, *args, **kwargs):
    arches = model_runner.model_config.hf_config.architectures or ()
    if (
        os.getenv("SGLANG_MINIMAX_M31_DRAFT_SPLITKV", "1") != "1"
        or not model_runner.is_draft_worker
        or "DSparkMiniMaxDraftModel" not in arches
        or not model_runner.spec_algorithm.is_dspark()
        or backend.topk != 1
        or backend.use_mla
        or backend.dcp_size != 1
        or not is_hcu_native_fp8_supported()
    ):
        return

    if backend.use_verify_shared_kv:
        fallback = backend.verify_shared_kv_fwd
    elif backend.use_verify_splitkv:
        fallback = backend.verify_splitkv_fwd
    else:
        fallback = None
    backend.verify_shared_kv_fwd = torch.compiler.disable(
        _DraftSwaForward(fallback, backend.page_size)
    )
    backend.use_verify_shared_kv = True

    if os.getenv("M31_FOLLOW_DRAFT_SWA_ONLY") == "1":
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        layers = getattr(model_runner.model, "layers", ())
        backend._m31_draft_swa_only = (
            not backend.enable_deterministic
            and (backend.use_sliding_window_kv_pool or type(backend.token_to_kv_pool) is MHATokenToKVPool)
            and backend.sliding_window_size == _WINDOW_LEFT
            and len(layers) == 5
            and all(layer.self_attn.attn.sliding_window_size == _WINDOW_LEFT
                    and not layer.self_attn.attn.is_cross_attention for layer in layers)
        )
        LOGGER.info(
            "MiniMax all-SWA draft metadata eligible=%s pool=%s backend_window=%s layer_windows=%s deterministic=%s",
            backend._m31_draft_swa_only,
            type(backend.token_to_kv_pool).__name__,
            backend.sliding_window_size,
            [layer.self_attn.attn.sliding_window_size for layer in layers],
            backend.enable_deterministic,
        )


@cache
def _announce_window_only():
    LOGGER.info("MiniMax DSpark draft graph skips full KV index gather (all layers SWA)")


def _draft_window_only(original, backend, plan, bs, seq_lens, forward_mode, spec_info,
                       req_pool_indices):
    if not (
        getattr(backend, "_m31_draft_swa_only", False)
        and forward_mode.is_draft_extend_v2()
        and backend.cuda_graph_window_kv_indices is not None
        and backend.cuda_graph_window_kv_indices is not backend.cuda_graph_kv_indices
    ):
        return original(backend, plan, bs, seq_lens, forward_mode, spec_info, req_pool_indices)
    token = _SKIP_FULL_KV.set(backend)
    try:
        return original(backend, plan, bs, seq_lens, forward_mode, spec_info, req_pool_indices)
    finally:
        _SKIP_FULL_KV.reset(token)


def _draft_verify_window_only(original, backend, plan, bs, seq_lens, spec_info,
                              req_pool_indices):
    args = backend, plan, bs, seq_lens, spec_info, req_pool_indices
    if not (
        getattr(backend, "_m31_draft_swa_only", False)
        and backend._target_verify_num_tokens_per_req(spec_info) == 7
        and backend.cuda_graph_window_kv_indices is not None
        and backend.cuda_graph_window_kv_indices is not backend.cuda_graph_kv_indices
    ):
        return original(*args)
    # DSpark runs its five window-only layers in TARGET_VERIFY mode as well.
    token = _SKIP_FULL_KV.set(backend)
    try:
        return original(*args)
    finally:
        _SKIP_FULL_KV.reset(token)


def _skip_full_kv_gather(original, backend, plan, bs, seq_lens, req_pool_indices,
                        kv_indices, kv_indptr=None):
    if _SKIP_FULL_KV.get() is not backend or kv_indices is not backend.cuda_graph_kv_indices:
        return original(backend, plan, bs, seq_lens, req_pool_indices, kv_indices, kv_indptr)
    if kv_indptr is None:
        kv_indptr = backend.kv_indptr[: bs + 1]
    # Keep the prefix pointer. Every draft layer reads the original window
    # index rail, which the enclosing metadata function still fills.
    kv_indptr[1:] = torch.cumsum(seq_lens, dim=0)
    if bs == 16:
        _announce_window_only()
    return kv_indptr


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.attention.triton_backend.TritonAttnBackend.__init__",
        _enable_draft_swa,
        HookType.AFTER,
    )

    if os.getenv("M31_FOLLOW_DRAFT_SWA_ONLY") == "1":
        target = "sglang.srt.layers.attention.triton_backend.TritonAttnBackend."
        HookRegistry.register(target + "_update_target_verify_buffers",
                              _draft_verify_window_only, HookType.AROUND)
        HookRegistry.register(target + "_update_draft_extend_buffers",
                              _draft_window_only, HookType.AROUND)
        HookRegistry.register(target + "_fill_kv_indptr_and_indices",
                              _skip_full_kv_gather, HookType.AROUND)
