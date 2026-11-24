import logging
import os
from functools import cache

import torch


LOG = logging.getLogger(__name__)


def resolve_single_dispatcher(dispatcher):
    from sglang.srt.batch_overlap.two_batch_overlap import MaybeTboDeepEPDispatcher

    from .deepep_current import DeepEPDispatcher

    if isinstance(dispatcher, MaybeTboDeepEPDispatcher) and len(dispatcher._inners) == 1:
        dispatcher = dispatcher._inners[0]
    return dispatcher if isinstance(dispatcher, DeepEPDispatcher) else None


@cache
def _announce_decode():
    LOG.info("MiniMax Decode shared expert overlap active")


@cache
def _announce_shared_int8():
    LOG.info("MiniMax BS128 shared expert uses exact SwiGLU INT8 fusion")


def _project_down(shared, gate_up):
    if os.getenv("M31_FOLLOW_SHARED_INT8") == "1" and gate_up.shape == (128, 6144):
        from sglang.srt.distributed.device_communicators.pynccl_allocator import use_symmetric_memory
        from sglang.srt.layers.dp_attention import is_allocation_symmetric
        from sglang.srt.runtime_context import get_forward, get_parallel

        down = shared.down_proj
        if (
            gate_up.dtype == torch.bfloat16
            and gate_up.is_contiguous()
            and shared.fuse_swiglu_oai_mxfp8
            and shared.swiglu_alpha == 1.702
            and shared.swiglu_limit == 7.0
            and down.input_is_parallel
            and down.parallel_group == "replicated"
            and down.input_size_per_partition == 3072
            and down.bias is None
            and not (down.reduce_results or down.use_dp_attention_reduce or down.use_decode_attn_tp)
            and getattr(down.quant_method, "supports_prequantized_input", False)
            and not get_forward().sp_active
        ):
            from .minimax_m31_shared_int8 import quantize

            q, scale = quantize(gate_up)
            with use_symmetric_memory(get_parallel().tp_group, disabled=not is_allocation_symmetric()):
                result = down.quant_method.apply(down, gate_up[:, :q.shape[1]], bias=None,
                                                 input_quant_args=(q, scale))
            _announce_shared_int8()
            return result

    x = shared._swiglu_oai_mxfp8(gate_up)
    if x is None:
        x = shared.act_fn(gate_up)
    output, _ = shared.down_proj(x)
    return output


def _shared_in_receive_windows(moe, hidden_states, dispatcher):
    shared = moe.shared_experts
    low_latency = dispatcher._low_latency_dispatcher
    gate_up = shared_output = None

    def project_gate_up(_dispatcher):
        nonlocal gate_up
        gate_up, _ = shared.gate_up_proj(hidden_states)

    def project_down(_dispatcher):
        nonlocal shared_output
        shared_output = _project_down(shared, gate_up)

    topk = moe.topk(hidden_states, moe._compute_router_logits(hidden_states))
    recv_hook = low_latency.return_recv_hook
    low_latency.return_recv_hook = True
    handles = []
    try:
        handles.append(dispatcher.register_deepep_combine_hook(project_down))
        handles.append(dispatcher.register_deepep_dispatch_hook(project_gate_up))
        routed = moe.experts(hidden_states, topk)
        if shared_output is None:
            raise RuntimeError("DeepEP did not complete the MiniMax shared expert projections")
        return routed + shared_output
    finally:
        for handle in handles:
            handle.remove()
        low_latency.return_recv_hook = recv_hook


def _forward_deepep(original, moe, hidden_states, forward_batch):
    if (
        os.getenv("SGLANG_MINIMAX_DECODE_SHARED_OVERLAP", "1") != "1"
        or not torch.version.hip
        or hidden_states.shape[0] == 0
        or moe.shared_experts is None
        or moe.num_fused_shared_experts
        or not getattr(moe.experts, "_minimax_w4a8_hipc", False)
        or not (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
    ):
        return original(moe, hidden_states, forward_batch)

    from sglang.srt.layers.moe.utils import is_sbo_enabled, is_tbo_enabled
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    dispatcher = resolve_single_dispatcher(moe.experts.dispatcher)
    if (
        parallel.attn_dp_size != 8
        or parallel.moe_ep_size != 8
        or is_sbo_enabled()
        or is_tbo_enabled()
        or dispatcher is None
        or not dispatcher.deepep_mode.enable_low_latency()
        or dispatcher._get_impl() is not dispatcher._low_latency_dispatcher
    ):
        return original(moe, hidden_states, forward_batch)
    _announce_decode()
    return _shared_in_receive_windows(moe, hidden_states, dispatcher)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.minimax_m3.MiniMaxM3MoE.forward_deepep",
        _forward_deepep,
        HookType.AROUND,
    )
