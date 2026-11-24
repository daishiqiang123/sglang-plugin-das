import os
from functools import cache

import torch

from . import minimax_m31_flashmla as native

_FP8 = torch.float8_e4m3fn
_HEAD_COUNTS = (64, 4, 4, 128)


def _eligible_attention(attn, mode):
    return not (
        os.getenv("SGLANG_M3_OPTIMIZE_SPARSE_ATTN_PREP", "1") != "1"
        or os.getenv("SGLANG_MINIMAX_INDEX_FP8") != "dot"
        or not torch.version.hip
        or not (mode.is_decode() or mode.is_target_verify())
        or not attn.is_sparse_attention_layer
        or not attn.disable_index_value
        or not attn.use_gemma_norm
        or attn.qk_norm_type != "per_head"
        or attn.index_rotary_emb is not attn.rotary_emb
        or (attn.num_heads, attn.num_kv_heads, attn.num_idx_heads, attn.head_dim) != _HEAD_COUNTS
        or attn.idx_head_dim != 128
        or not 0 < attn.rotary_dim <= 128
        or attn.rotary_dim % 2
        or os.getenv("SGLANG_MINIMAX_KV_CALIBRATION_DIR")
        or os.getenv("SGLANG_USE_LIGHTOP_MINIMAX_QK_ROPE") == "1"
    )


def _eligible_sparse_backend(attn, mode):
    from sglang.srt.model_executor.forward_context import get_forward_context, has_forward_context
    from sglang.srt.runtime_context import get_memory, get_model, get_parallel

    if (
        not has_forward_context()
        or get_model().quantization != "slimquant_w4a8_marlin"
        or get_parallel().dcp_size != 1
    ):
        return None
    sparse = native.sparse_backend_for_mode(get_forward_context().attn_backend, mode)
    hisparse = get_memory().enable_hisparse
    if hisparse and (
        os.getenv("M31_HISPARSE_FUSED_QK_CACHE", "0") != "1"
        or not mode.is_target_verify()
        or sparse is None
        or sparse.hisparse_coordinator is None
        or not getattr(sparse.kv_pool, "_enable_hisparse", False)
        or sparse._loc_mapping is None
    ):
        return None
    layer = attn.attn
    if (
        sparse is None
        or sparse.is_npu
        or (sparse._loc_mapping is not None and not hisparse)
        or sparse.indexer_cp is not None
        or (sparse.hisparse_coordinator is not None and not hisparse)
        or sparse.score_type != "max"
        or sparse.block_size_k != 128
        or sparse.page_size != 128
        or sparse.topk_blocks != 16
        or sparse.fp8_attn_gemm
        or layer.layer_id not in sparse.disable_value_layer_ids
        or any(s not in (None, 1.0) for s in (
            layer.q_scale_float, layer.k_scale_float, layer.v_scale_float,
            layer.idx_q_scale_float, layer.idx_k_scale_float,
        ))
        or not native.flash_mla_gfx938_available()
        or not native.flash_mla_stage1_fp8_available()
        or not native.flash_mla_stage1_graph_available()
    ):
        return None
    return sparse


def _prepare_buffers(attn, inputs, positions, batch):
    mode = batch.forward_mode
    if not _eligible_attention(attn, mode):
        return None

    q = inputs[0]
    rows = q.shape[0]
    loc = batch.out_cache_loc
    cos_sin = attn.rotary_emb.cos_sin_cache
    norms = (attn.q_norm, attn.k_norm, attn.index_q_norm, attn.index_k_norm)
    if (
        not rows
        or not q.is_cuda
        or any(x.shape != (rows, width) or x.dtype != torch.bfloat16 or x.device != q.device
               for x, width in zip(inputs, (8192, 512, 512, 512, 128)))
        or not isinstance(loc, torch.Tensor)
        or any(
            x.shape != (rows,)
            or not x.is_contiguous()
            or x.device != q.device
            or x.dtype not in (torch.int32, torch.int64)
            for x in (positions, loc)
        )
        or cos_sin.device != q.device
        or not cos_sin.is_contiguous()
        or any(
            n.variance_epsilon != norms[0].variance_epsilon
            or n.weight.shape != (128,)
            or n.weight.dtype != norms[0].weight.dtype
            or n.weight.device != q.device
            or not n.weight.is_contiguous()
            for n in norms
        )
    ):
        return None

    sparse = _eligible_sparse_backend(attn, mode)
    if sparse is None:
        return None
    layer = attn.attn
    pool = sparse.kv_pool
    mapping = (
        sparse.hisparse_coordinator.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping
        if getattr(pool, "_enable_hisparse", False)
        else None
    )
    caches = (*pool.get_kv_buffer(layer.layer_id), pool.get_index_k_buffer(layer.layer_id))
    if any(
        x.dtype != _FP8
        or x.device != q.device
        or x.ndim != 3
        or x.shape[1:] != (heads, 128)
        or not x.is_contiguous()
        for x, heads in zip(caches, (4, 4, 1))
    ):
        return None
    return caches, mapping


def _prepare_native(attn, inputs, positions, batch, caches, mapping, packed):
    if (
        os.getenv("M31_ALIGN_NATIVE_QK") != "1"
        or not batch.forward_mode.is_target_verify()
        or inputs[0].shape[0] != 128
        or mapping is None
        or mapping.dtype != torch.int64
        or attn.rotary_dim != 64
        or not attn.rotary_emb.is_neox_style
    ):
        return None
    from m31_qkv_followup import qk_cache

    weights = [norm.weight for norm in (attn.q_norm, attn.k_norm, attn.index_q_norm, attn.index_k_norm)]
    cos_sin = attn.rotary_emb.cos_sin_cache
    if (
        any(weight.dtype != torch.bfloat16 or weight.data_ptr() % 16 for weight in weights)
        or cos_sin.dtype not in (torch.bfloat16, torch.float32)
        or cos_sin.data_ptr() % 16
        or cos_sin.shape[-1] != 64
        or any(cache.data_ptr() % 16 for cache in caches)
    ):
        return None
    if packed is None:
        packed = torch.cat(inputs, dim=1)
    elif packed.stride(1) != 1 or packed.stride(0) % 8 or packed.data_ptr() % 16:
        return None
    q, idx_q = qk_cache(
        packed, weights, positions.to(torch.int64), cos_sin,
        attn.q_norm.variance_epsilon, batch.out_cache_loc.to(torch.int64),
        mapping, *caches, 16,
    )
    return q, inputs[1], idx_q, inputs[4]


def _prepare(attn, inputs, positions, batch, packed=None):
    prepared = _prepare_buffers(attn, inputs, positions, batch)
    if prepared is None:
        return None
    caches, mapping = prepared

    native_result = _prepare_native(attn, inputs, positions, batch, caches, mapping, packed)
    if native_result is not None:
        attn._mark_sparse_kv_cached_by_fusion(batch, attn.attn.layer_id)
        return native_result

    from ...kernels.minimax_sparse_fp8_prepare import sparse_qk_index_gemma_rmsnorm_rope_cache

    result = sparse_qk_index_gemma_rmsnorm_rope_cache(
        *inputs, *caches, batch.out_cache_loc,
        attn.q_norm.weight, attn.k_norm.weight,
        attn.index_q_norm.weight, attn.index_k_norm.weight,
        positions, attn.rotary_emb.cos_sin_cache, attn.q_norm.variance_epsilon,
        attn.head_dim, attn.rotary_dim, attn.rotary_emb.is_neox_style,
        fp8_cache=True, main_cache_mapping=mapping,
    )
    attn._mark_sparse_kv_cached_by_fusion(batch, attn.attn.layer_id)
    return result


def _prepare_packed(original, attn, packed_qkv, positions, forward_batch):
    if packed_qkv.ndim == 2 and packed_qkv.shape[1] == 9856 and attn.disable_index_value:
        q, k, v, idx_q, idx_k = packed_qkv.split((8192, 512, 512, 512, 128), dim=1)
        result = _prepare(attn, (q, k, v, idx_q, idx_k), positions, forward_batch, packed_qkv)
        if result is not None:
            q_out, k_out, idx_q_out, idx_k_out = result
            return q_out, k_out, v, idx_q_out, idx_k_out, None
    return original(attn, packed_qkv, positions, forward_batch)


def _prepare_split(original, attn, positions, q, k, v, idx_q, idx_k, idx_v, forward_batch):
    if idx_v is None:
        result = _prepare(attn, (q, k, v, idx_q, idx_k), positions, forward_batch)
        if result is not None:
            return result
    return original(attn, positions, q, k, v, idx_q, idx_k, idx_v, forward_batch)


@cache
def _lightop_qk_rope():
    try:
        from lightop import minimax_qk_norm_rope, supports_minimax_qk_norm_rope
    except ImportError:
        return None
    return minimax_qk_norm_rope if supports_minimax_qk_norm_rope() else None


def _use_lightop_prefill(attn, mode):
    return (
        os.getenv("HCU_PREFILL_CP") == "1"
        and os.getenv("SGLANG_USE_LIGHTOP_MINIMAX_QK_ROPE", "0") == "1"
        and mode.is_extend_without_speculative()
        and attn._can_use_rocm_sparse_qk_index_norm_rope_static
        and (attn.num_heads, attn.num_kv_heads, attn.num_idx_heads, attn.head_dim) == _HEAD_COUNTS
        and _lightop_qk_rope() is not None
    )


class _Int8JointQKV(torch.nn.Module):
    def __init__(self, main, index):
        super().__init__()
        self.method = main.quant_method
        with torch.no_grad():
            weight = torch.cat((main.weight, index.weight), dim=0)
            scale = torch.cat((main.weight_scale, index.weight_scale), dim=0)
            main.weight.data = weight[:9216]
            index.weight.data = weight[9216:]
            main.weight_scale.data = scale[:9216]
            index.weight_scale.data = scale[9216:]
        self.register_buffer("weight", weight, persistent=False)
        self.register_buffer("weight_scale", scale, persistent=False)

    def forward(self, hidden_states):
        return self.method.apply(self, hidden_states)


def _build_joint_qkv(original, attn):
    original(attn)
    if (
        os.getenv("M31_ALIGN_JOINT_INT8_QKV") != "1"
        or not attn.is_sparse_attention_layer
        or not attn.disable_index_value
        or (attn.num_heads, attn.num_kv_heads, attn.num_idx_heads, attn.head_dim) != _HEAD_COUNTS
        or attn._fused_qkv_index is not None
        or hasattr(attn, "_m31_joint_int8_qkv")
    ):
        return
    from hcu_sglang.layers.quantization.slimquant_w4a8 import SlimQuantW4A8Int8LinearMethod

    main, index = attn.qkv_proj, attn.index_qkv_proj
    if not all(
        isinstance(module.quant_method, SlimQuantW4A8Int8LinearMethod)
        and module.quant_method.w8a8_strategy == 3
        and module.bias is None
        and module.weight.shape == (width, 6144)
        and module.weight.dtype == torch.int8
        and module.weight_scale.shape == (width, 1)
        and module.weight_scale.dtype == torch.float32
        for module, width in ((main, 9216), (index, 640))
    ):
        return
    attn._m31_joint_int8_qkv = _Int8JointQKV(main, index)


def _prepare_unpacked(original, attn, positions, hidden_states, forward_batch):
    mode = forward_batch.forward_mode
    joint = getattr(attn, "_m31_joint_int8_qkv", None)
    if (
        joint is not None
        and mode.is_target_verify()
        and hidden_states.shape == (128, 6144)
        and _eligible_attention(attn, mode)
        and _eligible_sparse_backend(attn, mode) is not None
    ):
        packed = joint(hidden_states)
        parts = packed.split((8192, 512, 512, 512, 128), dim=1)
        prepared = _prepare(attn, parts, positions, forward_batch, packed)
        if prepared is not None:
            q, k, index_q, index_k = prepared
            return None, forward_batch, (q, k, parts[2], index_q, index_k, None, forward_batch)
    if _use_lightop_prefill(attn, mode) and attn._use_fused_qknorm_rope:
        combined_was_enabled = attn._combined_qknorm_ok
        attn._use_fused_qknorm_rope = attn._combined_qknorm_ok = False
        try:
            return original(attn, positions, hidden_states, forward_batch)
        finally:
            attn._use_fused_qknorm_rope = True
            attn._combined_qknorm_ok = combined_was_enabled
    if (
        not attn._use_fused_qknorm_rope
        or attn._fused_qkv_index is not None
        or not _eligible_attention(attn, mode)
        or _eligible_sparse_backend(attn, mode) is None
    ):
        return original(attn, positions, hidden_states, forward_batch)

    attn._use_fused_qknorm_rope = False
    try:
        return original(attn, positions, hidden_states, forward_batch)
    finally:
        attn._use_fused_qknorm_rope = True


def _norm_rope_lightop(original, attn, positions, q, k, idx_q, idx_k):
    inputs = (q, k, idx_q, idx_k)
    weights = tuple(
        norm.weight.data
        for norm in (attn.q_norm, attn.k_norm, attn.index_q_norm, attn.index_k_norm)
    )
    rotation = attn.rotary_emb
    cache = rotation.cos_sin_cache
    if (
        not attn._can_use_rocm_sparse_qk_index_norm_rope(positions, *inputs)
        or attn.head_dim != 128
        or any(x.shape != (q.shape[0], width) for x, width in zip(inputs, (8192, 512, 512, 128)))
        or any(x.dtype != torch.bfloat16 or x.device != q.device for x in (*inputs, *weights))
        or any(not weight.is_contiguous() for weight in weights)
        or positions.dtype not in (torch.int32, torch.int64)
        or not positions.is_contiguous()
        or cache.dtype not in (torch.float32, torch.bfloat16)
        or not cache.is_contiguous()
        or not q.is_cuda
        or q.shape[0] == 0
    ):
        return original(attn, positions, *inputs)
    kernel = _lightop_qk_rope()
    if kernel is None:
        return original(attn, positions, *inputs)
    return kernel(
        *inputs, *weights, positions, cache, attn.q_norm.variance_epsilon,
        attn.head_dim, attn.rotary_dim, rotation.is_neox_style,
    )


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for name, hook in (
        ("maybe_build_fused_qkv_index", _build_joint_qkv),
        ("forward_prepare", _prepare_unpacked),
        ("_aiter_sparse_qknorm_cache", _prepare_packed),
        ("_sparse_qk_index_norm_rope_cache", _prepare_split),
    ):
        HookRegistry.register(
            "sglang.srt.models.minimax_m3.MiniMaxM3Attention." + name,
            hook,
            HookType.AROUND,
        )

    if (
        os.getenv("HCU_PREFILL_CP") == "1"
        and os.getenv("SGLANG_USE_LIGHTOP_MINIMAX_QK_ROPE", "0") == "1"
    ):
        HookRegistry.register(
            "sglang.srt.models.minimax_m3.MiniMaxM3Attention._sparse_qk_index_norm_rope",
            _norm_rope_lightop,
            HookType.AROUND,
        )
