"""Fused MiniMax shared SwiGLU and dynamic INT8 quantization."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _shared_swiglu_int8(X, Q, S, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    gate = tl.load(X + row * 2 * WIDTH + cols, valid, 0).to(tl.float32)
    up = tl.load(X + row * 2 * WIDTH + WIDTH + cols, valid, 0).to(tl.float32)
    gate = tl.minimum(gate, 7.0, tl.PropagateNan.ALL)
    up = tl.minimum(tl.maximum(up, -7.0, tl.PropagateNan.ALL), 7.0, tl.PropagateNan.ALL)
    # Match the BF16 store in the existing compiled activation.
    act = (gate * tl.sigmoid(gate * 1.702) * (up + 1.0)).to(tl.bfloat16).to(tl.float32)
    act = tl.where(valid, act, 0.0)
    amax = tl.maximum(tl.max(tl.abs(act), 0), 1e-10)
    # Keep the reciprocal then multiply used by LightOp's Triton INT8 path.
    quantized = libdevice.nearbyint(act * (127 / amax)).to(tl.int8)
    tl.store(Q + row * WIDTH + cols, quantized, valid)
    tl.store(S + row, amax / 127)


def quantize(gate_up):
    assert gate_up.dtype == torch.bfloat16 and gate_up.is_contiguous()
    assert gate_up.ndim == 2 and gate_up.shape[1] == 6144
    rows, width = gate_up.shape[0], gate_up.shape[1] // 2
    q = torch.empty((rows, width), device=gate_up.device, dtype=torch.int8)
    scale = torch.empty((rows, 1), device=gate_up.device, dtype=torch.float32)
    if rows:
        _shared_swiglu_int8[(rows,)](gate_up, q, scale, width, triton.next_power_of_2(width),
                                   num_warps=8, num_stages=1)
    return q, scale
