"""ShortConvolution of Inkling-2-Mini (causal per-channel convolution of size K, plus residual, divided by sqrt(K +
1)): one Triton kernel per direction, tokens x channels grid. Channels last (contiguous); the K taps are K shifted
reads of the same tile (L1/L2). A batch row never reads the previous one (position in the sequence). Halo's
roundings: causal_conv1d_fn casts the input to the weight dtype (bf16) and returns bf16, then y = bf16((conv + x) /
sqrt(K + 1)). Backward: g = dy / sqrt(K + 1); dx = bf16(g + bf16(conv_transposed(bf16(g))))."""

import math

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot

BT, BC = 8, 128  # [tokens, channels] tile: 8 live fp32 elements per thread (4 warps)
WARPS = 4


@triton.jit
def _sc_fwd(
    x,
    w,
    y,
    n_rows,
    T,
    C: tl.constexpr,
    K: tl.constexpr,
    INV: tl.constexpr,
    ROUND: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    rm = rows < n_rows
    t = rows % T
    acc = tl.zeros([BT, BC], dtype=tl.float32)
    for lag in tl.static_range(K):
        ok = rm & (t >= lag)
        xl = tl.load(x + (rows - lag).to(tl.int64)[:, None] * C + c[None, :], mask=ok[:, None], other=0.0)
        wl = tl.load(w + c * K + (K - 1 - lag)).to(tl.float32)
        acc += xl.to(tl.float32) * wl[None, :]
    conv = acc.to(tl.bfloat16).to(tl.float32) if ROUND else acc
    x0 = tl.load(x + rows.to(tl.int64)[:, None] * C + c[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    tl.store(y + rows.to(tl.int64)[:, None] * C + c[None, :], ((conv + x0) * INV).to(tl.bfloat16), mask=rm[:, None])


@triton.jit
def _sc_bwd(
    dy,
    w,
    dx,
    n_rows,
    T,
    C: tl.constexpr,
    K: tl.constexpr,
    INV: tl.constexpr,
    ROUND: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    rm = rows < n_rows
    t = rows % T
    acc = tl.zeros([BT, BC], dtype=tl.float32)
    for lag in tl.static_range(K):
        ok = rm & (t + lag < T) & (rows + lag < n_rows)
        gl = tl.load(dy + (rows + lag).to(tl.int64)[:, None] * C + c[None, :], mask=ok[:, None], other=0.0)
        gl = gl.to(tl.float32) * INV
        if ROUND:
            gl = gl.to(tl.bfloat16).to(tl.float32)
        wl = tl.load(w + c * K + (K - 1 - lag)).to(tl.float32)
        acc += gl * wl[None, :]
    g0 = tl.load(dy + rows.to(tl.int64)[:, None] * C + c[None, :], mask=rm[:, None], other=0.0).to(tl.float32) * INV
    out = g0 + (acc.to(tl.bfloat16).to(tl.float32) if ROUND else acc)
    tl.store(dx + rows.to(tl.int64)[:, None] * C + c[None, :], out.to(tl.bfloat16), mask=rm[:, None])


def _kernels(channels, k, round_conv=True, arch=None):
    """round_conv: with bf16 weights causal_conv1d_fn computes and returns the convolution in bf16; with fp32 weights
    everything stays fp32."""
    const = {"C": channels, "K": k, "INV": 1.0 / math.sqrt(k + 1), "ROUND": bool(round_conv), "BT": BT, "BC": BC}
    cn = {n: "constexpr" for n in const}
    sig_f = {"x": "*bf16", "w": "*fp32", "y": "*bf16", "n_rows": "i32", "T": "i32", **cn}
    sig_b = {"dy": "*bf16", "w": "*fp32", "dx": "*bf16", "n_rows": "i32", "T": "i32", **cn}
    return (
        aot.compile_kernel(_sc_fwd, sig_f, const, arch=arch, num_warps=WARPS, divisible=("x", "w", "y")),
        aot.compile_kernel(_sc_bwd, sig_b, const, arch=arch, num_warps=WARPS, divisible=("dy", "w", "dx")),
    )


def build(ref, ctx):
    module = ctx.case.module
    weight = module.conv1d.weight
    if weight.requires_grad or weight.dtype not in (torch.bfloat16, torch.float32) or module.conv1d.bias is not None:
        raise ValueError("the kernel supports frozen weights (bf16 or fp32) without bias only")
    w = aot.aligned(weight.detach().squeeze(1).float())  # [C, K], exact from bf16
    channels, k = w.shape
    if channels % BC:
        raise ValueError(f"{channels} channels: not a multiple of BC={BC}")
    fwd, bwd = _kernels(channels, k, weight.dtype == torch.bfloat16)

    class _ShortConv(torch.autograd.Function):
        @staticmethod
        def forward(c, x):
            x = aot.aligned(x)
            rows, seq = x.numel() // channels, x.shape[1]
            y = torch.empty_like(x)
            fwd[(triton.cdiv(rows, BT), channels // BC, 1)](x, w, y, rows, seq)
            c.seq = seq
            return y

        @staticmethod
        def backward(c, dy):
            dy = aot.aligned(dy)
            rows = dy.numel() // channels
            dx = torch.empty_like(dy)
            bwd[(triton.cdiv(rows, BT), channels // BC, 1)](dy, w, dx, rows, c.seq)
            return dx

    def fn(x, dynamic_input=None):
        if x.dtype != torch.bfloat16:
            raise ValueError("the kernel supports bf16 states only")
        return _ShortConv.apply(x)

    return fn
