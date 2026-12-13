"""Inkling's weighted RMSNorm (Inkling2LoopRMSNorm installed by Halo: native rms_norm, gemma mode) in Triton: y = (x *
rsqrt(mean(x²) + eps)) * w in fp32, returned in x's dtype or the one its caller casts it to; frozen weight (no dw). One
forward kernel and one backward kernel that recomputes rstd from x (the only tensor kept): dx = rstd (g - x̂ mean(g x̂)), g = dy w. One row
per program, any H (tile = power of 2 above H, masked); compiled with tt.divisibility (aligned pointers) for
vectorized loads."""

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot

WARPS = 8
_DT = {torch.float32: "*fp32", torch.bfloat16: "*bf16"}


@triton.jit
def _rms_fwd(x, w, y, H: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    cm = cols < H
    xr = tl.load(x + row * H + cols, mask=cm, other=0.0).to(tl.float32)
    wv = tl.load(w + cols, mask=cm, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(xr * xr, 0) / H + EPS)
    tl.store(y + row * H + cols, (xr * rstd * wv).to(y.dtype.element_ty), mask=cm)


@triton.jit
def _rms_bwd(x, w, dy, dx, H: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    cm = cols < H
    xr = tl.load(x + row * H + cols, mask=cm, other=0.0).to(tl.float32)
    g = tl.load(dy + row * H + cols, mask=cm, other=0.0).to(tl.float32) * tl.load(w + cols, mask=cm, other=0.0).to(
        tl.float32
    )
    rstd = tl.rsqrt(tl.sum(xr * xr, 0) / H + EPS)
    xh = xr * rstd
    c = tl.sum(g * xh, 0) / H
    tl.store(dx + row * H + cols, (rstd * (g - xh * c)).to(dx.dtype.element_ty), mask=cm)


def _kernels(hidden, eps, x_dt, w_dt, arch=None, y_dt=None):
    y_dt = y_dt or x_dt
    const = {"H": hidden, "EPS": float(eps), "BLOCK": triton.next_power_of_2(hidden)}
    cn = {k: "constexpr" for k in const}
    aligned = hidden % 8 == 0  # rows 16-byte aligned: vectorized loads; otherwise the same kernel, scalar
    f = aot.compile_kernel(
        _rms_fwd,
        {"x": x_dt, "w": w_dt, "y": y_dt, **cn},
        const,
        arch=arch,
        num_warps=WARPS,
        divisible=("x", "w", "y") if aligned else (),
    )
    b = aot.compile_kernel(
        _rms_bwd,
        {"x": x_dt, "w": w_dt, "dy": y_dt, "dx": x_dt, **cn},
        const,
        arch=arch,
        num_warps=WARPS,
        divisible=("x", "w", "dy", "dx") if aligned else (),
    )
    return f, b


def build(ref, ctx, out_dtype=None):
    """out_dtype: the dtype the caller casts the output to right away (written directly, the same rounding), else x's."""
    mod = ctx.case.module
    w = mod.weight
    if w.requires_grad:
        raise ValueError("the kernel supports a frozen weight only")
    hidden, eps = w.shape[0], float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
    kernels = {}

    def kern(x_dtype, y_dtype):
        if (x_dtype, y_dtype) not in kernels:
            kernels[x_dtype, y_dtype] = _kernels(hidden, eps, _DT[x_dtype], _DT[w.dtype], y_dt=_DT[y_dtype])
        return kernels[x_dtype, y_dtype]

    class _RMS(torch.autograd.Function):
        @staticmethod
        def forward(c, x):
            x = aot.aligned(x)
            y = torch.empty_like(x, dtype=out_dtype or x.dtype)
            fwd, _ = kern(x.dtype, y.dtype)
            fwd[(x.numel() // hidden, 1, 1)](x, aot.aligned(w), y)
            c.save_for_backward(x)
            c.y_dtype = y.dtype
            return y

        @staticmethod
        def backward(c, dy):
            (x,) = c.saved_tensors
            _, bwd = kern(x.dtype, c.y_dtype)
            dx = torch.empty_like(x)
            bwd[(x.numel() // hidden, 1, 1)](x, aot.aligned(w), aot.aligned(dy.to(c.y_dtype)), dx)
            return dx

    def fn(hidden_states):
        if hidden_states.dtype not in _DT or hidden_states.shape[-1] != hidden:
            return ref(hidden_states)
        return _RMS.apply(hidden_states)

    return fn


def build_unweighted(ref, ctx):
    """Inkling2LoopUnweightedRMSNorm: the same kernels with a weight of ones, so y = x * rsqrt(mean(x²) + eps) in
    fp32 (a product by 1.0 is exact), returned in x's dtype."""
    eps = float(ctx.case.module.eps)
    kernels, ones = {}, {}

    def operands(x):
        key = (x.shape[-1], x.dtype, x.device)
        if key not in kernels:
            kernels[key] = _kernels(x.shape[-1], eps, _DT[x.dtype], "*fp32")
            ones[key] = torch.ones(x.shape[-1], dtype=torch.float32, device=x.device)
        return kernels[key], ones[key]

    class _UnweightedRMS(torch.autograd.Function):
        @staticmethod
        def forward(c, x):
            x = aot.aligned(x)
            (fwd, _), w = operands(x)
            y = torch.empty_like(x)
            fwd[(x.numel() // x.shape[-1], 1, 1)](x, w, y)
            c.save_for_backward(x)
            return y

        @staticmethod
        def backward(c, dy):
            (x,) = c.saved_tensors
            (_, bwd), w = operands(x)
            dx = torch.empty_like(x)
            bwd[(x.numel() // x.shape[-1], 1, 1)](x, w, aot.aligned(dy), dx)
            return dx

    def fn(hidden_states):
        if hidden_states.dtype not in _DT or not hidden_states.is_cuda or hidden_states.numel() == 0:
            return ref(hidden_states)
        return _UnweightedRMS.apply(hidden_states)

    return fn
