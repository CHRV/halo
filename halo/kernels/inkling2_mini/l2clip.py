"""ScaledL2Clip / LogScaledL2Clip of Inkling-2-Mini (q, k, relative bias): one Triton kernel per direction behind an
autograd.Function (one launch, no Dynamo guards or AOTAutograd layer). A row is one head of one token. s = x *
scale; c = min(thr / (|s| + 1e-6), 1); y = bf16(s * c), then for the log variant y = bf16(y * tau), tau = 1 + alpha
* log(max((pos + 1) / n_floor, 1)). Backward: g = dy * tau; ds = c * g - [c < 1] * thr * (s.g) / ((|s| + 1e-6)^2
|s|) * s; dx = ds * scale. bf16 roundings as in Halo; scale is frozen."""

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot

ROWS_ELEMS = 4096  # elements per program: 32 heads of 128, 256 heads of 16
WARPS = 4


@triton.jit
def _tau(
    pos,
    rows,
    T,
    H: tl.constexpr,
    LOG: tl.constexpr,
    POS_BCAST: tl.constexpr,
    ALPHA: tl.constexpr,
    NFLOOR: tl.constexpr,
):
    if LOG:
        tok = rows // H
        if POS_BCAST:
            tok = tok % T
        p = tl.load(pos + tok).to(tl.float32)
        return 1.0 + ALPHA * tl.log(tl.maximum((p + 1.0) / NFLOOR, 1.0))
    else:
        return tl.full(rows.shape, 1.0, tl.float32)


@triton.jit
def _clip_fwd(
    x,
    scale,
    pos,
    y,
    n_rows,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BR: tl.constexpr,
    THR: tl.constexpr,
    LOG: tl.constexpr,
    POS_BCAST: tl.constexpr,
    ALPHA: tl.constexpr,
    NFLOOR: tl.constexpr,
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    d = tl.arange(0, D)
    rm = (rows < n_rows)[:, None]
    off = rows.to(tl.int64)[:, None] * D + d[None, :]
    sc = tl.load(scale + (rows % H)[:, None] * D + d[None, :], mask=rm, other=0.0).to(tl.float32)
    s = tl.load(x + off, mask=rm, other=0.0).to(tl.float32) * sc
    c = tl.minimum(THR / (tl.sqrt(tl.sum(s * s, axis=1)) + 1e-6), 1.0)
    out = (s * c[:, None]).to(tl.bfloat16)
    if LOG:
        out = (out.to(tl.float32) * _tau(pos, rows, T, H, LOG, POS_BCAST, ALPHA, NFLOOR)[:, None]).to(tl.bfloat16)
    tl.store(y + off, out, mask=rm)


@triton.jit
def _clip_bwd(
    x,
    scale,
    pos,
    dy,
    dx,
    n_rows,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BR: tl.constexpr,
    THR: tl.constexpr,
    LOG: tl.constexpr,
    POS_BCAST: tl.constexpr,
    ALPHA: tl.constexpr,
    NFLOOR: tl.constexpr,
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    d = tl.arange(0, D)
    rm = (rows < n_rows)[:, None]
    off = rows.to(tl.int64)[:, None] * D + d[None, :]
    sc = tl.load(scale + (rows % H)[:, None] * D + d[None, :], mask=rm, other=0.0).to(tl.float32)
    s = tl.load(x + off, mask=rm, other=0.0).to(tl.float32) * sc
    g = tl.load(dy + off, mask=rm, other=0.0).to(tl.float32)
    if LOG:
        g = (g * _tau(pos, rows, T, H, LOG, POS_BCAST, ALPHA, NFLOOR)[:, None]).to(tl.bfloat16).to(tl.float32)
    n = tl.sqrt(tl.sum(s * s, axis=1))
    ratio = THR / (n + 1e-6)
    clipped = ratio < 1.0
    c = tl.where(clipped, ratio, 1.0)
    k = tl.where(clipped & (n > 0), -THR / ((n + 1e-6) * (n + 1e-6) * n) * tl.sum(s * g, axis=1), 0.0)
    ds = c[:, None] * g + k[:, None] * s
    tl.store(dx + off, (ds * sc).to(tl.bfloat16), mask=rm)


def _const(heads, dim, thr, log, pos_bcast, cfg):
    return {
        "H": heads,
        "D": dim,
        "BR": ROWS_ELEMS // dim,
        "THR": float(thr),
        "LOG": bool(log),
        "POS_BCAST": bool(pos_bcast),
        "ALPHA": float(cfg.log_scaling_alpha),
        "NFLOOR": float(cfg.log_scaling_n_floor),
    }


def _kernels(heads, dim, thr, log, pos_bcast, cfg, arch=None):
    const = _const(heads, dim, thr, log, pos_bcast, cfg)
    cn = {k: "constexpr" for k in const}
    sig_f = {"x": "*bf16", "scale": "*fp32", "pos": "*i64", "y": "*bf16", "n_rows": "i32", "T": "i32", **cn}
    sig_b = {
        "x": "*bf16",
        "scale": "*fp32",
        "pos": "*i64",
        "dy": "*bf16",
        "dx": "*bf16",
        "n_rows": "i32",
        "T": "i32",
        **cn,
    }
    return (
        aot.compile_kernel(_clip_fwd, sig_f, const, arch=arch, num_warps=WARPS, divisible=("x", "scale", "y")),
        aot.compile_kernel(_clip_bwd, sig_b, const, arch=arch, num_warps=WARPS, divisible=("x", "scale", "dy", "dx")),
    )


def build(ref, ctx):
    module, cfg = ctx.case.module, ctx.config
    log = hasattr(module, "log_scale")
    thr = module.l2_clip.threshold if log else module.threshold
    has_scale = hasattr(module, "scale")  # L2Clip (k): no scale, equivalent to a scale of 1
    if has_scale and module.scale.requires_grad:
        raise ValueError("the kernel supports a frozen scale only")
    scales = {}
    kernels = {}

    def get_scale(heads, dim, device):
        if (heads, dim) not in scales:
            scales[(heads, dim)] = (
                aot.aligned(module.scale.detach().float())
                if has_scale
                else torch.ones(heads, dim, dtype=torch.float32, device=device)
            )
        return scales[(heads, dim)]

    def get(bcast, heads, dim):
        key = (bcast, heads, dim)
        if key not in kernels:
            kernels[key] = _kernels(heads, dim, thr, log, bcast, cfg)
        return kernels[key]

    class _Clip(torch.autograd.Function):
        @staticmethod
        def forward(c, x, pos):
            x = aot.aligned(x)
            heads, dim = x.shape[-2], x.shape[-1]
            scale = get_scale(heads, dim, x.device)
            rows, seq = x.numel() // dim, x.shape[1]
            bcast = pos is None or pos.shape[0] == 1
            fwd, _ = get(bcast, heads, dim)
            pos_t = pos.contiguous() if pos is not None else x  # not read without log scaling
            y = torch.empty_like(x)
            fwd[(triton.cdiv(rows, ROWS_ELEMS // dim), 1, 1)](x, scale, pos_t, y, rows, seq)
            c.save_for_backward(x, pos_t, scale)
            c.bcast = bcast
            return y

        @staticmethod
        def backward(c, dy):
            x, pos_t, scale = c.saved_tensors
            heads, dim = x.shape[-2], x.shape[-1]
            rows, seq = x.numel() // dim, x.shape[1]
            _, bwd = get(c.bcast, heads, dim)
            dx = torch.empty_like(x)
            bwd[(triton.cdiv(rows, ROWS_ELEMS // dim), 1, 1)](x, scale, pos_t, aot.aligned(dy), dx, rows, seq)
            return dx, None

    def fn(x, position_ids=None):
        return _Clip.apply(x, position_ids)

    return fn
