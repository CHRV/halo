"""Inkling's softcapped SwiGLU (EPMoELayer._glu_combine_packed) in Triton: one forward kernel and one backward kernel
that recomputes from gate_up (the only tensor kept, bf16). 2D grid (row blocks x column blocks): addresses are
contiguous per row, so loads vectorize, with no 64-bit division or modulo per element."""

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot

BLOCK_R, BLOCK_C = 8, 128  # [rows, columns] tile; I (1152) is a multiple of BLOCK_C
WARPS_FWD, WARPS_BWD = 4, 4


@triton.jit
def tanh(x):
    """fp32 tanh with a relative error of a few ulp everywhere (like torch.tanh): an odd series near 0, where 2 / (1 +
    exp(-2x)) - 1 cancels; the exponential formula on larger |x|, sign restored afterwards."""
    a = tl.abs(x)
    x2 = x * x
    small = x * (1.0 + x2 * (-1.0 / 3.0 + x2 * (2.0 / 15.0 + x2 * (-17.0 / 315.0))))
    e = tl.exp(-2.0 * a)
    big = (1.0 - e) / (1.0 + e)
    return tl.where(a < 0.125, small, tl.where(x < 0, -big, big))


@triton.jit
def _glu_fwd(gu, out, n_rows, I: tl.constexpr, CG: tl.constexpr, CU: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):  # noqa: E741
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = (rows < n_rows)[:, None]
    r = rows.to(tl.int64)[:, None]
    src = gu + r * (2 * I) + cols[None, :]
    g = tl.load(src, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(src + I, mask=mask, other=0.0).to(tl.float32)
    y = (CG * tanh(g / CG)) * tl.sigmoid(g) * (CU * tanh(u / CU))
    tl.store(out + r * I + cols[None, :], y.to(tl.bfloat16), mask=mask)


@triton.jit
def _glu_bwd(
    gu,
    dy,
    dgu,
    n_rows,
    I: tl.constexpr,  # noqa: E741
    CG: tl.constexpr,
    CU: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,  # noqa: E741
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = (rows < n_rows)[:, None]
    r = rows.to(tl.int64)[:, None]
    src = gu + r * (2 * I) + cols[None, :]
    g = tl.load(src, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(src + I, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(dy + r * I + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    tg, tu, s = tanh(g / CG), tanh(u / CU), tl.sigmoid(g)
    a, b = CG * tg, CU * tu
    dg = d * b * ((1.0 - tg * tg) * s + a * s * (1.0 - s))
    du = d * a * s * (1.0 - tu * tu)
    dst = dgu + r * (2 * I) + cols[None, :]
    tl.store(dst, dg.to(tl.bfloat16), mask=mask)
    tl.store(dst + I, du.to(tl.bfloat16), mask=mask)


def _kernels(ctx, arch=None):
    cfg = ctx.config
    const = {
        "I": cfg.moe_intermediate_size,
        "CG": float(cfg.mlp_gate_softcap),
        "CU": float(cfg.mlp_up_softcap),
        "BR": BLOCK_R,
        "BC": BLOCK_C,
    }
    sig_f = {
        "gu": "*bf16",
        "out": "*bf16",
        "n_rows": "i32",
        "I": "constexpr",
        "CG": "constexpr",
        "CU": "constexpr",
        "BR": "constexpr",
        "BC": "constexpr",
    }
    sig_b = {
        "gu": "*bf16",
        "dy": "*bf16",
        "dgu": "*bf16",
        "n_rows": "i32",
        "I": "constexpr",
        "CG": "constexpr",
        "CU": "constexpr",
        "BR": "constexpr",
        "BC": "constexpr",
    }
    return (
        aot.compile_kernel(_glu_fwd, sig_f, const, arch=arch, num_warps=WARPS_FWD, divisible=("gu", "out")),
        aot.compile_kernel(_glu_bwd, sig_b, const, arch=arch, num_warps=WARPS_BWD, divisible=("gu", "dy", "dgu")),
    )


def build(ref, ctx):
    fwd, bwd = _kernels(ctx)  # read from the Triton cache
    inter = ctx.config.moe_intermediate_size
    if inter % BLOCK_C:
        raise ValueError(f"moe_intermediate_size {inter} is not a multiple of BLOCK_C={BLOCK_C}")

    def grid(rows):
        return (triton.cdiv(rows, BLOCK_R), inter // BLOCK_C, 1)

    class _GLU(torch.autograd.Function):
        @staticmethod
        def forward(c, gate_up):
            gate_up = aot.aligned(gate_up)
            rows = gate_up.shape[0]
            out = torch.empty(rows, inter, dtype=torch.bfloat16, device=gate_up.device)
            fwd[grid(rows)](gate_up, out, rows)
            c.save_for_backward(gate_up)
            return out

        @staticmethod
        def backward(c, dy):
            (gate_up,) = c.saved_tensors
            rows = gate_up.shape[0]
            dgu = torch.empty_like(gate_up)
            bwd[grid(rows)](gate_up, aot.aligned(dy), dgu, rows)
            return dgu

    return _GLU.apply
