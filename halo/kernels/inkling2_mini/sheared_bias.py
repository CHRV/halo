"""Inkling's relative bias built directly in the sheared layout of the Triton attention, from relative_states r [B, T,
H, d_rel] and the bank proj P [d_rel, E]: S[b, h, i, c] = r[b, i, h] · P[:, d], d = E + (i mod 128) - c, zero
outside 0 <= d < E. Rows of the same rank rho = i mod 128 all see the same d = E + rho - c at column c, so G = r_grp
@ P_band ([RB, TW], band read in reverse) is stored in S with no shift. Backward: dr = Σ_c dS[i, c] P[:, d] over the
same band; P is frozen. Columns j < 0 are written, never read; their dS is discarded."""

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot

SHEAR = 128
RB, TW = 16, 128  # rows per program (same rank in their 128-block); columns per pass
WARPS = 4


@triton.jit
def _rows(T, BH, RB: tl.constexpr):
    """RB rows of the same rank rho in their 128-block: n = a * BH + bh (a: 128-block, bh: batch x head)."""
    rho = tl.program_id(1)
    n = tl.program_id(0) * RB + tl.arange(0, RB)
    nb = T // 128
    ok = n < nb * BH
    a = n // BH
    bh = n % BH
    return rho, a * 128 + rho, bh, ok


@triton.jit
def _shear_r_fwd(
    R,
    PX,
    S,
    T,
    BH,
    H: tl.constexpr,
    DR: tl.constexpr,
    E: tl.constexpr,
    WS: tl.constexpr,
    RB: tl.constexpr,
    TW: tl.constexpr,
):
    rho, i, bh, ok = _rows(T, BH, RB)
    b = bh // H
    h = bh % H
    kk = tl.arange(0, DR)
    tt = tl.arange(0, TW)
    r = tl.load(
        R + ((b.to(tl.int64) * T + i)[:, None] * H + h[:, None]) * DR + kk[None, :], mask=ok[:, None], other=0.0
    )  # [RB, DR]
    s_rows = S + (bh.to(tl.int64) * T + i)[:, None] * WS
    px = PX + rho * (DR * WS) + kk[:, None] * WS + tt[None, :]  # band of rank rho, already in place: aligned reads
    for c0 in range(0, WS, TW):
        g = tl.dot(r, tl.load(px + c0))  # [RB, TW]; same distance for every row: no shift
        tl.store(s_rows + c0 + tt[None, :], g.to(tl.bfloat16), mask=ok[:, None])


@triton.jit
def _shear_r_bwd(
    DS,
    PX,
    DR_OUT,
    T,
    BH,
    H: tl.constexpr,
    DR: tl.constexpr,
    E: tl.constexpr,
    WS: tl.constexpr,
    RB: tl.constexpr,
    TW: tl.constexpr,
):
    rho, i, bh, ok = _rows(T, BH, RB)
    b = bh // H
    h = bh % H
    kk = tl.arange(0, DR)
    tt = tl.arange(0, TW)
    ds_rows = DS + (bh.to(tl.int64) * T + i)[:, None] * WS
    acc = tl.zeros([RB, DR], tl.float32)
    px = PX + rho * (DR * WS) + kk[:, None] * WS + tt[None, :]
    for c0 in range(0, WS, TW):
        d = (E + rho - c0) - tt
        dvalid = (d >= 0) & (d < E)
        pb = tl.load(px + c0)  # [DR, TW]
        gd = tl.load(ds_rows + c0 + tt[None, :], mask=ok[:, None], other=0.0)  # dS outside the band is uninitialized
        gd = tl.where(dvalid[None, :] & (d[None, :] <= i[:, None]), gd, 0.0)
        acc = tl.dot(gd, tl.trans(pb), acc)
    tl.store(
        DR_OUT + ((b.to(tl.int64) * T + i)[:, None] * H + h[:, None]) * DR + kk[None, :],
        acc.to(tl.bfloat16),
        mask=ok[:, None],
    )


def build_kernels(heads, d_rel, extent, arch=None):
    const = {"H": heads, "DR": d_rel, "E": extent, "WS": extent + SHEAR, "RB": RB, "TW": TW}
    cn = {k: "constexpr" for k in const}
    f = aot.compile_kernel(
        _shear_r_fwd,
        {"R": "*bf16", "PX": "*bf16", "S": "*bf16", "T": "i32", "BH": "i32", **cn},
        const,
        arch=arch,
        num_warps=WARPS,
        divisible=("R", "PX", "S", "T"),
    )
    b = aot.compile_kernel(
        _shear_r_bwd,
        {"DS": "*bf16", "PX": "*bf16", "DR_OUT": "*bf16", "T": "i32", "BH": "i32", **cn},
        const,
        arch=arch,
        num_warps=WARPS,
        divisible=("DS", "PX", "DR_OUT", "T"),
    )
    return f, b


def supports(extent, d_rel):
    return extent % SHEAR == 0 and d_rel >= 16 and d_rel & (d_rel - 1) == 0


_expanded_cache = {}


def expanded(proj):
    """PX [128, d_rel, E + 128]: PX[rho, k, c] = proj[k, E + rho - c], zero outside 0 <= d < E. proj is frozen: PX is
    computed once per bank (key: address, version, shape; the entry holds proj, so an address freed and reused by
    another bank cannot serve a stale PX)."""
    key = (proj.data_ptr(), proj._version, tuple(proj.shape), proj.device)
    entry = _expanded_cache.get(key)
    px = entry[1] if entry is not None and entry[0] is proj else None
    if px is None:
        dr, extent = proj.shape
        rho = torch.arange(SHEAR, device=proj.device)[:, None]
        d = extent + rho - torch.arange(extent + SHEAR, device=proj.device)[None, :]  # [128, E + 128]
        valid = (d >= 0) & (d < extent)
        px = torch.where(valid[:, None, :], proj.detach()[:, d.clamp(0, extent - 1)].permute(1, 0, 2), 0.0)
        px = px.to(torch.bfloat16).contiguous()
        _expanded_cache[key] = (proj, px)
    return px


def shear_forward(kernels, r, proj):
    """S [B, H, T, E + 128] from relative_states r [B, T, H, d_rel], outside autograd; r must be aligned."""
    fwd, _ = kernels
    b, t, h, dr = r.shape
    extent = proj.shape[-1]
    if t % SHEAR or extent % SHEAR:
        raise ValueError(f"length {t} and extent {extent} must be multiples of {SHEAR}")
    s = torch.empty(b, h, t, extent + SHEAR, dtype=torch.bfloat16, device=r.device)
    fwd[(triton.cdiv(t // SHEAR * b * h, RB), SHEAR, 1)](r, expanded(proj), s, t, b * h)
    return s


def shear_backward(kernels, ds, proj, shape):
    """dr [B, T, H, d_rel] from dS, outside autograd."""
    _, bwd = kernels
    b, t, h, dr = shape
    dr_out = torch.empty(shape, dtype=torch.bfloat16, device=ds.device)
    bwd[(triton.cdiv(t // SHEAR * b * h, RB), SHEAR, 1)](aot.aligned(ds), expanded(proj), dr_out, t, b * h)
    return dr_out


class _Shear(torch.autograd.Function):
    @staticmethod
    def forward(c, r, proj, kernels):
        r = aot.aligned(r)
        c.proj, c.kernels, c.shape = proj, kernels, r.shape
        return shear_forward(kernels, r, proj)

    @staticmethod
    def backward(c, ds):
        return shear_backward(c.kernels, ds, c.proj, c.shape), None, None


def sheared_bias(kernels, relative_states, proj):
    """S [B, H, T, E + 128] bf16 from relative_states [B, T, H, d_rel] bf16 and a frozen bf16 proj [d_rel, E];
    differentiable in relative_states. T is a multiple of 128."""
    return _Shear.apply(relative_states, proj, kernels)
