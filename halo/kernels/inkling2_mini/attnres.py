"""AttnRes of Inkling (BlockAttentionResidual, Halo's patched forward) in two Triton kernels, one per direction, one
program per token. Pass 1 over H: sums of squares and dot products with each block's queries (the score is linear:
rstd * (x . q) / sqrt(H), no normalizing first), softmax over the n+1 blocks. Pass 2: weighted sum, or gradient. The
backward keeps no state and recomputes rstd, scores and weights. Blocks are read in place (no cat); queries are
frozen."""

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot

BH = 256  # columns per iteration; H = 2304 = 9 x 256
WARPS = 4


@triton.jit
def _load_rows(blk, part, t, h, NB: tl.constexpr, NBP: tl.constexpr, H: tl.constexpr):
    """[NBP, BH] fp32: the NB blocks of token t, then the partial block in row NB, zero beyond."""
    j = tl.arange(0, NBP)
    hm = h < H
    x = tl.load(blk + (t * NB + j[:, None]) * H + h[None, :], mask=(j < NB)[:, None] & hm[None, :], other=0.0)
    p = tl.load(part + t * H + h, mask=hm, other=0.0).to(tl.float32)
    return tl.where((j == NB)[:, None], p[None, :], x.to(tl.float32))


@triton.jit
def _weights(ss, xq, NB: tl.constexpr, NBP: tl.constexpr, H: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr):
    """rstd [NBP], scores [NBP, NQP] (0 outside the valid rows) and the softmax weights over the blocks [NBP, NQP]."""
    valid = (tl.arange(0, NBP) <= NB)[:, None]
    rstd = 1.0 / tl.sqrt(ss / H + EPS)
    s = SCALE * rstd[:, None] * xq
    m = tl.max(tl.where(valid, s, float("-inf")), axis=0)
    e = tl.where(valid, tl.exp(s - m[None, :]), 0.0)
    w = e / tl.sum(e, axis=0)[None, :]
    return rstd, tl.where(valid, s, 0.0), w


@triton.jit
def _attnres_fwd(
    blk,
    part,
    q,
    out,
    NB: tl.constexpr,
    NBP: tl.constexpr,
    NQ: tl.constexpr,
    NQP: tl.constexpr,
    H: tl.constexpr,
    BH: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, NQP)
    ss = tl.zeros([NBP], dtype=tl.float32)
    xq = tl.zeros([NBP, NQP], dtype=tl.float32)
    for h0 in tl.range(0, H, BH):
        h = h0 + tl.arange(0, BH)
        x = _load_rows(blk, part, t, h, NB, NBP, H)
        qm = tl.load(q + k[:, None] * H + h[None, :], mask=(k < NQ)[:, None] & (h < H)[None, :], other=0.0)
        ss += tl.sum(x * x, axis=1)
        xq += tl.sum(x[:, None, :] * qm[None, :, :], axis=2)
    rstd, s, w = _weights(ss, xq, NB, NBP, H, EPS, SCALE)
    coef = w * rstd[:, None]
    for h0 in tl.range(0, H, BH):
        h = h0 + tl.arange(0, BH)
        x = _load_rows(blk, part, t, h, NB, NBP, H)
        o = tl.sum(coef[:, :, None] * x[:, None, :], axis=0)
        tl.store(out + (t * NQ + k[:, None]) * H + h[None, :], o, mask=(k < NQ)[:, None] & (h < H)[None, :])


@triton.jit
def _attnres_bwd(
    blk,
    part,
    q,
    dout,
    dblk,
    dpart,
    NB: tl.constexpr,
    NBP: tl.constexpr,
    NQ: tl.constexpr,
    NQP: tl.constexpr,
    H: tl.constexpr,
    BH: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, NBP)
    k = tl.arange(0, NQP)
    ss = tl.zeros([NBP], dtype=tl.float32)
    xq = tl.zeros([NBP, NQP], dtype=tl.float32)
    xg = tl.zeros([NBP, NQP], dtype=tl.float32)
    for h0 in tl.range(0, H, BH):
        h = h0 + tl.arange(0, BH)
        qmask = (k < NQ)[:, None] & (h < H)[None, :]
        x = _load_rows(blk, part, t, h, NB, NBP, H)
        qm = tl.load(q + k[:, None] * H + h[None, :], mask=qmask, other=0.0)
        g = tl.load(dout + (t * NQ + k[:, None]) * H + h[None, :], mask=qmask, other=0.0)
        ss += tl.sum(x * x, axis=1)
        xq += tl.sum(x[:, None, :] * qm[None, :, :], axis=2)
        xg += tl.sum(x[:, None, :] * g[None, :, :], axis=2)
    rstd, s, w = _weights(ss, xq, NB, NBP, H, EPS, SCALE)
    gn = rstd[:, None] * xg  # dout_q . n_j
    ds = w * (gn - tl.sum(w * gn, axis=0)[None, :])
    c = tl.sum(w * gn + ds * s, axis=1)  # n_j . dn_j
    for h0 in tl.range(0, H, BH):
        h = h0 + tl.arange(0, BH)
        hm = h < H
        qmask = (k < NQ)[:, None] & hm[None, :]
        x = _load_rows(blk, part, t, h, NB, NBP, H)
        qm = tl.load(q + k[:, None] * H + h[None, :], mask=qmask, other=0.0)
        g = tl.load(dout + (t * NQ + k[:, None]) * H + h[None, :], mask=qmask, other=0.0)
        dn = tl.sum(w[:, :, None] * g[None, :, :] + (SCALE * ds)[:, :, None] * qm[None, :, :], axis=1)
        dx = rstd[:, None] * (dn - (rstd * c / H)[:, None] * x)
        tl.store(
            dblk + (t * NB + j[:, None]) * H + h[None, :],
            dx.to(dblk.dtype.element_ty),
            mask=(j < NB)[:, None] & hm[None, :],
        )
        dp = tl.sum(tl.where((j == NB)[:, None], dx, 0.0), axis=0)
        tl.store(dpart + t * H + h, dp.to(dpart.dtype.element_ty), mask=hm)


_DT = {torch.bfloat16: "*bf16", torch.float32: "*fp32"}


def _const(nb, nq, hidden, eps):
    return {
        "NB": nb,
        "NBP": triton.next_power_of_2(nb + 1),
        "NQ": nq,
        "NQP": triton.next_power_of_2(nq),
        "H": hidden,
        "BH": BH,
        "EPS": float(eps),
        "SCALE": hidden**-0.5,
    }


def _kernels(nb, nq, part_dt, hidden, eps, arch=None):
    const = _const(nb, nq, hidden, eps)
    cnames = {name: "constexpr" for name in const}
    sig_f = {"blk": "*bf16", "part": part_dt, "q": "*fp32", "out": "*fp32", **cnames}
    sig_b = {
        "blk": "*bf16",
        "part": part_dt,
        "q": "*fp32",
        "dout": "*fp32",
        "dblk": "*bf16",
        "dpart": part_dt,
        **cnames,
    }
    return (
        aot.compile_kernel(_attnres_fwd, sig_f, const, arch=arch, num_warps=WARPS),
        aot.compile_kernel(_attnres_bwd, sig_b, const, arch=arch, num_warps=WARPS),
    )


def build(ref, ctx):
    module = ctx.case.module
    if module.query.requires_grad:
        raise ValueError("trained queries: the kernel supports frozen queries only")
    hidden = ctx.config.hidden_size
    queries = module.query.detach().float().reshape(-1, hidden).contiguous()
    nq, eps = queries.shape[0], module.norm.eps
    cache = {}

    def kernels(nb, part_dtype):
        key = (nb, part_dtype)
        if key not in cache:
            cache[key] = _kernels(nb, nq, _DT[part_dtype], hidden, eps)
        return cache[key]

    class _AttnRes(torch.autograd.Function):
        @staticmethod
        def forward(c, blocks, partial):
            blocks, partial = blocks.contiguous(), partial.contiguous()
            fwd, _ = kernels(blocks.shape[-2], partial.dtype)
            tokens = partial.numel() // hidden
            out = torch.empty(*partial.shape[:-1], nq, hidden, dtype=torch.float32, device=partial.device)
            fwd[(tokens, 1, 1)](blocks, partial, queries, out)
            c.save_for_backward(blocks, partial)
            return out

        @staticmethod
        def backward(c, dout):
            blocks, partial = c.saved_tensors
            _, bwd = kernels(blocks.shape[-2], partial.dtype)
            dblocks, dpartial = torch.empty_like(blocks), torch.empty_like(partial)
            bwd[(partial.numel() // hidden, 1, 1)](blocks, partial, queries, dout.contiguous(), dblocks, dpartial)
            return dblocks, dpartial

    def fn(block_states, partial_block_states):
        out = _AttnRes.apply(block_states, partial_block_states)
        # One query: a view, whose backward is a view too (unbind's backward concatenates).
        return (out.squeeze(-2),) if nq == 1 else out.unbind(-2)

    return fn
