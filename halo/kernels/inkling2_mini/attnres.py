"""AttnRes of Inkling (BlockAttentionResidual, Halo's patched forward) in two Triton kernels, one per direction, one
program per token. The score is linear: rstd * (x . q) / sqrt(H), no normalizing first, softmax over the n+1 blocks.
At H = 2304 = 2048 + 256 the one-pass kernels hold each block row in registers and read it once; other shapes take
the two-pass kernels. Both save rstd, scores and weights in the forward for the backward. Blocks are read in place
(no cat); queries are frozen."""

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot

BH = 256  # columns per iteration of the two-pass kernels; H = 2304 = 9 x 256
WARPS_W1 = 1  # two-pass fallback: 32 threads x 8 columns, no bar.sync and no smem
# One-pass warps per (NB, NQ, direction), measured on H100 (SM90 SASS with triton 3.6.0): WARPS=4 where it holds
# REG <= 128 with STACK = 0, WARPS=8 only for the (1, 4) and (4, 1) backwards, where it fits and won; every other
# case measured faster on the two-pass WARPS=1 kernels, so it is absent here. Both one-pass and two-pass kernels
# take the same buffers, so a direction may fall back while the other stays one-pass.
_ONEPASS_WARPS = {
    (1, 1, "fwd"): 4,
    (1, 2, "fwd"): 4,
    (1, 3, "fwd"): 4,
    (1, 4, "fwd"): 4,
    (2, 1, "fwd"): 4,
    (2, 2, "fwd"): 4,
    (3, 1, "fwd"): 4,
    (4, 1, "fwd"): 4,
    (1, 1, "bwd"): 4,
    (1, 2, "bwd"): 4,
    (1, 3, "bwd"): 4,
    (2, 1, "bwd"): 4,
    (2, 2, "bwd"): 4,
    (3, 1, "bwd"): 4,
    (1, 4, "bwd"): 8,
    (4, 1, "bwd"): 8,
}


@triton.jit
def _cols(h0, BH: tl.constexpr):
    return tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BH), BH), BH)


@triton.jit
def _cols_const(start: tl.constexpr, width: tl.constexpr):
    """One-pass segment [start, start+width) indices: contiguity and 128-bit alignment hints."""
    return tl.max_contiguous(tl.multiple_of(start + tl.arange(0, width), width), width)


@triton.jit
def _load_row(blk, part, t, j: tl.constexpr, h, NB: tl.constexpr, H: tl.constexpr, H_DIV: tl.constexpr):
    """Two-pass row j of token t in fp32, width BH; masked to h < H only when H % BH != 0."""
    if j < NB:
        if H_DIV:
            return tl.load(blk + (t * NB + j) * H + h).to(tl.float32)
        return tl.load(blk + (t * NB + j) * H + h, mask=h < H, other=0.0).to(tl.float32)
    if H_DIV:
        return tl.load(part + t * H + h).to(tl.float32)
    return tl.load(part + t * H + h, mask=h < H, other=0.0).to(tl.float32)


@triton.jit
def _load_flat(mat, row, h, H: tl.constexpr, H_DIV: tl.constexpr):
    if H_DIV:
        return tl.load(mat + row * H + h)
    return tl.load(mat + row * H + h, mask=h < H, other=0.0)


@triton.jit
def _store_flat(mat, row, h, value, H: tl.constexpr, H_DIV: tl.constexpr):
    if H_DIV:
        tl.store(mat + row * H + h, value)
    else:
        tl.store(mat + row * H + h, value, mask=h < H)


@triton.jit
def _pick1(vec, idx, j: tl.constexpr):
    return tl.sum(tl.where(idx == j, vec, 0.0))


@triton.jit
def _pick2(mat, jidx, kidx, j: tl.constexpr, k: tl.constexpr):
    return tl.sum(tl.where((jidx == j)[:, None] & (kidx == k)[None, :], mat, 0.0))


@triton.jit
def _weights(
    ss,
    xq,
    NB: tl.constexpr,
    NQ: tl.constexpr,
    JP: tl.constexpr,
    KP: tl.constexpr,
    H: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
):
    """Small scalar vectors: rstd [JP], scores [JP, KP] (0 on invalid rows), softmax weights [JP, KP]."""
    valid = (tl.arange(0, JP) <= NB)[:, None] & (tl.arange(0, KP) < NQ)[None, :]
    rstd = 1.0 / tl.sqrt(ss / H + EPS)
    s = SCALE * rstd[:, None] * xq
    m = tl.max(tl.where(valid, s, float("-inf")), axis=0)
    e = tl.where(valid, tl.exp(s - m[None, :]), 0.0)
    w = e / tl.sum(e, axis=0)[None, :]
    return rstd, tl.where(valid, s, 0.0), w


@triton.jit
def _set_tup(tup, idx: tl.constexpr, val, MAXJ: tl.constexpr):
    """Tuple of vectors with entry idx (constexpr, unrolled loop) replaced by val; the rest unchanged."""
    new = ()
    for i in tl.static_range(MAXJ):
        if i == idx:
            new += (val,)
        else:
            new += (tup[i],)
    return new


@triton.jit
def _get_tup(tup, idx: tl.constexpr, MAXJ: tl.constexpr):
    out = tup[0]
    for i in tl.static_range(MAXJ):
        if i == idx:
            out = tup[i]
    return out


@triton.jit
def _tup_flat(mat, row0, h, NQ: tl.constexpr, H: tl.constexpr, H_DIV: tl.constexpr):
    """Tuple of the NQ rows row0..row0+NQ-1 of mat, each loaded once in fp32, width BH."""
    tup = ()
    for k in tl.static_range(NQ):
        tup += (_load_flat(mat, row0 + k, h, H, H_DIV).to(tl.float32),)
    return tup


# --- Two-pass WARPS=1 fallback: rows are re-read per pass, queries and dout held in tuples per column chunk ---


@triton.jit
def _attnres_fwd(
    blk,
    part,
    q,
    out,
    rstd_buf,
    s_buf,
    w_buf,
    NB: tl.constexpr,
    NQ: tl.constexpr,
    JP: tl.constexpr,
    KP: tl.constexpr,
    H: tl.constexpr,
    BH: tl.constexpr,
    H_DIV: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    jidx = tl.arange(0, JP)
    kidx = tl.arange(0, KP)
    ss = tl.zeros([JP], dtype=tl.float32)
    xq = tl.zeros([JP, KP], dtype=tl.float32)
    # Pass 1: q_k loaded once per column chunk; x_j read once for all k.
    for h0 in tl.range(0, H, BH):
        h = _cols(h0, BH)
        qt = _tup_flat(q, 0, h, NQ, H, H_DIV)
        for j in tl.static_range(NB + 1):
            x = _load_row(blk, part, t, j, h, NB, H, H_DIV)
            ss = tl.where(jidx == j, ss + tl.sum(x * x), ss)
            for k in tl.static_range(NQ):
                xq = tl.where(
                    (jidx == j)[:, None] & (kidx == k)[None, :],
                    xq + tl.sum(x * _get_tup(qt, k, NQ)),
                    xq,
                )
    rstd, s, w = _weights(ss, xq, NB, NQ, JP, KP, H, EPS, SCALE)
    valid_j = jidx <= NB
    valid = valid_j[:, None] & (kidx < NQ)[None, :]
    off2 = jidx[:, None] * NQ + kidx[None, :]
    tl.store(rstd_buf + t * (NB + 1) + jidx, rstd, mask=valid_j)
    tl.store(s_buf + t * (NB + 1) * NQ + off2, s, mask=valid)
    tl.store(w_buf + t * (NB + 1) * NQ + off2, w, mask=valid)
    coef = w * rstd[:, None]
    # Pass 2: column chunk outermost, x_j read once per chunk, NQ accumulators o_k in a tuple.
    for h0 in tl.range(0, H, BH):
        h = _cols(h0, BH)
        ot = ()
        for _i in tl.static_range(NQ):
            ot += (tl.zeros([BH], dtype=tl.float32),)
        for j in tl.static_range(NB + 1):
            x = _load_row(blk, part, t, j, h, NB, H, H_DIV)
            for k in tl.static_range(NQ):
                ot = _set_tup(ot, k, _get_tup(ot, k, NQ) + _pick2(coef, jidx, kidx, j, k) * x, NQ)
        for k in tl.static_range(NQ):
            _store_flat(out, t * NQ + k, h, _get_tup(ot, k, NQ), H, H_DIV)


@triton.jit
def _attnres_bwd(
    blk,
    part,
    q,
    dout,
    dblk,
    dpart,
    rstd_buf,
    s_buf,
    w_buf,
    NB: tl.constexpr,
    NQ: tl.constexpr,
    JP: tl.constexpr,
    KP: tl.constexpr,
    H: tl.constexpr,
    BH: tl.constexpr,
    H_DIV: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    Q_TUP: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    jidx = tl.arange(0, JP)
    kidx = tl.arange(0, KP)
    valid_j = jidx <= NB
    valid = valid_j[:, None] & (kidx < NQ)[None, :]
    off2 = t * (NB + 1) * NQ + jidx[:, None] * NQ + kidx[None, :]
    # Pass 1: g_k loaded once per column chunk, x_j read once for all k (rstd/s/w saved by the forward).
    xg = tl.zeros([JP, KP], dtype=tl.float32)
    for h0 in tl.range(0, H, BH):
        h = _cols(h0, BH)
        gt = _tup_flat(dout, t * NQ, h, NQ, H, H_DIV)
        for j in tl.static_range(NB + 1):
            x = _load_row(blk, part, t, j, h, NB, H, H_DIV)
            for k in tl.static_range(NQ):
                xg = tl.where(
                    (jidx == j)[:, None] & (kidx == k)[None, :],
                    xg + tl.sum(x * _get_tup(gt, k, NQ)),
                    xg,
                )
    rstd = tl.load(rstd_buf + t * (NB + 1) + jidx, mask=valid_j, other=0.0)
    s = tl.load(s_buf + off2, mask=valid, other=0.0)
    w = tl.load(w_buf + off2, mask=valid, other=0.0)
    gn = rstd[:, None] * xg  # dout_q . n_j
    ds = w * (gn - tl.sum(w * gn, axis=0)[None, :])
    c = tl.sum(w * gn + ds * s, axis=1)  # n_j . dn_j
    # Pass 2: column chunk outermost; g_k (and q_k when Q_TUP) loaded once per chunk, x_j once per block.
    # Q_TUP false (NB >= 3 and NQ == 4, see _twopass_bwd): q_k is re-read per block from cache.
    for h0 in tl.range(0, H, BH):
        h = _cols(h0, BH)
        gt = _tup_flat(dout, t * NQ, h, NQ, H, H_DIV)
        if Q_TUP:
            qt = _tup_flat(q, 0, h, NQ, H, H_DIV)
        for j in tl.static_range(NB + 1):
            x = _load_row(blk, part, t, j, h, NB, H, H_DIV)
            rstd_j = _pick1(rstd, jidx, j)
            cj = _pick1(c, jidx, j)
            dn = tl.zeros([BH], dtype=tl.float32)
            for k in tl.static_range(NQ):
                if Q_TUP:
                    dn += _pick2(w, jidx, kidx, j, k) * _get_tup(gt, k, NQ) + (
                        SCALE * _pick2(ds, jidx, kidx, j, k)
                    ) * _get_tup(qt, k, NQ)
                else:
                    dn += _pick2(w, jidx, kidx, j, k) * _get_tup(gt, k, NQ) + (
                        SCALE * _pick2(ds, jidx, kidx, j, k)
                    ) * _load_flat(q, k, h, H, H_DIV).to(tl.float32)
            dx = rstd_j * (dn - (rstd_j * cj / H) * x)
            if j < NB:
                _store_flat(dblk, t * NB + j, h, dx.to(dblk.dtype.element_ty), H, H_DIV)
            else:
                _store_flat(dpart, t, h, dx.to(dpart.dtype.element_ty), H, H_DIV)


# --- One-pass: block rows (forward) and block rows + dout rows (backward) held in registers, H_LO + H_HI unmasked ---


@triton.jit
def _attnres1_fwd(
    blk,
    part,
    q,
    out,
    rstd_buf,
    s_buf,
    w_buf,
    NB: tl.constexpr,
    NQ: tl.constexpr,
    JP: tl.constexpr,
    KP: tl.constexpr,
    H: tl.constexpr,
    H_LO: tl.constexpr,
    H_HI: tl.constexpr,
    MAXJ: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    jidx = tl.arange(0, JP)
    kidx = tl.arange(0, KP)
    h_lo = _cols_const(0, H_LO)
    h_hi = _cols_const(H_LO, H_HI)
    xlo = ()
    xhi = ()
    for _i in tl.static_range(MAXJ):
        xlo += (tl.zeros([H_LO], dtype=tl.float32),)
        xhi += (tl.zeros([H_HI], dtype=tl.float32),)
    ss = tl.zeros([JP], dtype=tl.float32)
    xq = tl.zeros([JP, KP], dtype=tl.float32)
    for j in tl.static_range(NB + 1):
        if j < NB:
            x_lo = tl.load(blk + (t * NB + j) * H + h_lo)
            x_hi = tl.load(blk + (t * NB + j) * H + h_hi)
        else:
            x_lo = tl.load(part + t * H + h_lo)
            x_hi = tl.load(part + t * H + h_hi)
        xlo = _set_tup(xlo, j, x_lo, MAXJ)
        xhi = _set_tup(xhi, j, x_hi, MAXJ)
        xf_lo = x_lo.to(tl.float32)
        xf_hi = x_hi.to(tl.float32)
        ss = tl.where(jidx == j, ss + tl.sum(xf_lo * xf_lo) + tl.sum(xf_hi * xf_hi), ss)
        for k in tl.static_range(NQ):
            q_lo = tl.load(q + k * H + h_lo)
            q_hi = tl.load(q + k * H + h_hi)
            xq = tl.where(
                (jidx == j)[:, None] & (kidx == k)[None, :],
                xq + tl.sum(xf_lo * q_lo) + tl.sum(xf_hi * q_hi),
                xq,
            )
    rstd, s, w = _weights(ss, xq, NB, NQ, JP, KP, H, EPS, SCALE)
    valid_j = jidx <= NB
    valid = valid_j[:, None] & (kidx < NQ)[None, :]
    off2 = jidx[:, None] * NQ + kidx[None, :]
    tl.store(rstd_buf + t * (NB + 1) + jidx, rstd, mask=valid_j)
    tl.store(s_buf + t * (NB + 1) * NQ + off2, s, mask=valid)
    tl.store(w_buf + t * (NB + 1) * NQ + off2, w, mask=valid)
    coef = w * rstd[:, None]
    for k in tl.static_range(NQ):
        o_lo = tl.zeros([H_LO], dtype=tl.float32)
        o_hi = tl.zeros([H_HI], dtype=tl.float32)
        for j in tl.static_range(NB + 1):
            cj = _pick2(coef, jidx, kidx, j, k)
            o_lo += cj * _get_tup(xlo, j, MAXJ).to(tl.float32)
            o_hi += cj * _get_tup(xhi, j, MAXJ).to(tl.float32)
        tl.store(out + (t * NQ + k) * H + h_lo, o_lo)
        tl.store(out + (t * NQ + k) * H + h_hi, o_hi)


@triton.jit
def _attnres1_bwd(
    blk,
    part,
    q,
    dout,
    dblk,
    dpart,
    rstd_buf,
    s_buf,
    w_buf,
    NB: tl.constexpr,
    NQ: tl.constexpr,
    JP: tl.constexpr,
    KP: tl.constexpr,
    H: tl.constexpr,
    H_LO: tl.constexpr,
    H_HI: tl.constexpr,
    MAXJ: tl.constexpr,
    MAXK: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    jidx = tl.arange(0, JP)
    kidx = tl.arange(0, KP)
    h_lo = _cols_const(0, H_LO)
    h_hi = _cols_const(H_LO, H_HI)
    xlo = ()
    xhi = ()
    glo = ()
    ghi = ()
    for _i in tl.static_range(MAXJ):
        xlo += (tl.zeros([H_LO], dtype=tl.float32),)
        xhi += (tl.zeros([H_HI], dtype=tl.float32),)
    for _i in tl.static_range(MAXK):
        glo += (tl.zeros([H_LO], dtype=tl.float32),)
        ghi += (tl.zeros([H_HI], dtype=tl.float32),)
    for k in tl.static_range(NQ):
        glo = _set_tup(glo, k, tl.load(dout + (t * NQ + k) * H + h_lo), MAXK)
        ghi = _set_tup(ghi, k, tl.load(dout + (t * NQ + k) * H + h_hi), MAXK)
    xg = tl.zeros([JP, KP], dtype=tl.float32)
    for j in tl.static_range(NB + 1):
        if j < NB:
            x_lo = tl.load(blk + (t * NB + j) * H + h_lo)
            x_hi = tl.load(blk + (t * NB + j) * H + h_hi)
        else:
            x_lo = tl.load(part + t * H + h_lo)
            x_hi = tl.load(part + t * H + h_hi)
        xlo = _set_tup(xlo, j, x_lo, MAXJ)
        xhi = _set_tup(xhi, j, x_hi, MAXJ)
        xf_lo = x_lo.to(tl.float32)
        xf_hi = x_hi.to(tl.float32)
        for k in tl.static_range(NQ):
            xg = tl.where(
                (jidx == j)[:, None] & (kidx == k)[None, :],
                xg + tl.sum(xf_lo * _get_tup(glo, k, MAXK)) + tl.sum(xf_hi * _get_tup(ghi, k, MAXK)),
                xg,
            )
    valid_j = jidx <= NB
    valid = valid_j[:, None] & (kidx < NQ)[None, :]
    off2 = t * (NB + 1) * NQ + jidx[:, None] * NQ + kidx[None, :]
    rstd = tl.load(rstd_buf + t * (NB + 1) + jidx, mask=valid_j, other=0.0)
    s = tl.load(s_buf + off2, mask=valid, other=0.0)
    w = tl.load(w_buf + off2, mask=valid, other=0.0)
    gn = rstd[:, None] * xg  # dout_q . n_j
    ds = w * (gn - tl.sum(w * gn, axis=0)[None, :])
    c = tl.sum(w * gn + ds * s, axis=1)  # n_j . dn_j
    for j in tl.static_range(NB + 1):
        xf_lo = _get_tup(xlo, j, MAXJ).to(tl.float32)
        xf_hi = _get_tup(xhi, j, MAXJ).to(tl.float32)
        rstd_j = _pick1(rstd, jidx, j)
        cj = _pick1(c, jidx, j)
        dn_lo = tl.zeros([H_LO], dtype=tl.float32)
        dn_hi = tl.zeros([H_HI], dtype=tl.float32)
        for k in tl.static_range(NQ):
            dn_lo += _pick2(w, jidx, kidx, j, k) * _get_tup(glo, k, MAXK) + (
                SCALE * _pick2(ds, jidx, kidx, j, k)
            ) * tl.load(q + k * H + h_lo)
            dn_hi += _pick2(w, jidx, kidx, j, k) * _get_tup(ghi, k, MAXK) + (
                SCALE * _pick2(ds, jidx, kidx, j, k)
            ) * tl.load(q + k * H + h_hi)
        dx_lo = rstd_j * (dn_lo - (rstd_j * cj / H) * xf_lo)
        dx_hi = rstd_j * (dn_hi - (rstd_j * cj / H) * xf_hi)
        if j < NB:
            tl.store(dblk + (t * NB + j) * H + h_lo, dx_lo.to(dblk.dtype.element_ty))
            tl.store(dblk + (t * NB + j) * H + h_hi, dx_hi.to(dblk.dtype.element_ty))
        else:
            tl.store(dpart + t * H + h_lo, dx_lo.to(dpart.dtype.element_ty))
            tl.store(dpart + t * H + h_hi, dx_hi.to(dpart.dtype.element_ty))


_DT = {torch.bfloat16: "*bf16", torch.float32: "*fp32"}
# Every pointer of both kernels is passed divisible by 16 (see build: aot.aligned inputs, fresh buffers).
_DIV_FWD = ("blk", "part", "q", "out", "rstd_buf", "s_buf", "w_buf")
_DIV_BWD = ("blk", "part", "q", "dout", "dblk", "dpart", "rstd_buf", "s_buf", "w_buf")


def _const2(nb, nq, hidden, eps):
    return {
        "NB": nb,
        "NQ": nq,
        "JP": triton.next_power_of_2(nb + 1),
        "KP": triton.next_power_of_2(nq),
        "H": hidden,
        "BH": BH,
        "H_DIV": hidden % BH == 0,
        "EPS": float(eps),
        "SCALE": hidden**-0.5,
    }


def _const1_fwd(nb, nq, hidden, eps, lo, hi):
    return {
        "NB": nb,
        "NQ": nq,
        "JP": triton.next_power_of_2(nb + 1),
        "KP": triton.next_power_of_2(nq),
        "H": hidden,
        "H_LO": lo,
        "H_HI": hi,
        "MAXJ": nb + 1,
        "EPS": float(eps),
        "SCALE": hidden**-0.5,
    }


def _const1_bwd(nb, nq, hidden, eps, lo, hi):
    return {**_const1_fwd(nb, nq, hidden, eps, lo, hi), "MAXK": nq}


def _split(hidden):
    """(H_LO, H_HI) powers of two summing to hidden (largest block, then the rest), or None if the rest is not one."""
    lo = 1 << (hidden.bit_length() - 1)
    hi = hidden - lo
    if hi == 0 or hi & (hi - 1):
        return None
    return lo, hi


def _twopass_fwd(nb, nq, part_dt, hidden, eps, arch=None):
    const = _const2(nb, nq, hidden, eps)
    sig = {
        "blk": "*bf16",
        "part": part_dt,
        "q": "*fp32",
        "out": "*fp32",
        "rstd_buf": "*fp32",
        "s_buf": "*fp32",
        "w_buf": "*fp32",
        **dict.fromkeys(const, "constexpr"),
    }
    return aot.compile_kernel(_attnres_fwd, sig, const, arch=arch, num_warps=WARPS_W1, divisible=_DIV_FWD)


def _twopass_bwd(nb, nq, part_dt, hidden, eps, arch=None):
    const = _const2(nb, nq, hidden, eps)
    # Holding q_k in a tuple through pass 2 as well takes (NB >= 3, NQ == 4) past 128 registers in SASS;
    # re-reading q_k there (small, shared, cached) keeps REG <= 128 and STACK = 0, g_k staying in a tuple.
    const_b = {**const, "Q_TUP": not (nb >= 3 and nq == 4)}
    sig = {
        "blk": "*bf16",
        "part": part_dt,
        "q": "*fp32",
        "dout": "*fp32",
        "dblk": "*bf16",
        "dpart": part_dt,
        "rstd_buf": "*fp32",
        "s_buf": "*fp32",
        "w_buf": "*fp32",
        **dict.fromkeys(const_b, "constexpr"),
    }
    return aot.compile_kernel(_attnres_bwd, sig, const_b, arch=arch, num_warps=WARPS_W1, divisible=_DIV_BWD)


def _kernels_twopass(nb, nq, part_dt, hidden, eps, arch=None):
    return (
        _twopass_fwd(nb, nq, part_dt, hidden, eps, arch=arch),
        _twopass_bwd(nb, nq, part_dt, hidden, eps, arch=arch),
    )


def _onepass_fwd(nb, nq, part_dt, hidden, eps, arch=None, warps=4):
    lo, hi = _split(hidden)
    const = _const1_fwd(nb, nq, hidden, eps, lo, hi)
    sig = {
        "blk": "*bf16",
        "part": part_dt,
        "q": "*fp32",
        "out": "*fp32",
        "rstd_buf": "*fp32",
        "s_buf": "*fp32",
        "w_buf": "*fp32",
        **dict.fromkeys(const, "constexpr"),
    }
    return aot.compile_kernel(_attnres1_fwd, sig, const, arch=arch, num_warps=warps, divisible=_DIV_FWD)


def _onepass_bwd(nb, nq, part_dt, hidden, eps, arch=None, warps=4):
    lo, hi = _split(hidden)
    const = _const1_bwd(nb, nq, hidden, eps, lo, hi)
    sig = {
        "blk": "*bf16",
        "part": part_dt,
        "q": "*fp32",
        "dout": "*fp32",
        "dblk": "*bf16",
        "dpart": part_dt,
        "rstd_buf": "*fp32",
        "s_buf": "*fp32",
        "w_buf": "*fp32",
        **dict.fromkeys(const, "constexpr"),
    }
    return aot.compile_kernel(_attnres1_bwd, sig, const, arch=arch, num_warps=warps, divisible=_DIV_BWD)


def _kernels_onepass(nb, nq, part_dt, hidden, eps, arch=None, warps=4):
    return (
        _onepass_fwd(nb, nq, part_dt, hidden, eps, arch=arch, warps=warps),
        _onepass_bwd(nb, nq, part_dt, hidden, eps, arch=arch, warps=warps),
    )


def _onepass_warps(nb, nq, direction, hidden):
    """One-pass warps for (nb, nq, direction), or None for the two-pass WARPS=1 fallback."""
    if _split(hidden) != (2048, 256):
        return None
    return _ONEPASS_WARPS.get((nb, nq, direction))


def _kernels(nb, nq, part_dt, hidden, eps, arch=None):
    """One-pass at the measured warps per direction, else the two-pass WARPS=1 kernels."""
    wf = _onepass_warps(nb, nq, "fwd", hidden)
    wb = _onepass_warps(nb, nq, "bwd", hidden)
    fwd = (
        _onepass_fwd(nb, nq, part_dt, hidden, eps, arch=arch, warps=wf)
        if wf is not None
        else _twopass_fwd(nb, nq, part_dt, hidden, eps, arch=arch)
    )
    bwd = (
        _onepass_bwd(nb, nq, part_dt, hidden, eps, arch=arch, warps=wb)
        if wb is not None
        else _twopass_bwd(nb, nq, part_dt, hidden, eps, arch=arch)
    )
    return fwd, bwd


def build(ref, ctx):
    module = ctx.case.module
    if module.query.requires_grad:
        raise ValueError("trained queries: the kernel supports frozen queries only")
    hidden = ctx.config.hidden_size
    queries = aot.aligned(module.query.detach().float().reshape(-1, hidden))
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
            # The kernels are compiled with divisible pointers: align every input, and rebind the buffers
            # to the tensors actually passed (aot.aligned copies an unaligned one) before saving them.
            blocks, partial = aot.aligned(blocks), aot.aligned(partial)
            tokens, nb = partial.numel() // hidden, blocks.shape[-2]
            out = torch.empty(*partial.shape[:-1], nq, hidden, dtype=torch.float32, device=partial.device)
            rstd = aot.aligned(torch.empty(tokens, nb + 1, dtype=torch.float32, device=partial.device))
            s = aot.aligned(torch.empty(tokens, nb + 1, nq, dtype=torch.float32, device=partial.device))
            w = aot.aligned(torch.empty(tokens, nb + 1, nq, dtype=torch.float32, device=partial.device))
            c.save_for_backward(blocks, partial, rstd, s, w)
            if tokens == 0:
                return out
            fwd, _ = kernels(nb, partial.dtype)
            fwd[(tokens, 1, 1)](blocks, partial, queries, out, rstd, s, w)
            return out

        @staticmethod
        def backward(c, dout):
            blocks, partial, rstd, s, w = c.saved_tensors
            dblocks, dpartial = torch.empty_like(blocks), torch.empty_like(partial)
            tokens = partial.numel() // hidden
            if tokens == 0:
                return dblocks, dpartial
            _, bwd = kernels(blocks.shape[-2], partial.dtype)
            bwd[(tokens, 1, 1)](blocks, partial, queries, aot.aligned(dout), dblocks, dpartial, rstd, s, w)
            return dblocks, dpartial

    def fn(block_states, partial_block_states):
        out = _AttnRes.apply(block_states, partial_block_states)
        # One query: a view, whose backward is a view too (unbind's backward concatenates).
        return (out.squeeze(-2),) if nq == 1 else out.unbind(-2)

    return fn
