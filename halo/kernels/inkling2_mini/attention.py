"""Inkling attention (inkling2_relative_flex_attention) in Triton, forward and backward, without FlexAttention. Causal,
window WIN (0: full), zero bias for d >= E, GQA; q/k/v/output read and written by stride, tiles through TMA with no
warp specialization (Triton 3.6's is wrong on Hopper). The sheared bias S [B, H, T, E + 128] arrives prebuilt (row i
of query block M -> column c = j - M + E) and dS returns in it. The forward also writes o in fp32 (O32), read only
by the backward prep: Delta enters dS = P (dP - Delta), where a bf16 o would be amplified."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot, sheared_bias

SHEAR = 128  # query block of the shear; a multiple of BM
LOG2E = tl.constexpr(1.4426950408889634)
FWD = {"BM": 128, "BN": 64, "warps": 8, "stages": 3}
DKDV = {"BM": 64, "BN": 64, "warps": 4, "stages": 2}
DQ = {
    "BM": 128,
    "BN": 64,
    "warps": 8,
    "stages": 3,
}  # no warp specialization (the dbias write inside the loop refuses it)
COPY = {"BM": 16, "BN": 128, "warps": 4, "stages": 1}


@triton.jit
def _fwd(
    Q,
    K,
    V,
    PB,
    O,  # noqa: E741
    LSE,
    SINK,
    O32,
    GATE,
    T,
    SQB,
    SQH,
    SQT,
    SKB,
    SKH,
    SKT,
    sm_scale,
    H: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    WIN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    WS: tl.constexpr,
):
    if WIN > 0:  # noqa: SIM108
        pid_m = tl.program_id(0)
    else:  # full attention: heaviest blocks (end of sequence) first
        pid_m = tl.cdiv(T, BM) - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    kvh = h // (H // KVH)
    m0 = pid_m * BM
    blk = (m0 // 128) * 128
    row = bh.to(tl.int64) * T
    q_off = b.to(tl.int64) * SQB + h.to(tl.int64) * SQH
    kv_off = b.to(tl.int64) * SKB + kvh.to(tl.int64) * SKH
    q_desc = tl.make_tensor_descriptor(Q + q_off, shape=[T, D], strides=[SQT, 1], block_shape=[BM, D])
    k_desc = tl.make_tensor_descriptor(K + kv_off, shape=[T, D], strides=[SKT, 1], block_shape=[BN, D])
    v_desc = tl.make_tensor_descriptor(V + kv_off, shape=[T, D], strides=[SKT, 1], block_shape=[BN, D])
    s_desc = tl.make_tensor_descriptor(PB + row * WS, shape=[T, WS], strides=[WS, 1], block_shape=[BM, BN])
    o_desc = tl.make_tensor_descriptor(O + q_off, shape=[T, D], strides=[SQT, 1], block_shape=[BM, D])
    q = q_desc.load([m0, 0])
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    offs_m = m0 + tl.arange(0, BM)
    if WIN > 0:  # noqa: SIM108
        lo = tl.maximum(m0 - WIN, 0)
    else:
        lo = 0
    for n0 in tl.range(lo, m0 + BM, BN):
        k = k_desc.load([n0, 0])
        s = tl.dot(q, k.T) * qk_scale
        if WIN > 0:
            s += s_desc.load([m0, n0 - blk + E]).to(tl.float32) * 1.4426950408889634
        else:
            # TMA column clamped to 0 and the tile zeroed by 0/1 before the band (d >= E):
            # a negative TMA coordinate crashes the hardware
            on = (n0 >= blk - E).to(tl.float32)
            s += s_desc.load([m0, tl.maximum(n0 - blk + E, 0)]).to(tl.float32) * (1.4426950408889634 * on)
        edge = n0 + BN > m0
        if WIN > 0:
            edge = edge | (n0 < m0 + BM - WIN)
        if edge:
            dist = offs_m[:, None] - (n0 + tl.arange(0, BN))[None, :]
            valid = dist >= 0
            if WIN > 0:
                valid = valid & (dist < WIN)
            s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.math.exp2(s - m_safe[:, None])
        alpha = tl.math.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = v_desc.load([n0, 0])
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
        m_i = m_new
    lse = (m_i + tl.math.log2(l_i)) * 0.6931471805599453
    share = tl.sigmoid(lse - tl.load(SINK + row + offs_m).to(tl.float32))
    g_desc = tl.make_tensor_descriptor(GATE + q_off, shape=[T, D], strides=[SQT, 1], block_shape=[BM, D])
    o = acc * (share / l_i)[:, None] * tl.sigmoid(g_desc.load([m0, 0]).to(tl.float32))
    o_desc.store([m0, 0], o.to(tl.bfloat16))
    o32_desc = tl.make_tensor_descriptor(O32 + row * D, shape=[T, D], strides=[D, 1], block_shape=[BM, D])
    o32_desc.store([m0, 0], o)
    tl.store(LSE + row + offs_m, lse)


# Backward without atomics: dK, dV per key block, summed over the group's heads; dQ and dbias per query block.
@triton.jit
def _bwd_dkdv(
    Q,
    K,
    V,
    PB,
    DO,
    LSE,
    DELTA,
    DK,
    DV,
    T,
    SQB,
    SQH,
    SQT,
    SKB,
    SKH,
    SKT,
    sm_scale,
    H: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    WIN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    WS: tl.constexpr,
):
    """dK/dV per key block, summed over the query heads sharing that KV head; no atomics."""
    pid_n = tl.program_id(0)
    bkv = tl.program_id(1)
    b = bkv // KVH
    kvh = bkv % KVH
    G: tl.constexpr = H // KVH
    n0 = pid_n * BN
    kv_off = b.to(tl.int64) * SKB + kvh.to(tl.int64) * SKH
    k_desc = tl.make_tensor_descriptor(K + kv_off, shape=[T, D], strides=[SKT, 1], block_shape=[BN, D])
    v_desc = tl.make_tensor_descriptor(V + kv_off, shape=[T, D], strides=[SKT, 1], block_shape=[BN, D])
    k = k_desc.load([n0, 0])
    v = v_desc.load([n0, 0])
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    qk_scale = sm_scale * LOG2E
    offs_n = n0 + tl.arange(0, BN)
    if WIN > 0:  # noqa: SIM108
        hi = tl.minimum(n0 + BN + WIN - 1, T)
    else:
        hi = T
    for g in range(G):
        h = kvh * G + g
        bh = (b * H + h).to(tl.int64)
        row = bh * T
        q_off = b.to(tl.int64) * SQB + h.to(tl.int64) * SQH
        q_desc = tl.make_tensor_descriptor(Q + q_off, shape=[T, D], strides=[SQT, 1], block_shape=[BM, D])
        do_desc = tl.make_tensor_descriptor(DO + q_off, shape=[T, D], strides=[SQT, 1], block_shape=[BM, D])
        s_desc = tl.make_tensor_descriptor(PB + row * WS, shape=[T, WS], strides=[WS, 1], block_shape=[BM, BN])
        if WIN > 0:
            far = hi  # the window lies inside the bias extent
        else:
            far = ((n0 + E) // 128) * 128 + 128
            far = n0 + ((far - n0 + BM - 1) // BM) * BM
        for m0 in tl.range(n0, tl.minimum(far, hi), BM):  # near: every tile has a bias tile
            offs_m = m0 + tl.arange(0, BM)
            q = q_desc.load([m0, 0])
            do = do_desc.load([m0, 0])
            lse2 = tl.load(LSE + row + offs_m) * LOG2E
            delta = tl.load(DELTA + row + offs_m)
            blk = (m0 // 128) * 128
            st = tl.dot(k, q.T) * qk_scale
            st += tl.trans(s_desc.load([m0, n0 - blk + E]).to(tl.float32)) * LOG2E
            edge = m0 < n0 + BN
            if WIN > 0:
                edge = edge | (m0 + BM - WIN > n0)
            if edge:  # only the causal diagonal and, for a window, its far edge
                dist = offs_m[None, :] - offs_n[:, None]
                valid = dist >= 0
                if WIN > 0:
                    valid = valid & (dist < WIN)
                st = tl.where(valid, st, float("-inf"))
            pt = tl.math.exp2(st - lse2[None, :])
            dv = tl.dot(pt.to(tl.bfloat16), do, dv)
            dpt = tl.dot(v, do.T)
            dst = pt * (dpt - delta[None, :])
            dk = tl.dot(dst.to(tl.bfloat16), q, dk)
        for m0 in tl.range(far, hi, BM):  # far (full attention only): no bias load or transpose
            offs_m = m0 + tl.arange(0, BM)
            q = q_desc.load([m0, 0])
            do = do_desc.load([m0, 0])
            lse2 = tl.load(LSE + row + offs_m) * LOG2E
            delta = tl.load(DELTA + row + offs_m)
            st = tl.dot(k, q.T) * qk_scale
            pt = tl.math.exp2(st - lse2[None, :])
            dv = tl.dot(pt.to(tl.bfloat16), do, dv)
            dpt = tl.dot(v, do.T)
            dst = pt * (dpt - delta[None, :])
            dk = tl.dot(dst.to(tl.bfloat16), q, dk)
    dk_desc = tl.make_tensor_descriptor(DK + kv_off, shape=[T, D], strides=[SKT, 1], block_shape=[BN, D])
    dv_desc = tl.make_tensor_descriptor(DV + kv_off, shape=[T, D], strides=[SKT, 1], block_shape=[BN, D])
    dk_desc.store([n0, 0], (dk * sm_scale).to(tl.bfloat16))
    dv_desc.store([n0, 0], dv.to(tl.bfloat16))


@triton.jit
def _bwd_dq(
    Q,
    K,
    V,
    PB,
    DO,
    LSE,
    DELTA,
    DQ,
    DPB,
    T,
    SQB,
    SQH,
    SQT,
    SKB,
    SKH,
    SKT,
    sm_scale,
    H: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    WIN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    WS: tl.constexpr,
):
    """dQ and dS per query block. dS is written only on the causal / window bias band."""
    if WIN > 0:  # noqa: SIM108
        pid_m = tl.program_id(0)
    else:  # full attention: longest chains first
        pid_m = tl.cdiv(T, BM) - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    kvh = h // (H // KVH)
    m0 = pid_m * BM
    blk = (m0 // 128) * 128
    row = bh.to(tl.int64) * T
    q_off = b.to(tl.int64) * SQB + h.to(tl.int64) * SQH
    kv_off = b.to(tl.int64) * SKB + kvh.to(tl.int64) * SKH
    q_desc = tl.make_tensor_descriptor(Q + q_off, shape=[T, D], strides=[SQT, 1], block_shape=[BM, D])
    do_desc = tl.make_tensor_descriptor(DO + q_off, shape=[T, D], strides=[SQT, 1], block_shape=[BM, D])
    k_desc = tl.make_tensor_descriptor(K + kv_off, shape=[T, D], strides=[SKT, 1], block_shape=[BN, D])
    v_desc = tl.make_tensor_descriptor(V + kv_off, shape=[T, D], strides=[SKT, 1], block_shape=[BN, D])
    s_desc = tl.make_tensor_descriptor(PB + row * WS, shape=[T, WS], strides=[WS, 1], block_shape=[BM, BN])
    ds_desc = tl.make_tensor_descriptor(DPB + row * WS, shape=[T, WS], strides=[WS, 1], block_shape=[BM, BN])
    dq_desc = tl.make_tensor_descriptor(DQ + q_off, shape=[T, D], strides=[SQT, 1], block_shape=[BM, D])
    q = q_desc.load([m0, 0])
    do = do_desc.load([m0, 0])
    offs_m = m0 + tl.arange(0, BM)
    lse2 = tl.load(LSE + row + offs_m) * LOG2E
    delta = tl.load(DELTA + row + offs_m)
    dq = tl.zeros([BM, D], tl.float32)
    qk_scale = sm_scale * LOG2E
    if WIN > 0:  # noqa: SIM108
        lo = tl.maximum(m0 - WIN, 0)
    else:
        lo = 0
    near = tl.maximum(lo, blk - E)
    for n0 in tl.range(lo, near, BN):  # far (full attention only): no bias load
        k = k_desc.load([n0, 0])
        v = v_desc.load([n0, 0])
        p = tl.math.exp2(tl.dot(q, k.T) * qk_scale - lse2[:, None])
        dp = tl.dot(do, v.T)
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds.to(tl.bfloat16), k, dq)
    for n0 in tl.range(near, m0 + BM, BN):  # near: every tile has a bias tile
        k = k_desc.load([n0, 0])
        v = v_desc.load([n0, 0])
        s = tl.dot(q, k.T) * qk_scale
        sb = s_desc.load([m0, n0 - blk + E]).to(tl.float32)
        # (qk * scale - lse2) and (bias * log2(e)) share one FFMA chain; this is a
        # reassociation of s * scale + bias * log2(e) - lse2, not a new formula.
        s = tl.math.fma(sb, LOG2E, s - lse2[:, None])
        edge = n0 + BN > m0
        if WIN > 0:
            edge = edge | (n0 < m0 + BM - WIN)
        if edge:
            dist = offs_m[:, None] - (n0 + tl.arange(0, BN))[None, :]
            valid = dist >= 0
            if WIN > 0:
                valid = valid & (dist < WIN)
            s = tl.where(valid, s, float("-inf"))
        p = tl.math.exp2(s)
        dp = tl.dot(do, v.T)
        ds = p * (dp - delta[:, None])
        ds_desc.store([m0, n0 - blk + E], ds.to(tl.bfloat16))
        dq = tl.dot(ds.to(tl.bfloat16), k, dq)
    dq_desc.store([m0, 0], (dq * sm_scale).to(tl.bfloat16))


@triton.jit
def _bwd_prep(
    O,  # noqa: E741
    DY,
    SINK,
    LSE,
    DO,
    DELTA,
    DSINK,
    GATE,
    DG,
    T,
    SQB,
    SQH,
    SQT,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
):
    """dO, Delta, dSink and dGate from the fp32 forward output (needed to avoid amplifying bf16 O)."""
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    m0 = pid_m * BM
    row = bh.to(tl.int64) * T
    off = b.to(tl.int64) * SQB + h.to(tl.int64) * SQH
    o_desc = tl.make_tensor_descriptor(O + row * D, shape=[T, D], strides=[D, 1], block_shape=[BM, D])
    dy_desc = tl.make_tensor_descriptor(DY + off, shape=[T, D], strides=[SQT, 1], block_shape=[BM, D])
    do_desc = tl.make_tensor_descriptor(DO + off, shape=[T, D], strides=[SQT, 1], block_shape=[BM, D])
    offs_m = m0 + tl.arange(0, BM)
    g_desc = tl.make_tensor_descriptor(GATE + off, shape=[T, D], strides=[SQT, 1], block_shape=[BM, D])
    dg_desc = tl.make_tensor_descriptor(DG + off, shape=[T, D], strides=[SQT, 1], block_shape=[BM, D])
    dy = dy_desc.load([m0, 0]).to(tl.float32)
    y = o_desc.load([m0, 0])
    gate = g_desc.load([m0, 0]).to(tl.float32)
    # __fdividef: PTX approximate division, at most a few fp32 ulp. It is used only here;
    # share below keeps tl.sigmoid because Delta and dS are more sensitive to its rounding.
    sg = tl.extra.cuda.libdevice.fast_dividef(1.0, 1.0 + tl.math.exp2(-gate * LOG2E))
    r = tl.sum(dy * y, 1)
    share = tl.sigmoid(tl.load(LSE + row + offs_m) - tl.load(SINK + row + offs_m).to(tl.float32))
    do_desc.store([m0, 0], (dy * sg * share[:, None]).to(tl.bfloat16))
    dg_desc.store([m0, 0], (dy * y * (1.0 - sg)).to(tl.bfloat16))
    tl.store(DELTA + row + offs_m, share * r)
    tl.store(DSINK + row + offs_m, -(1.0 - share) * r)


@triton.jit
def _shear_k(PB, S, T, H: tl.constexpr, E: tl.constexpr, WS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """S[b, h, i, c] = pb[b, i, h, d = E + (i mod 128) - c] for 0 <= d < E, 0 elsewhere (aligned writes)."""
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    rho = i % 128
    src = PB + (b.to(tl.int64) * T + i[:, None]) * (H * E) + h * E
    dst = S + (bh.to(tl.int64) * T + i[:, None]) * WS
    for c0 in range(0, WS, BN):
        c = c0 + tl.arange(0, BN)[None, :]
        d = E + rho[:, None] - c
        x = tl.load(src + d, mask=(d >= 0) & (d < E), other=0.0)
        tl.store(dst + c, x)


@triton.jit
def _unshear_k(DS, DPB, T, H: tl.constexpr, E: tl.constexpr, WS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """dpb[b, i, h, d] = dS[b, h, i, E + (i mod 128) - d] (aligned writes)."""
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    rho = i % 128
    src = DS + (bh.to(tl.int64) * T + i[:, None]) * WS
    dst = DPB + (b.to(tl.int64) * T + i[:, None]) * (H * E) + h * E
    for d0 in range(0, E, BN):
        d = d0 + tl.arange(0, BN)[None, :]
        tl.store(dst + d, tl.load(src + (E + rho[:, None] - d)))


_SIG = {
    "fwd": ("Q", "K", "V", "PB", "O", "LSE", "SINK", "O32", "GATE"),
    "dkdv": ("Q", "K", "V", "PB", "DO", "LSE", "DELTA", "DK", "DV"),
    "dq": ("Q", "K", "V", "PB", "DO", "LSE", "DELTA", "DQ", "DPB"),
}
_FP32 = {"LSE", "DELTA", "SINK", "DSINK", "O32"}
PREP = {"BM": 64, "warps": 4, "stages": 1}
_STRIDES = ("SQB", "SQH", "SQT", "SKB", "SKH", "SKT")


def _compile(fn, which, heads, kv_heads, dim, extent, window, tile, arch):
    sig = {n: ("*fp32" if n in _FP32 else "*bf16") for n in _SIG[which]}
    sig.update({"T": "i32", **{s: "i32" for s in _STRIDES}, "sm_scale": "fp32"})
    const = {
        "H": heads,
        "KVH": kv_heads,
        "D": dim,
        "E": extent,
        "WIN": window,
        "BM": tile["BM"],
        "BN": tile["BN"],
        "WS": extent + SHEAR,
    }
    sig.update({k: "constexpr" for k in const})
    return aot.compile_kernel(
        fn,
        sig,
        const,
        arch=arch,
        num_warps=tile["warps"],
        num_stages=tile["stages"],
        divisible=(*_SIG[which], "T", *_STRIDES),
    )


def _copy_kernel(fn, names, heads, extent, arch):
    sig = {names[0]: "*bf16", names[1]: "*bf16", "T": "i32"}
    const = {"H": heads, "E": extent, "WS": extent + SHEAR, "BM": COPY["BM"], "BN": COPY["BN"]}
    sig.update({k: "constexpr" for k in const})
    return aot.compile_kernel(
        fn, sig, const, arch=arch, num_warps=COPY["warps"], num_stages=COPY["stages"], divisible=(*names, "T")
    )


def _prep_kernel(heads, dim, arch):
    names = ("O", "DY", "SINK", "LSE", "DO", "DELTA", "DSINK", "GATE", "DG")
    sig = {n: ("*fp32" if n in _FP32 or n == "O" else "*bf16") for n in names}
    sig.update({"T": "i32", "SQB": "i32", "SQH": "i32", "SQT": "i32"})
    const = {"H": heads, "D": dim, "BM": PREP["BM"]}
    sig.update({k: "constexpr" for k in const})
    return aot.compile_kernel(
        _bwd_prep,
        sig,
        const,
        arch=arch,
        num_warps=PREP["warps"],
        num_stages=PREP["stages"],
        divisible=(*names, "T", "SQB", "SQH", "SQT"),
    )


class Kernels(NamedTuple):
    fwd: object
    dkdv: object
    dq: object
    prep: object
    zero_ds: (
        bool  # the backward leaves the bias columns outside the window unwritten, and the bias backward rereads them
    )


def build_kernels(heads, kv_heads, dim, extent, window, arch=None):
    """The Triton kernels of one attention shape."""
    return Kernels(
        _compile(_fwd, "fwd", heads, kv_heads, dim, extent, window, FWD, arch),
        _compile(_bwd_dkdv, "dkdv", heads, kv_heads, dim, extent, window, DKDV, arch),
        _compile(_bwd_dq, "dq", heads, kv_heads, dim, extent, window, DQ, arch),
        _prep_kernel(heads, dim, arch),
        0 < window < extent,
    )


def _shape(cfg):
    return cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent


def supports(extent, window, dim):
    """The shapes the loop splits assume: E and the window multiples of 128 (tiles aligned to the band bounds), window
    <= E (bias always present within the window), D a power of 2 between 16 and 128 (D = 256 overflows in dK/dV)."""
    return (
        extent % SHEAR == 0
        and (window == 0 or (window % SHEAR == 0 and window <= extent))
        and dim in (16, 32, 64, 128)
    )


def _strided(x):
    """x [B, H, T, D] as is if D is contiguous and the other strides are multiples of 16 (the kernel's divisibility
    hint), otherwise a contiguous copy."""
    ok = x.stride(-1) == 1 and all(s % 16 == 0 for s in x.stride()[:3]) and x.data_ptr() % 16 == 0
    return x if ok else x.contiguous()


def _like(x, src):
    """x in src's layout (same strides); copied only if it differs."""
    if x.stride() == src.stride():
        return x
    out = torch.empty_strided(src.shape, src.stride(), dtype=x.dtype, device=x.device)
    out.copy_(x)
    return out


def _strides(q, k):
    return (*q.stride()[:3], *k.stride()[:3])


def _scratch(size, alignment, stream):
    """Global memory for the TMA descriptors built inside the kernel."""
    return torch.empty(size, dtype=torch.int8, device="cuda")


def _forward(c, q, k, v, s, sinks, gate, scale, kernels):
    """Runs the forward on ctx c; returns o and the tensors the backward reads besides s."""
    fwd = kernels.fwd
    triton.set_allocator(_scratch)
    q, k = _strided(q), _strided(k)
    v = _like(_strided(v), k)
    gate = _like(_strided(gate), q)
    b, h, t, d = q.shape
    if t % SHEAR or s.shape != (b, h, t, s.shape[-1]) or not s.is_contiguous():
        raise ValueError("expected a contiguous sheared bias [B, H, T, E + 128] and T a multiple of 128")
    sink = sinks.reshape(b, h, t).float().contiguous()
    o = torch.empty_strided(q.shape, q.stride(), dtype=q.dtype, device=q.device)
    lse = torch.empty(b, h, t, dtype=torch.float32, device=q.device)
    o32 = torch.empty(b, h, t, d, dtype=torch.float32, device=q.device)
    fwd[(t // FWD["BM"], b * h, 1)](q, k, v, s, o, lse, sink, o32, gate, t, *_strides(q, k), scale)
    c.scale, c.kernels, c.sink_shape, c.sink_dtype = scale, kernels, sinks.shape, sinks.dtype
    return o, (q, k, v, o32, lse, sink, gate)


def _backward(c, dy, q, k, v, s, o32, lse, sink, gate):
    """dq, dk, dv, dS, dsinks and dgate from the tensors _forward kept and the sheared bias s."""
    kernels = c.kernels
    triton.set_allocator(_scratch)
    b, h, t, _ = q.shape
    kvh = k.shape[1]
    dy = _like(_strided(dy), q)
    do = torch.empty_strided(q.shape, q.stride(), dtype=q.dtype, device=q.device)
    dg = torch.empty_strided(q.shape, q.stride(), dtype=q.dtype, device=q.device)
    delta = torch.empty(b, h, t, dtype=torch.float32, device=q.device)
    dsink = torch.empty(b, h, t, dtype=torch.float32, device=q.device)
    kernels.prep[(t // PREP["BM"], b * h, 1)](o32, dy, sink, lse, do, delta, dsink, gate, dg, t, *q.stride()[:3])
    # otherwise the backward writes the whole band that is reread
    ds = torch.zeros_like(s) if kernels.zero_ds else torch.empty_like(s)
    dq = torch.empty_strided(q.shape, q.stride(), dtype=q.dtype, device=q.device)
    dk = torch.empty_strided(k.shape, k.stride(), dtype=k.dtype, device=k.device)
    dv = torch.empty_strided(k.shape, k.stride(), dtype=k.dtype, device=k.device)
    st = _strides(q, k)
    kernels.dkdv[(t // DKDV["BN"], b * kvh, 1)](q, k, v, s, do, lse, delta, dk, dv, t, *st, c.scale)
    kernels.dq[(t // DQ["BM"], b * h, 1)](q, k, v, s, do, lse, delta, dq, ds, t, *st, c.scale)
    return dq, dk, dv, ds, dsink.reshape(c.sink_shape).to(c.sink_dtype), dg


class _Attn(torch.autograd.Function):
    @staticmethod
    def forward(c, q, k, v, s, sinks, gate, scale, kernels):
        o, kept = _forward(c, q, k, v, s, sinks, gate, scale, kernels)
        q, k, v, o32, lse, sink, gate = kept
        c.save_for_backward(q, k, v, s, o32, lse, sink, gate)
        return o

    @staticmethod
    def backward(c, dy):
        q, k, v, s, o32, lse, sink, gate = c.saved_tensors
        return (*_backward(c, dy, q, k, v, s, o32, lse, sink, gate), None, None)


class _AttnRelative(torch.autograd.Function):
    """The attention with its sheared bias built from the relative states inside: the bias [B, H, T, E + 128] is not
    kept for the backward but rebuilt there from the states, which are E / d_rel times smaller."""

    @staticmethod
    def forward(c, q, k, v, relative, proj, sinks, gate, scale, kernels, shear_kernels):
        relative = aot.aligned(relative)
        s = sheared_bias.shear_forward(shear_kernels, relative, proj)
        o, kept = _forward(c, q, k, v, s, sinks, gate, scale, kernels)
        c.save_for_backward(*kept, relative)
        c.proj, c.shear_kernels = proj, shear_kernels
        return o

    @staticmethod
    def backward(c, dy):
        q, k, v, o32, lse, sink, gate, relative = c.saved_tensors
        s = sheared_bias.shear_forward(c.shear_kernels, relative, c.proj)
        dq, dk, dv, ds, dsink, dg = _backward(c, dy, q, k, v, s, o32, lse, sink, gate)
        del s
        drel = sheared_bias.shear_backward(c.shear_kernels, ds, c.proj, relative.shape)
        return dq, dk, dv, drel, None, dsink, dg, None, None, None


def attention(kernels, query, key, value, sheared_bias, sinks, gate, scale):
    """y = attention(q, k, v; sheared bias) * sigmoid(lse - sink) * sigmoid(gate), [B, H, T, D] in query's layout; gate
    is [B, H, T, D] (gate_proj logits, view of [B, T, H, D]). Differentiable in q, k, v, sheared bias, sinks and
    gate."""
    return _Attn.apply(query, key, value, sheared_bias, sinks, gate, scale, kernels)


def attention_relative(kernels, shear_kernels, query, key, value, relative_states, proj, sinks, gate, scale):
    """attention() with the sheared bias of relative_states [B, T, H, d_rel] bf16 and the frozen proj [d_rel, E] built
    inside, and rebuilt in the backward instead of kept. Differentiable in q, k, v, relative_states, sinks and gate."""
    return _AttnRelative.apply(query, key, value, relative_states, proj, sinks, gate, scale, kernels, shear_kernels)
