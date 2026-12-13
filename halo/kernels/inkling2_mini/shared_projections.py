"""The projections of an attention module that read one input, in Triton: one forward kernel computes every
projection's base GEMM and its LoRA term (x A^T in the same K loop, then s (xA) B^T in the epilogue, one rounding) and
writes each projection to its own contiguous output; the backward computes dX for all of them in one kernel,
accumulating dy W and (s dy B) A in registers, then dB and dA in one kernel each. The frozen weights, the LoRA A and B
of the projections become views of three shared buffers, so no step concatenates anything. Outputs and gradients are
reached through pointer tables, one entry per projection."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import triton
import triton.language as tl

BN = 128  # every projection starts on an N tile: a tile belongs to one projection
ALIGN = 256  # projections start on multiples of this, so the forward may take 256-wide tiles
BM = 64
BK = 64
# dX tiles: 128 rows x 256 of its columns, the reduction over the projections' columns in steps of 64.
DX_BM, DX_BO, DX_BN = 128, 256, 64
# TMA kernels: tiles and whether their main loop is warp-specialized (tuned on H100).
TMA_FWD = {"BM": 128, "BN": 256, "BK": 64, "num_warps": 8, "num_stages": 3, "WS": True}
TMA_DX = {"BM": 128, "BN": 64, "BO": 256, "num_warps": 8, "num_stages": 3, "WS": True}
USE_TMA = True
# The backward adds the adapters' gradients into buffers their .grad views, instead of handing them to autograd.
INPLACE_GRADS = False
_F = tl.constexpr


@triton.jit
def _pick(seg, p0, p1, p2, p3, p4, p5):
    """The pointer of projection ``seg`` among six, without a device table."""
    p = p0
    if seg == 1:
        p = p1
    if seg == 2:
        p = p2
    if seg == 3:
        p = p3
    if seg == 4:
        p = p4
    if seg == 5:
        p = p5
    return p


@triton.jit
def _fwd(
    x_ptr,
    w_ptr,
    a_ptr,
    b_ptr,
    scale_ptr,
    tile_seg_ptr,
    tile_lora_ptr,
    tile_first_ptr,
    seg_start_ptr,
    seg_width_ptr,
    seg_stride_ptr,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    xa_ptr,
    T,
    K: _F,
    R: _F,
    LR: _F,
    BM: _F,
    BN: _F,
    BK: _F,
):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    live = rows < T
    rows64 = rows.to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    lora = tl.load(tile_lora_ptr + pid_n)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    xa = tl.zeros((BM, R), dtype=tl.float32)
    rk = tl.arange(0, R)
    cols64 = cols.to(tl.int64)
    if lora >= 0:
        a_rows = (lora * R + rk).to(tl.int64)
        for k0 in range(0, K, BK):
            kk = k0 + tl.arange(0, BK)
            xt = tl.load(x_ptr + rows64[:, None] * K + kk[None, :], mask=live[:, None], other=0.0)
            acc = tl.dot(xt, tl.trans(tl.load(w_ptr + cols64[:, None] * K + kk[None, :])), acc)
            xa = tl.dot(xt, tl.trans(tl.load(a_ptr + a_rows[:, None] * K + kk[None, :])), xa)
    else:
        for k0 in range(0, K, BK):
            kk = k0 + tl.arange(0, BK)
            xt = tl.load(x_ptr + rows64[:, None] * K + kk[None, :], mask=live[:, None], other=0.0)
            acc = tl.dot(xt, tl.trans(tl.load(w_ptr + cols64[:, None] * K + kk[None, :])), acc)
    if lora >= 0:
        xa16 = xa.to(tl.bfloat16)
        bt = tl.load(b_ptr + cols.to(tl.int64)[:, None] * R + rk[None, :])
        scale = tl.load(scale_ptr + lora)
        acc += scale * tl.dot(xa16, tl.trans(bt))
        if tl.load(tile_first_ptr + pid_n) != 0:
            tl.store(xa_ptr + rows64[:, None] * LR + (lora * R + rk)[None, :], xa16, mask=live[:, None])
    seg = tl.load(tile_seg_ptr + pid_n)
    width = tl.load(seg_width_ptr + seg)
    local = cols - tl.load(seg_start_ptr + seg)
    stride = tl.multiple_of(tl.load(seg_stride_ptr + seg), 16)
    out = _pick(seg, o0, o1, o2, o3, o4, o5)
    tl.store(
        out + rows64[:, None] * stride + local[None, :],
        acc.to(tl.bfloat16),
        mask=live[:, None] & (local < width)[None, :],
    )


@triton.jit
def _dx_segment(
    acc,
    gp,
    w_ptr,
    a_ptr,
    b_ptr,
    scale_ptr,
    rows64,
    live,
    kk,
    start,
    width,
    stride,
    lora,
    dxa_ptr,
    write_dxa,
    K: _F,
    R: _F,
    LR: _F,
    BM: _F,
    BN: _F,
    BK: _F,
):
    """One projection's share of dX: dy W over its N tiles, then (s dy B) A when it carries adapters. Branch-free inner
    loops, so Triton pipelines the loads."""
    rk = tl.arange(0, R)
    tiles = tl.cdiv(width, BN)
    if lora >= 0:
        dxa = tl.zeros((BM, R), dtype=tl.float32)
        for t in range(0, tiles):
            local = t * BN + tl.arange(0, BN)
            cols64 = (start + local).to(tl.int64)
            g = tl.load(
                gp + rows64[:, None] * stride + local[None, :],
                mask=live[:, None] & (local < width)[None, :],
                other=0.0,
            )
            acc = tl.dot(g, tl.load(w_ptr + cols64[:, None] * K + kk[None, :]), acc)
            dxa = tl.dot(g, tl.load(b_ptr + cols64[:, None] * R + rk[None, :]), dxa)
        dxa16 = (dxa * tl.load(scale_ptr + lora)).to(tl.bfloat16)
        acc = tl.dot(dxa16, tl.load(a_ptr + (lora * R + rk).to(tl.int64)[:, None] * K + kk[None, :]), acc)
        if write_dxa:
            tl.store(dxa_ptr + rows64[:, None] * LR + (lora * R + rk)[None, :], dxa16, mask=live[:, None])
    else:
        for t in range(0, tiles):
            local = t * BN + tl.arange(0, BN)
            cols64 = (start + local).to(tl.int64)
            g = tl.load(
                gp + rows64[:, None] * stride + local[None, :],
                mask=live[:, None] & (local < width)[None, :],
                other=0.0,
            )
            acc = tl.dot(g, tl.load(w_ptr + cols64[:, None] * K + kk[None, :]), acc)
    return acc


@triton.jit
def _bwd_dx(
    w_ptr,
    a_ptr,
    b_ptr,
    scale_ptr,
    seg_lora_ptr,
    seg_start_ptr,
    seg_width_ptr,
    seg_stride_ptr,
    g0,
    g1,
    g2,
    g3,
    g4,
    g5,
    present,
    dxa_ptr,
    dx_ptr,
    T,
    K: _F,
    R: _F,
    LR: _F,
    BM: _F,
    BN: _F,
    BK: _F,
    GROUP: _F,
):
    # BK tiles dX's columns, BN steps the reduction over the projections' columns; programs grouped by GROUP row
    # tiles so neighbours share the gradient rows and the weight columns in L2.
    pid = tl.program_id(0)
    num_m, num_k = tl.cdiv(T, BM), K // BK
    per_group = GROUP * num_k
    first_m = (pid // per_group) * GROUP
    size = tl.minimum(num_m - first_m, GROUP)
    pid_m = first_m + (pid % per_group) % size
    pid_k = (pid % per_group) // size
    rows = pid_m * BM + tl.arange(0, BM)
    live = rows < T
    rows64 = rows.to(tl.int64)
    kk = pid_k * BK + tl.arange(0, BK)
    acc = tl.zeros((BM, BK), dtype=tl.float32)
    write_dxa = pid_k == 0
    for s in tl.static_range(6):
        if ((present >> s) & 1) != 0:
            if s == 0:
                gp = g0
            elif s == 1:
                gp = g1
            elif s == 2:
                gp = g2
            elif s == 3:
                gp = g3
            elif s == 4:
                gp = g4
            else:
                gp = g5
            acc = _dx_segment(
                acc,
                gp,
                w_ptr,
                a_ptr,
                b_ptr,
                scale_ptr,
                rows64,
                live,
                kk,
                tl.load(seg_start_ptr + s),
                tl.load(seg_width_ptr + s),
                tl.multiple_of(tl.load(seg_stride_ptr + s), 16),
                tl.load(seg_lora_ptr + s),
                dxa_ptr,
                write_dxa,
                K,
                R,
                LR,
                BM,
                BN,
                BK,
            )
    tl.store(dx_ptr + rows64[:, None] * K + kk[None, :], acc.to(tl.bfloat16), mask=live[:, None])


@triton.jit
def _fwd_tma(
    x_ptr,
    w_ptr,
    a_ptr,
    b_ptr,
    scale_ptr,
    tile_seg_ptr,
    tile_lora_ptr,
    tile_first_ptr,
    seg_start_ptr,
    seg_width_ptr,
    seg_stride_ptr,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    xa_ptr,
    T,
    NCOLS,
    NT,
    K: _F,
    R: _F,
    LR: _F,
    BM: _F,
    BN: _F,
    BK: _F,
    WS: _F,
    GROUP: _F,
):
    """Forward through TMA tiles, the K loop warp-specialized (loads in one warp group, the dots in the others);
    programs grouped by GROUP row tiles so neighbours share x rows and weight columns in L2."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(T, BM)
    per_group = GROUP * NT
    first_m = (pid // per_group) * GROUP
    size = tl.minimum(num_m - first_m, GROUP)
    pid_m = first_m + (pid % per_group) % size
    pid_n = (pid % per_group) // size
    m0, n0 = pid_m * BM, pid_n * BN
    x_desc = tl.make_tensor_descriptor(x_ptr, shape=[T, K], strides=[K, 1], block_shape=[BM, BK])
    w_desc = tl.make_tensor_descriptor(w_ptr, shape=[NCOLS, K], strides=[K, 1], block_shape=[BN, BK])
    lora = tl.load(tile_lora_ptr + pid_n)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if lora >= 0:
        a_desc = tl.make_tensor_descriptor(a_ptr, shape=[LR, K], strides=[K, 1], block_shape=[R, BK])
        xa = tl.zeros((BM, R), dtype=tl.float32)
        for k in tl.range(0, K // BK, warp_specialize=WS):
            xt = x_desc.load([m0, k * BK])
            acc = tl.dot(xt, w_desc.load([n0, k * BK]).T, acc)
            xa = tl.dot(xt, a_desc.load([lora * R, k * BK]).T, xa)
        xa16 = xa.to(tl.bfloat16)
        rk = tl.arange(0, R)
        cols = n0 + tl.arange(0, BN)
        bt = tl.load(b_ptr + cols.to(tl.int64)[:, None] * R + rk[None, :])
        acc += tl.load(scale_ptr + lora) * tl.dot(xa16, tl.trans(bt))
        if tl.load(tile_first_ptr + pid_n) != 0:
            rows = m0 + tl.arange(0, BM)
            tl.store(
                xa_ptr + rows.to(tl.int64)[:, None] * LR + (lora * R + rk)[None, :], xa16, mask=(rows < T)[:, None]
            )
    else:
        for k in tl.range(0, K // BK, warp_specialize=WS):
            acc = tl.dot(x_desc.load([m0, k * BK]), w_desc.load([n0, k * BK]).T, acc)
    seg = tl.load(tile_seg_ptr + pid_n)
    width = tl.load(seg_width_ptr + seg)
    stride = tl.multiple_of(tl.load(seg_stride_ptr + seg), 16)
    out_desc = tl.make_tensor_descriptor(
        _pick(seg, o0, o1, o2, o3, o4, o5), shape=[T, width], strides=[stride, 1], block_shape=[BM, BN]
    )
    out_desc.store([m0, n0 - tl.load(seg_start_ptr + seg)], acc.to(tl.bfloat16))


@triton.jit
def _fwd_gemm(
    x_ptr,
    w_ptr,
    tile_list_ptr,
    tile_seg_ptr,
    seg_start_ptr,
    seg_width_ptr,
    seg_stride_ptr,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    xa_ptr,
    a_start,
    T,
    NROWS,
    NT,
    K: _F,
    LR: _F,
    BM: _F,
    BN: _F,
    BK: _F,
    WS: _F,
    GROUP: _F,
):
    """y = x W^T over the listed N tiles (the projections of the group, then the LoRA A rows, whose columns are
    x A^T): a branch-free TMA GEMM, warp-specialized K loop, programs grouped by GROUP row tiles."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(T, BM)
    per_group = GROUP * NT
    first_m = (pid // per_group) * GROUP
    size = tl.minimum(num_m - first_m, GROUP)
    pid_m = first_m + (pid % per_group) % size
    tile = tl.load(tile_list_ptr + (pid % per_group) // size)
    m0, n0 = pid_m * BM, tile * BN
    x_desc = tl.make_tensor_descriptor(x_ptr, shape=[T, K], strides=[K, 1], block_shape=[BM, BK])
    w_desc = tl.make_tensor_descriptor(w_ptr, shape=[NROWS, K], strides=[K, 1], block_shape=[BN, BK])
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K // BK, warp_specialize=WS):
        acc = tl.dot(x_desc.load([m0, k * BK]), w_desc.load([n0, k * BK]).T, acc)
    seg = tl.load(tile_seg_ptr + tile * (BN // 128))
    if seg == 6:
        xa_desc = tl.make_tensor_descriptor(xa_ptr, shape=[T, LR], strides=[LR, 1], block_shape=[BM, BN])
        xa_desc.store([m0, n0 - a_start], acc.to(tl.bfloat16))
    else:
        width = tl.load(seg_width_ptr + seg)
        stride = tl.multiple_of(tl.load(seg_stride_ptr + seg), 16)
        out_desc = tl.make_tensor_descriptor(
            _pick(seg, o0, o1, o2, o3, o4, o5), shape=[T, width], strides=[stride, 1], block_shape=[BM, BN]
        )
        out_desc.store([m0, n0 - tl.load(seg_start_ptr + seg)], acc.to(tl.bfloat16))


@triton.jit
def _lora_epilogue(
    xa_ptr,
    b_ptr,
    scale_ptr,
    tile_list_ptr,
    tile_seg_ptr,
    tile_lora_ptr,
    seg_start_ptr,
    seg_width_ptr,
    seg_stride_ptr,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    T,
    R: _F,
    LR: _F,
    BM: _F,
    BN: _F,
):
    """y += s (x A^T) B^T on the projections carrying adapters, in place (PEFT's order: the base rounded, then the
    sum)."""
    pid_m = tl.program_id(0)
    tile = tl.load(tile_list_ptr + tl.program_id(1))
    rows = pid_m * BM + tl.arange(0, BM)
    live = rows < T
    rows64 = rows.to(tl.int64)
    rk = tl.arange(0, R)
    lora = tl.load(tile_lora_ptr + tile)
    seg = tl.load(tile_seg_ptr + tile)
    cols = tile * BN + tl.arange(0, BN)
    xa = tl.load(xa_ptr + rows64[:, None] * LR + (lora * R + rk)[None, :], mask=live[:, None], other=0.0)
    bt = tl.load(b_ptr + cols.to(tl.int64)[:, None] * R + rk[None, :])
    delta = tl.load(scale_ptr + lora) * tl.dot(xa, tl.trans(bt))
    width = tl.load(seg_width_ptr + seg)
    stride = tl.multiple_of(tl.load(seg_stride_ptr + seg), 16)
    local = cols - tl.load(seg_start_ptr + seg)
    out = _pick(seg, o0, o1, o2, o3, o4, o5) + rows64[:, None] * stride + local[None, :]
    mask = live[:, None] & (local < width)[None, :]
    tl.store(out, (tl.load(out, mask=mask, other=0.0).to(tl.float32) + delta).to(tl.bfloat16), mask=mask)


@triton.jit
def _bwd_dxa(
    dy_ptr,
    b_ptr,
    scale_ptr,
    seg_lora_ptr,
    seg_start_ptr,
    seg_width_ptr,
    dxa_ptr,
    T,
    NCOLS,
    R: _F,
    LR: _F,
    BM: _F,
    BN: _F,
    NSEG: _F,
):
    """s dy B for each projection carrying adapters, from the gathered gradient [T, NCOLS]: [T, LR], scaled."""
    pid_m = tl.program_id(0)
    rows = pid_m * BM + tl.arange(0, BM)
    live = rows < T
    rows64 = rows.to(tl.int64)
    rk = tl.arange(0, R)
    for s in tl.static_range(NSEG):
        lora = tl.load(seg_lora_ptr + s)
        if lora >= 0:
            start = tl.load(seg_start_ptr + s)
            acc = tl.zeros((BM, R), dtype=tl.float32)
            for t in range(0, tl.cdiv(tl.load(seg_width_ptr + s), BN)):
                cols = start + t * BN + tl.arange(0, BN)
                g = tl.load(dy_ptr + rows64[:, None] * NCOLS + cols[None, :], mask=live[:, None], other=0.0)
                acc = tl.dot(g, tl.load(b_ptr + cols.to(tl.int64)[:, None] * R + rk[None, :]), acc)
            acc = acc * tl.load(scale_ptr + lora)
            tl.store(
                dxa_ptr + rows64[:, None] * LR + (lora * R + rk)[None, :], acc.to(tl.bfloat16), mask=live[:, None]
            )


@triton.jit
def _bwd_dx_tma(
    dy_ptr, w_ptr, dxa_ptr, a_ptr, dx_ptr, T, NCOLS, K: _F, LR: _F, BM: _F, BN: _F, BO: _F, GROUP: _F, WS: _F
):
    """dX = dy W + (s dy B) A: a TMA GEMM over the gathered gradient, warp-specialized reduction loop, the LoRA term
    one more dot in the epilogue; programs grouped by GROUP row tiles for L2 reuse."""
    pid = tl.program_id(0)
    num_m, num_o = tl.cdiv(T, BM), K // BO
    per_group = GROUP * num_o
    first_m = (pid // per_group) * GROUP
    size = tl.minimum(num_m - first_m, GROUP)
    pid_m = first_m + (pid % per_group) % size
    pid_o = (pid % per_group) // size
    m0, o0 = pid_m * BM, pid_o * BO
    dy_desc = tl.make_tensor_descriptor(dy_ptr, shape=[T, NCOLS], strides=[NCOLS, 1], block_shape=[BM, BN])
    w_desc = tl.make_tensor_descriptor(w_ptr, shape=[NCOLS, K], strides=[K, 1], block_shape=[BN, BO])
    acc = tl.zeros((BM, BO), dtype=tl.float32)
    for n in tl.range(0, NCOLS // BN, warp_specialize=WS):
        acc = tl.dot(dy_desc.load([m0, n * BN]), w_desc.load([n * BN, o0]), acc)
    dxa_desc = tl.make_tensor_descriptor(dxa_ptr, shape=[T, LR], strides=[LR, 1], block_shape=[BM, LR])
    a_desc = tl.make_tensor_descriptor(a_ptr, shape=[LR, K], strides=[K, 1], block_shape=[LR, BO])
    acc = tl.dot(dxa_desc.load([m0, 0]), a_desc.load([0, o0]), acc)
    dx_desc = tl.make_tensor_descriptor(dx_ptr, shape=[T, K], strides=[K, 1], block_shape=[BM, BO])
    dx_desc.store([m0, o0], acc.to(tl.bfloat16))


@triton.jit
def _bwd_db(
    xa_ptr,
    scale_ptr,
    tile_seg_ptr,
    tile_lora_ptr,
    seg_start_ptr,
    seg_width_ptr,
    seg_stride_ptr,
    g0,
    g1,
    g2,
    g3,
    g4,
    g5,
    present,
    db_ptr,
    T,
    R: _F,
    LR: _F,
    BN: _F,
    BT: _F,
):
    """dB rows of one N tile: s dy^T xa over all tokens; tiles without LoRA or gradient write zeros."""
    nt = tl.program_id(0)
    cols = nt * BN + tl.arange(0, BN)
    rk = tl.arange(0, R)
    lora = tl.load(tile_lora_ptr + nt)
    seg = tl.load(tile_seg_ptr + nt)
    acc = tl.zeros((BN, R), dtype=tl.float32)
    if (lora >= 0) & (((present >> seg) & 1) != 0):
        width = tl.load(seg_width_ptr + seg)
        local = cols - tl.load(seg_start_ptr + seg)
        stride = tl.multiple_of(tl.load(seg_stride_ptr + seg), 16)
        gp = _pick(seg, g0, g1, g2, g3, g4, g5)
        for t0 in range(0, T, BT):
            tt = t0 + tl.arange(0, BT)
            tlive = tt < T
            tt64 = tt.to(tl.int64)
            g = tl.load(
                gp + tt64[:, None] * stride + local[None, :], mask=tlive[:, None] & (local < width)[None, :], other=0.0
            )
            xa = tl.load(xa_ptr + tt64[:, None] * LR + (lora * R + rk)[None, :], mask=tlive[:, None], other=0.0)
            acc = tl.dot(tl.trans(g), xa, acc)
        acc = acc * tl.load(scale_ptr + lora)
    tl.store(db_ptr + cols.to(tl.int64)[:, None] * R + rk[None, :], acc.to(tl.bfloat16))


@triton.jit
def _bwd_db_split(
    xa_ptr,
    tile_seg_ptr,
    tile_lora_ptr,
    seg_start_ptr,
    seg_width_ptr,
    seg_stride_ptr,
    g0,
    g1,
    g2,
    g3,
    g4,
    g5,
    present,
    part_ptr,
    T,
    CHUNK,
    NTILES,
    R: _F,
    LR: _F,
    BN: _F,
    BT: _F,
):
    """Partial dy^T xa of one N tile over one chunk of tokens, fp32, into part[chunk]; summed in a fixed order after."""
    nt, chunk = tl.program_id(0), tl.program_id(1)
    cols = nt * BN + tl.arange(0, BN)
    rk = tl.arange(0, R)
    lora = tl.load(tile_lora_ptr + nt)
    seg = tl.load(tile_seg_ptr + nt)
    acc = tl.zeros((BN, R), dtype=tl.float32)
    if (lora >= 0) & (((present >> seg) & 1) != 0):
        width = tl.load(seg_width_ptr + seg)
        stride = tl.multiple_of(tl.load(seg_stride_ptr + seg), 16)
        local = cols - tl.load(seg_start_ptr + seg)
        gp = _pick(seg, g0, g1, g2, g3, g4, g5)
        for t0 in range(chunk * CHUNK, tl.minimum(T, (chunk + 1) * CHUNK), BT):
            tt = t0 + tl.arange(0, BT)
            tlive = tt < T
            tt64 = tt.to(tl.int64)
            g = tl.load(
                gp + tt64[:, None] * stride + local[None, :], mask=tlive[:, None] & (local < width)[None, :], other=0.0
            )
            xa = tl.load(xa_ptr + tt64[:, None] * LR + (lora * R + rk)[None, :], mask=tlive[:, None], other=0.0)
            acc = tl.dot(tl.trans(g), xa, acc)
    tl.store(part_ptr + ((chunk * NTILES + nt) * BN + tl.arange(0, BN))[:, None].to(tl.int64) * R + rk[None, :], acc)


@triton.jit
def _bwd_da(dxa_ptr, x_ptr, da_ptr, T, involved, fresh, K: _F, LR: _F, R: _F, BK: _F, BT: _F, ACC: _F):
    """dA = dxa^T x: [LR, K], one K tile per program. With ACC it is added to the gradient at da_ptr the way autograd
    adds a bf16 gradient, for the adapters set in the involved mask; one set in the fresh mask is overwritten."""
    pid_k = tl.program_id(0)
    kk = pid_k * BK + tl.arange(0, BK)
    rl = tl.arange(0, LR)
    acc = tl.zeros((LR, BK), dtype=tl.float32)
    for t0 in range(0, T, BT):
        tt = t0 + tl.arange(0, BT)
        tlive = tt < T
        tt64 = tt.to(tl.int64)
        d = tl.load(dxa_ptr + tt64[:, None] * LR + rl[None, :], mask=tlive[:, None], other=0.0)
        xt = tl.load(x_ptr + tt64[:, None] * K + kk[None, :], mask=tlive[:, None], other=0.0)
        acc = tl.dot(tl.trans(d), xt, acc)
    value = acc.to(tl.bfloat16)
    offsets = rl[:, None] * K + kk[None, :]
    if ACC:
        lora = rl // R
        live = ((involved >> lora) & 1) != 0
        add = live & (((fresh >> lora) & 1) == 0)
        old = tl.load(da_ptr + offsets, mask=add[:, None], other=0.0)
        value = tl.where(add[:, None], (old.to(tl.float32) + value.to(tl.float32)).to(tl.bfloat16), value)
        tl.store(da_ptr + offsets, value, mask=live[:, None])
    else:
        tl.store(da_ptr + offsets, value)


@triton.jit
def _db_finish(part_ptr, row_scales_ptr, tile_lora_ptr, grad_ptr, fresh, CHUNKS: _F, COLUMNS: _F, R: _F, BN: _F):
    """dB = s * the sum of the split-T partials, added to the gradient at grad_ptr as autograd adds a bf16 gradient
    (overwritten for an adapter set in the fresh mask); one N tile per program, tiles without adapters skipped."""
    tile = tl.program_id(0)
    lora = tl.load(tile_lora_ptr + tile)
    if lora >= 0:
        rows = tile * BN + tl.arange(0, BN)
        rr = tl.arange(0, R)
        offsets = rows[:, None] * R + rr[None, :]
        total = tl.zeros((BN, R), dtype=tl.float32)
        for c in range(CHUNKS):
            total += tl.load(part_ptr + c * COLUMNS * R + offsets)
        value = (total * tl.load(row_scales_ptr + rows)[:, None]).to(tl.bfloat16)
        if ((fresh >> lora) & 1) == 0:
            value = (tl.load(grad_ptr + offsets).to(tl.float32) + value.to(tl.float32)).to(tl.bfloat16)
        tl.store(grad_ptr + offsets, value)


@dataclass(frozen=True)
class _Segment:
    name: str
    start: int  # first column in the shared weight (a multiple of BN)
    width: int  # the projection's real width
    lora: int  # index of its adapters, -1 without
    stride: int  # row stride of its output and gradient: the width rounded up to 16 elements


def _lora_ready(lin: nn.Module, x: torch.Tensor) -> bool:
    return (
        not lin.disable_adapters
        and not lin.merged
        and list(lin.active_adapters) == ["default"]
        and isinstance(lin.lora_dropout["default"], nn.Identity)
        and x.dtype == torch.bfloat16
    )


def _base(module: nn.Module) -> nn.Module:
    return module.base_layer if hasattr(module, "base_layer") else module


class SharedProjections:
    """``project(x, count)`` runs the first ``count`` parts, adapters in the order given; ``groups`` lists the counts
    that may be asked for."""

    def __init__(self, parts: list[tuple[str, nn.Module]], groups: list[int]):
        self.modules = [module for _, module in parts]
        loras = [m for m in self.modules if hasattr(m, "lora_A")]
        weights = [_base(m).weight for m in self.modules]
        hidden = weights[0].shape[1]
        if any(w.requires_grad or w.dtype != torch.bfloat16 or w.shape[1] != hidden for w in weights) or any(
            _base(m).bias is not None for m in self.modules
        ):
            raise ValueError("shared projections take frozen bias-free bf16 weights of one input width")
        ranks = {m.lora_A["default"].weight.shape[0] for m in loras}
        dtypes = {t.dtype for m in loras for t in (m.lora_A["default"].weight, m.lora_B["default"].weight)}
        if len(ranks) > 1 or (dtypes and dtypes != {torch.bfloat16}) or hidden % BK:
            raise ValueError("shared projections take one LoRA rank, bf16 adapters and a width multiple of 64")
        rank = ranks.pop() if ranks else 16
        if rank % 16 or rank > 64:
            raise ValueError(f"shared projections take a LoRA rank multiple of 16 up to 64, got {rank}")
        self.rank, self.hidden = rank, hidden
        device = weights[0].device
        segments, offset, lora_index = [], 0, 0
        for (name, module), weight in zip(parts, weights, strict=True):
            index = -1
            if hasattr(module, "lora_A"):
                index, lora_index = lora_index, lora_index + 1
            segments.append(_Segment(name, offset, weight.shape[0], index, triton.cdiv(weight.shape[0], 16) * 16))
            offset += triton.cdiv(weight.shape[0], ALIGN) * ALIGN
        self.segments, self.columns = segments, offset
        self.lora_count = lora_index
        # The LoRA A rows follow the projections in the same buffer: the forward GEMM yields x A^T as extra columns.
        lr_rows = max(1, lora_index) * rank
        self.a_start = offset
        weight = torch.zeros(offset + triton.cdiv(lr_rows, ALIGN) * ALIGN, hidden, dtype=torch.bfloat16, device=device)
        a_cat = weight[offset : offset + lr_rows]
        b_cat = torch.zeros(offset, rank, dtype=torch.bfloat16, device=device)
        for segment, module, w in zip(segments, self.modules, weights, strict=True):
            rows = slice(segment.start, segment.start + segment.width)
            weight[rows].copy_(w.detach())
            _base(module).weight.data = weight[rows]
            if segment.lora >= 0:
                a, b = module.lora_A["default"].weight, module.lora_B["default"].weight
                a_rows = slice(segment.lora * rank, (segment.lora + 1) * rank)
                a_cat[a_rows].copy_(a.detach())
                b_cat[rows].copy_(b.detach())
                # The adapters become views of the shared buffers: the optimizer steps them in place.
                a.data = a_cat[a_rows]
                b.data = b_cat[rows]
        self.weight, self.a_cat, self.b_cat = weight, a_cat, b_cat
        self.lora_tile_lists = {}
        self.tile_lists = {}
        for width in (BN, ALIGN):
            a_tiles = list(range(self.a_start // width, weight.shape[0] // width))
            for count in groups:
                group = self.group_tiles_for(segments, count) * BN // width
                self.tile_lists[count, width] = torch.tensor(
                    list(range(group)) + a_tiles, dtype=torch.int32, device=device
                )
        self.group_tiles = {}
        for count in groups:
            last = segments[count - 1]
            self.group_tiles[count] = (last.start + triton.cdiv(last.width, ALIGN) * ALIGN) // BN
        tiles = self.weight.shape[0] // BN
        tile_seg = torch.full((tiles,), 6, dtype=torch.int32)
        tile_lora = torch.full((tiles,), -1, dtype=torch.int32)
        tile_first = torch.zeros(tiles, dtype=torch.int32)
        tile_last = torch.zeros(tiles, dtype=torch.int32)
        for index, segment in enumerate(segments):
            first, count_tiles = segment.start // BN, triton.cdiv(segment.width, BN)
            tile_seg[first : first + count_tiles] = index
            tile_lora[first : first + count_tiles] = segment.lora
            tile_first[first] = 1
            tile_last[first + count_tiles - 1] = 1
        self.tables = {
            name: t.to(device)
            for name, t in (("seg", tile_seg), ("lora", tile_lora), ("first", tile_first), ("last", tile_last))
        }
        self.seg_start = torch.tensor([s.start for s in segments], dtype=torch.int32, device=device)
        self.seg_width = torch.tensor([s.width for s in segments], dtype=torch.int32, device=device)
        self.seg_stride = torch.tensor([s.stride for s in segments], dtype=torch.int32, device=device)
        self.seg_lora = torch.tensor([s.lora for s in segments], dtype=torch.int32, device=device)
        row_scales = torch.zeros(self.columns, dtype=torch.float32)
        for segment, module in zip(segments, self.modules, strict=True):
            if segment.lora >= 0:
                row_scales[segment.start : segment.start + segment.width] = float(module.scaling["default"])
        self.row_scales = row_scales.to(device)
        for count in groups:
            group = self.group_tiles_for(segments, count)
            self.lora_tile_lists[count] = torch.tensor(
                [t for t in range(group) if int(tile_lora[t]) >= 0], dtype=torch.int32, device=device
            )
        self.scales = torch.tensor(
            [float(m.scaling["default"]) for m in loras] or [1.0], dtype=torch.float32, device=device
        )
        self._lora_modules = loras
        # Gradient buffers laid out as a_cat and b_cat; each adapter's .grad is a view of its rows.
        self.grad_a = torch.zeros_like(a_cat)
        self.grad_b = torch.zeros_like(b_cat)
        self._grad_views = {}
        for segment, module in zip(segments, self.modules, strict=True):
            if segment.lora >= 0:
                a_rows = slice(segment.lora * rank, (segment.lora + 1) * rank)
                rows = slice(segment.start, segment.start + segment.width)
                self._grad_views[segment.lora] = (
                    (module.lora_A["default"].weight, self.grad_a[a_rows]),
                    (module.lora_B["default"].weight, self.grad_b[rows]),
                )
        if len(segments) > 6:
            raise ValueError("shared projections take at most six projections")

    @staticmethod
    def group_tiles_for(segments, count: int) -> int:
        last = segments[count - 1]
        return (last.start + triton.cdiv(last.width, ALIGN) * ALIGN) // BN

    def ready(self, x: torch.Tensor, count: int) -> bool:
        return (
            x.dtype == torch.bfloat16
            and x.is_cuda
            and all(not hasattr(m, "lora_A") or _lora_ready(m, x) for m in self.modules[:count])
        )

    def bind_grads(self, count: int) -> tuple[int, int] | None:
        """Points the .grad of the first count parts' adapters at the gradient buffers; returns the bitmasks
        (involved, fresh) over adapter indices, fresh marking a .grad that was None. None when some .grad is a tensor
        of its own (autograd put it there): the caller then hands this call's gradients to autograd."""
        involved = fresh = 0
        for segment in self.segments[:count]:
            if segment.lora < 0:
                continue
            pairs = self._grad_views[segment.lora]
            grads = [param.grad for param, _ in pairs]
            if all(g is None for g in grads):
                fresh |= 1 << segment.lora
            elif not all(
                g is not None and g.data_ptr() == view.data_ptr() and g.shape == view.shape
                for g, (_, view) in zip(grads, pairs, strict=True)
            ):
                return None
            involved |= 1 << segment.lora
        for segment in self.segments[:count]:
            if segment.lora >= 0 and (fresh >> segment.lora) & 1:
                for param, view in self._grad_views[segment.lora]:
                    param.grad = view
        return involved, fresh

    def project(self, x: torch.Tensor, count: int) -> tuple[torch.Tensor, ...]:
        params = [t for m in self._lora_modules for t in (m.lora_A["default"].weight, m.lora_B["default"].weight)]
        return _SharedProjectionsFunction.apply(x, self, count, *params)


def _scratch(size, alignment, stream):
    """Global memory for the TMA descriptors the kernels build."""
    return torch.empty(size, dtype=torch.int8, device="cuda")


def _padded(grad: torch.Tensor, stride: int) -> torch.Tensor:
    """A contiguous gradient whose row stride is ``stride`` (the sinks' 24 columns padded to 32)."""
    if grad.shape[1] == stride:
        return grad.contiguous()
    return torch.nn.functional.pad(grad, (0, stride - grad.shape[1]))


def _six(tensors, filler: torch.Tensor) -> list[torch.Tensor]:
    """Six pointer arguments: the given tensors, then ``filler`` (never read: its bit in ``present`` is clear)."""
    return [filler if t is None else t for t in tensors] + [filler] * (6 - len(tensors))


class _SharedProjectionsFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, plan: SharedProjections, count: int, *params):
        x2 = x.reshape(-1, plan.hidden).contiguous()
        tokens = x2.shape[0]
        segments = plan.segments[:count]
        outs = [torch.empty(tokens, s.stride, dtype=x.dtype, device=x.device) for s in segments]
        lr = max(1, plan.lora_count) * plan.rank
        xa = torch.empty(tokens, lr, dtype=x.dtype, device=x.device)
        tiles = plan.group_tiles[count]
        if USE_TMA:
            triton.set_allocator(_scratch)
            c = TMA_FWD
            tile_list = plan.tile_lists[count, c["BN"]]
            pointers = _six(outs, xa)
            _fwd_gemm[(triton.cdiv(tokens, c["BM"]) * tile_list.numel(),)](
                x2,
                plan.weight,
                tile_list,
                plan.tables["seg"],
                plan.seg_start,
                plan.seg_width,
                plan.seg_stride,
                *pointers,
                xa,
                plan.a_start,
                tokens,
                plan.weight.shape[0],
                tile_list.numel(),
                K=plan.hidden,
                LR=lr,
                BM=c["BM"],
                BN=c["BN"],
                BK=c["BK"],
                WS=c["WS"],
                GROUP=8,
                num_warps=c["num_warps"],
                num_stages=c["num_stages"],
            )
            lora_tiles = plan.lora_tile_lists[count]
            if lora_tiles.numel():
                _lora_epilogue[(triton.cdiv(tokens, 64), lora_tiles.numel())](
                    xa,
                    plan.b_cat,
                    plan.scales,
                    lora_tiles,
                    plan.tables["seg"],
                    plan.tables["lora"],
                    plan.seg_start,
                    plan.seg_width,
                    plan.seg_stride,
                    *pointers,
                    tokens,
                    R=plan.rank,
                    LR=lr,
                    BM=64,
                    BN=BN,
                    num_warps=4,
                )
            ctx.save_for_backward(x2, xa)
            ctx.plan, ctx.count, ctx.shape = plan, count, x.shape
            lead = x.shape[:-1]
            return tuple(o[:, : s.width].view(*lead, s.width) for o, s in zip(outs, segments, strict=True))
        grid = (triton.cdiv(tokens, BM), tiles)
        _fwd[grid](
            x2,
            plan.weight,
            plan.a_cat,
            plan.b_cat,
            plan.scales,
            plan.tables["seg"],
            plan.tables["lora"],
            plan.tables["first"],
            plan.seg_start,
            plan.seg_width,
            plan.seg_stride,
            *_six(outs, xa),
            xa,
            tokens,
            K=plan.hidden,
            R=plan.rank,
            LR=lr,
            BM=BM,
            BN=BN,
            BK=BK,
            num_warps=4,
            num_stages=3,
        )
        ctx.save_for_backward(x2, xa)
        ctx.plan, ctx.count, ctx.shape = plan, count, x.shape
        lead = x.shape[:-1]
        return tuple(o[:, : s.width].view(*lead, s.width) for o, s in zip(outs, segments, strict=True))

    @staticmethod
    def backward(ctx, *grads):
        x2, xa = ctx.saved_tensors
        plan, count = ctx.plan, ctx.count
        tokens = x2.shape[0]
        segments = plan.segments[:count]
        flat = [
            None if g is None else _padded(g.reshape(tokens, s.width), s.stride)
            for g, s in zip(grads, segments, strict=True)
        ]
        present = sum(1 << i for i, g in enumerate(flat) if g is not None)
        pointers = _six(flat, x2)
        lr = xa.shape[1]
        if USE_TMA:
            triton.set_allocator(_scratch)
            cols = plan.group_tiles[count] * BN
            parts = []
            for g, s in zip(flat, segments, strict=True):
                span = triton.cdiv(s.width, ALIGN) * ALIGN
                parts.append(
                    torch.zeros(tokens, span, dtype=x2.dtype, device=x2.device)
                    if g is None
                    else torch.nn.functional.pad(g[:, : s.width], (0, span - s.width))
                )
            dy = torch.cat(parts, dim=1)
            dxa = torch.zeros(tokens, lr, dtype=x2.dtype, device=x2.device)
            _bwd_dxa[(triton.cdiv(tokens, 64),)](
                dy,
                plan.b_cat,
                plan.scales,
                plan.seg_lora,
                plan.seg_start,
                plan.seg_width,
                dxa,
                tokens,
                cols,
                R=plan.rank,
                LR=lr,
                BM=64,
                BN=BN,
                NSEG=count,
                num_warps=4,
            )
            dx = torch.empty(tokens, plan.hidden, dtype=x2.dtype, device=x2.device)
            c = TMA_DX
            _bwd_dx_tma[(triton.cdiv(tokens, c["BM"]) * (plan.hidden // c["BO"]),)](
                dy,
                plan.weight,
                dxa,
                plan.a_cat,
                dx,
                tokens,
                cols,
                K=plan.hidden,
                LR=lr,
                BM=c["BM"],
                BN=c["BN"],
                BO=c["BO"],
                GROUP=8,
                WS=c["WS"],
                num_warps=c["num_warps"],
                num_stages=c["num_stages"],
            )
            ntiles = plan.columns // BN
            chunks = max(1, min(16, triton.cdiv(tokens, 1024)))
            part = torch.empty(chunks, plan.columns, plan.rank, dtype=torch.float32, device=x2.device)
            _bwd_db_split[(ntiles, chunks)](
                xa,
                plan.tables["seg"],
                plan.tables["lora"],
                plan.seg_start,
                plan.seg_width,
                plan.seg_stride,
                *pointers,
                present,
                part,
                tokens,
                triton.cdiv(tokens, chunks),
                ntiles,
                R=plan.rank,
                LR=lr,
                BN=BN,
                BT=64,
                num_warps=4,
            )
            masks = plan.bind_grads(count) if INPLACE_GRADS and plan.lora_count else None
            if masks is not None:
                involved, fresh = masks
                _db_finish[(plan.group_tiles[count],)](
                    part,
                    plan.row_scales,
                    plan.tables["lora"],
                    plan.grad_b,
                    fresh,
                    CHUNKS=chunks,
                    COLUMNS=plan.columns,
                    R=plan.rank,
                    BN=BN,
                    num_warps=4,
                )
                _bwd_da[(plan.hidden // BK,)](
                    dxa,
                    x2,
                    plan.grad_a,
                    tokens,
                    involved,
                    fresh,
                    K=plan.hidden,
                    LR=lr,
                    R=plan.rank,
                    BK=BK,
                    BT=64,
                    ACC=True,
                    num_warps=4,
                )
                return (dx.view(ctx.shape), None, None, *([None] * (2 * plan.lora_count)))
            db = (part.sum(0) * plan.row_scales[:, None]).to(torch.bfloat16)
            da = torch.empty_like(plan.a_cat)
            _bwd_da[(plan.hidden // BK,)](
                dxa, x2, da, tokens, 0, 0, K=plan.hidden, LR=lr, R=plan.rank, BK=BK, BT=64, ACC=False, num_warps=4
            )
            return _grads(plan, dx, da, db, ctx.shape)
        dxa = torch.zeros(tokens, lr, dtype=x2.dtype, device=x2.device)
        dx = torch.empty(tokens, plan.hidden, dtype=x2.dtype, device=x2.device)
        _bwd_dx[(triton.cdiv(tokens, DX_BM) * (plan.hidden // DX_BO),)](
            plan.weight,
            plan.a_cat,
            plan.b_cat,
            plan.scales,
            plan.seg_lora,
            plan.seg_start,
            plan.seg_width,
            plan.seg_stride,
            *pointers,
            present,
            dxa,
            dx,
            tokens,
            K=plan.hidden,
            R=plan.rank,
            LR=lr,
            BM=DX_BM,
            BN=DX_BN,
            BK=DX_BO,
            GROUP=8,
            num_warps=8,
            num_stages=3,
        )
        db = torch.empty_like(plan.b_cat)
        _bwd_db[(plan.columns // BN,)](
            xa,
            plan.scales,
            plan.tables["seg"],
            plan.tables["lora"],
            plan.seg_start,
            plan.seg_width,
            plan.seg_stride,
            *pointers,
            present,
            db,
            tokens,
            R=plan.rank,
            LR=lr,
            BN=BN,
            BT=64,
            num_warps=4,
        )
        da = torch.empty_like(plan.a_cat)
        _bwd_da[(plan.hidden // BK,)](
            dxa, x2, da, tokens, 0, 0, K=plan.hidden, LR=lr, R=plan.rank, BK=BK, BT=64, ACC=False, num_warps=4
        )
        return _grads(plan, dx, da, db, ctx.shape)


def _grads(plan, dx, da, db, shape):
    out = []
    for segment in plan.segments:
        if segment.lora < 0:
            continue
        rows = slice(segment.start, segment.start + segment.width)
        a_rows = slice(segment.lora * plan.rank, (segment.lora + 1) * plan.rank)
        out += [da[a_rows], db[rows]]
    return (dx.view(shape), None, None, *out)
