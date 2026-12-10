"""PEFT lora.Linear layer for a frozen bf16 base with fp32 adapters (r 16, scaling alpha / r): base GEMM on cuBLAS,
LoRA path in Triton in "bf16x3" (fp32 operand split into hi + lo bf16, products hi.hi + hi.lo + lo.hi accumulated in
fp32; x and dy are already bf16 and need two). Forward: xa = x A^T (split-K), then an output kernel reads the bf16
base and adds s xa B^T in place. Backward: dxa = s dy B (split-K); dB = s dy^T xa and dA = dxa^T x (reductions over
T in SPLIT slices); dx = bf16(dx_base + bf16(dxa A)), dx_base = dy W (cuBLAS)."""

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot

WARPS = 4
SPLIT = 16  # slices of T for dA and dB
KCH = 128  # reduction slice of x A^T and dy B (split-K), last slice masked


@triton.jit
def _hi_lo(v):
    hi = v.to(tl.bfloat16)
    return hi, (v - hi.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _dot_b_f(a_bf16, b_f32, acc):
    """acc + a (exact bf16) @ b (fp32) in two bf16 products."""
    b_hi, b_lo = _hi_lo(b_f32)
    acc = tl.dot(a_bf16, b_hi, acc)
    return tl.dot(a_bf16, b_lo, acc)


@triton.jit
def _dot_f_f(a_f32, b_f32):
    """a (fp32) @ b (fp32) in three bf16 products (hi.hi + hi.lo + lo.hi)."""
    a_hi, a_lo = _hi_lo(a_f32)
    b_hi, b_lo = _hi_lo(b_f32)
    acc = tl.dot(a_hi, b_hi)
    acc = tl.dot(a_hi, b_lo, acc)
    return tl.dot(a_lo, b_hi, acc)


@triton.jit
def _xa(x, a, xa, n_rows, IN, RR, R: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, KCH: tl.constexpr):
    """xa[s] [T, R] = x [T, slice s of IN] @ A^T, A [RR, IN] fp32 (R: RR padded to a power of 2 >= 16); the slices are
    summed afterwards."""
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    s = tl.program_id(1)
    r = tl.arange(0, R)
    rm = (rows < n_rows)[:, None]
    acc = tl.zeros([BT, R], dtype=tl.float32)
    for k0 in tl.range(0, KCH, BK):
        k = s * KCH + k0 + tl.arange(0, BK)
        km = k < IN
        xt = tl.load(x + rows.to(tl.int64)[:, None] * IN + k[None, :], mask=rm & km[None, :], other=0.0)
        at = tl.load(a + r[None, :] * IN + k[:, None], mask=km[:, None] & (r < RR)[None, :], other=0.0)  # A^T [BK, R]
        acc = _dot_b_f(xt, at, acc)
    tl.store(xa + (s * n_rows + rows).to(tl.int64)[:, None] * R + r[None, :], acc, mask=rm)


@triton.jit
def _lora_out(
    base, xa, b, y, n_rows, OUT, RR, R: tl.constexpr, SCALE: tl.constexpr, BT: tl.constexpr, BO: tl.constexpr
):
    """y = bf16(base + SCALE * xa @ B^T), B [OUT, R] fp32."""
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    o = tl.program_id(1) * BO + tl.arange(0, BO)
    r = tl.arange(0, R)
    om = o < OUT
    rm = (rows < n_rows)[:, None]
    xat = tl.load(xa + rows.to(tl.int64)[:, None] * R + r[None, :], mask=rm, other=0.0)
    bt = tl.load(b + o[None, :] * RR + r[:, None], mask=(r < RR)[:, None] & om[None, :], other=0.0)  # B^T [R, BO]
    lo = _dot_f_f(xat, bt)
    off = rows.to(tl.int64)[:, None] * OUT + o[None, :]
    m2 = rm & om[None, :]
    bs = tl.load(base + off, mask=m2, other=0.0).to(tl.float32)
    tl.store(y + off, (bs + SCALE * lo).to(tl.bfloat16), mask=m2)


@triton.jit
def _dxa(
    dy,
    b,
    dxa,
    n_rows,
    OUT,
    RR,
    R: tl.constexpr,
    SCALE: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    KCH: tl.constexpr,
):
    """dxa[s] [T, R] = SCALE * dy [T, slice s of OUT] @ B; the slices are summed afterwards."""
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    s = tl.program_id(1)
    r = tl.arange(0, R)
    rm = (rows < n_rows)[:, None]
    acc = tl.zeros([BT, R], dtype=tl.float32)
    for k0 in tl.range(0, KCH, BK):
        k = s * KCH + k0 + tl.arange(0, BK)
        km = k < OUT
        gt = tl.load(dy + rows.to(tl.int64)[:, None] * OUT + k[None, :], mask=rm & km[None, :], other=0.0)
        bt = tl.load(b + k[:, None] * RR + r[None, :], mask=km[:, None] & (r < RR)[None, :], other=0.0)
        acc = _dot_b_f(gt, bt, acc)
    tl.store(dxa + (s * n_rows + rows).to(tl.int64)[:, None] * R + r[None, :], acc * SCALE, mask=rm)


@triton.jit
def _tmm(p, q, out, n_rows, M, CHUNK, R: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr):
    """out[s] [M, R] = p[T_s, M]^T @ q[T_s, R] over slice s of T (p bf16, q fp32); the slices are summed afterwards."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    s = tl.program_id(1)
    r = tl.arange(0, R)
    mm = m < M
    acc = tl.zeros([BM, R], dtype=tl.float32)
    for t0 in tl.range(0, CHUNK, BT):
        t = s * CHUNK + t0 + tl.arange(0, BT)
        tm = (t < n_rows)[:, None]
        pt = tl.load(p + t.to(tl.int64)[None, :] * M + m[:, None], mask=tm.T & mm[:, None], other=0.0)  # p^T [BM, BT]
        qt = tl.load(q + t.to(tl.int64)[:, None] * R + r[None, :], mask=tm, other=0.0)
        acc = _dot_b_f(pt, qt, acc)
    tl.store(out + (s * M + m).to(tl.int64)[:, None] * R + r[None, :], acc, mask=mm[:, None])


@triton.jit
def _dx(dxb, dxa, a, dx, n_rows, IN, RR, R: tl.constexpr, BT: tl.constexpr, BI: tl.constexpr):
    """dx = bf16(dx_base + bf16(dxa @ A)), A [R, IN] fp32."""
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    i = tl.program_id(1) * BI + tl.arange(0, BI)
    r = tl.arange(0, R)
    rm = (rows < n_rows)[:, None]
    im = i < IN
    g = tl.load(dxa + rows.to(tl.int64)[:, None] * R + r[None, :], mask=rm, other=0.0)
    at = tl.load(a + r[:, None] * IN + i[None, :], mask=(r < RR)[:, None] & im[None, :], other=0.0)
    lo = _dot_f_f(g, at).to(tl.bfloat16).to(tl.float32)
    off = rows.to(tl.int64)[:, None] * IN + i[None, :]
    m2 = rm & im[None, :]
    base = tl.load(dxb + off, mask=m2, other=0.0).to(tl.float32)
    tl.store(dx + off, (base + lo).to(tl.bfloat16), mask=m2)


def _tiles(padded):
    """Tiles per padded rank: fewer rows per program as R grows (about 16 live fp32 values per thread in the [rows, R]
    accumulators and the hi/lo split operands)."""
    rows = max(16, 64 * 16 // padded)
    return {"xa": (rows, 64), "out": (16, 128), "dxa": (rows, 64), "tmm": (rows, 64), "dx": (16, 128)}


def _padded(rank):
    """Rank padded to a power of 2 >= 16 (tl.dot); the added columns are masked to zero."""
    return max(16, triton.next_power_of_2(rank))


def _kernels(padded, scale, arch=None):
    TILES = _tiles(padded)

    def c(fn, sig, const):
        return aot.compile_kernel(fn, {**sig, **{k: "constexpr" for k in const}}, const, arch=arch, num_warps=WARPS)

    i32, f32, b16 = "i32", "*fp32", "*bf16"
    return {
        "xa": c(
            _xa,
            {"x": b16, "a": f32, "xa": f32, "n_rows": i32, "IN": i32, "RR": i32},
            {"R": padded, "BT": TILES["xa"][0], "BK": TILES["xa"][1], "KCH": KCH},
        ),
        "out": c(
            _lora_out,
            {"base": b16, "xa": f32, "b": f32, "y": b16, "n_rows": i32, "OUT": i32, "RR": i32},
            {"R": padded, "SCALE": scale, "BT": TILES["out"][0], "BO": TILES["out"][1]},
        ),
        "dxa": c(
            _dxa,
            {"dy": b16, "b": f32, "dxa": f32, "n_rows": i32, "OUT": i32, "RR": i32},
            {"R": padded, "SCALE": scale, "BT": TILES["dxa"][0], "BK": TILES["dxa"][1], "KCH": KCH},
        ),
        "tmm": c(
            _tmm,
            {"p": b16, "q": f32, "out": f32, "n_rows": i32, "M": i32, "CHUNK": i32},
            {"R": padded, "BM": TILES["tmm"][0], "BT": TILES["tmm"][1]},
        ),
        "dx": c(
            _dx,
            {"dxb": b16, "dxa": f32, "a": f32, "dx": b16, "n_rows": i32, "IN": i32, "RR": i32},
            {"R": padded, "BT": TILES["dx"][0], "BI": TILES["dx"][1]},
        ),
    }


def build(ref, ctx):
    lin = ctx.case.module
    w = lin.base_layer.weight
    a_p, b_p = lin.lora_A["default"].weight, lin.lora_B["default"].weight
    scale = float(lin.scaling["default"])
    if w.requires_grad or w.dtype != torch.bfloat16 or a_p.dtype != torch.float32 or b_p.dtype != torch.float32:
        raise ValueError("the kernels support a frozen bf16 base and fp32 adapters only")
    rank, (out_f, in_f) = a_p.shape[0], w.shape
    rp = _padded(rank)
    k = _kernels(rp, scale)
    TILES = _tiles(rp)
    wd = w.detach()
    cdiv = triton.cdiv

    def t_mm(p, q, rows, m):
        chunk = cdiv(cdiv(rows, SPLIT), TILES["tmm"][1]) * TILES["tmm"][1]
        part = torch.empty(SPLIT, m, rp, dtype=torch.float32, device=p.device)
        k["tmm"][(cdiv(m, TILES["tmm"][0]), SPLIT, 1)](p, q, part, rows, m, chunk)
        return part.sum(0)[:, :rank]

    class _Lora(torch.autograd.Function):
        @staticmethod
        def forward(c, x, a, b):
            shape = x.shape
            x2 = x.reshape(-1, in_f).contiguous()
            rows = x2.shape[0]
            part = torch.empty(cdiv(in_f, KCH), rows, rp, dtype=torch.float32, device=x.device)
            k["xa"][(cdiv(rows, TILES["xa"][0]), cdiv(in_f, KCH), 1)](x2, a, part, rows, in_f, rank)
            xa = part.sum(0)  # [T, rp], columns >= rank are zero
            base = torch.mm(x2, wd.t())
            y = torch.empty_like(base)
            k["out"][(cdiv(rows, TILES["out"][0]), cdiv(out_f, TILES["out"][1]), 1)](base, xa, b, y, rows, out_f, rank)
            c.save_for_backward(x2, xa, a, b)
            c.shape = shape
            return y.view(*shape[:-1], out_f)

        @staticmethod
        def backward(c, dy):
            x2, xa, a, b = c.saved_tensors
            rows = x2.shape[0]
            dy2 = dy.reshape(-1, out_f).contiguous()
            part = torch.empty(cdiv(out_f, KCH), rows, rp, dtype=torch.float32, device=dy.device)
            k["dxa"][(cdiv(rows, TILES["dxa"][0]), cdiv(out_f, KCH), 1)](dy2, b, part, rows, out_f, rank)
            dxa = part.sum(0)
            db = t_mm(dy2, xa, rows, out_f) * scale  # [OUT, rank]
            da = t_mm(x2, dxa, rows, in_f).t()  # [rank, IN]
            dxb = torch.mm(dy2, wd)
            dx = torch.empty_like(dxb)
            k["dx"][(cdiv(rows, TILES["dx"][0]), cdiv(in_f, TILES["dx"][1]), 1)](dxb, dxa, a, dx, rows, in_f, rank)
            return dx.view(c.shape), da.contiguous(), db.contiguous()

    def fn(x):
        return _Lora.apply(x, a_p, b_p)

    return fn
