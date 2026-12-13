"""The router backward's gradient split in one launch: fp32 ``dl`` as its bf16 (hi, mid, lo) parts, laid end to end in
the order the weight parts pair them, bit for bit the torch sequence of conversions and subtractions."""

import functools

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot

BLOCK = 1024


@triton.jit
def _sub_rn(a, b):
    """fp32 subtraction with subnormals kept, as torch's CUDA kernels do (Triton's own arithmetic flushes them)."""
    return tl.inline_asm_elementwise(
        "sub.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _split3_cat(dl, out, n, C: tl.constexpr, WEIGHT_PARTS: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n
    x = tl.load(dl + offs, mask=live, other=0.0)
    hi = x.to(tl.bfloat16)
    rest = _sub_rn(x, hi.to(tl.float32))
    mid = rest.to(tl.bfloat16)
    lo = _sub_rn(rest, mid.to(tl.float32)).to(tl.bfloat16)
    width = C * (3 if WEIGHT_PARTS == 1 else 5)
    base = out + (offs // C) * width + offs % C
    tl.store(base, hi, mask=live)
    tl.store(base + C, mid, mask=live)
    tl.store(base + 2 * C, lo, mask=live)
    if WEIGHT_PARTS == 2:
        tl.store(base + 3 * C, hi, mask=live)
        tl.store(base + 4 * C, mid, mask=live)


@functools.cache
def _kernel(columns: int, weight_parts: int):
    const = {"C": columns, "WEIGHT_PARTS": weight_parts, "BLOCK": BLOCK}
    return aot.compile_kernel(
        _split3_cat,
        {"dl": "*fp32", "out": "*bf16", "n": "i64", **{k: "constexpr" for k in const}},
        const,
        num_warps=4,
    )


def split3_cat(dl: torch.Tensor, weight_parts: int) -> torch.Tensor:
    """``[rows, C]`` fp32 -> ``[rows, C * pairs]`` bf16: (hi, mid, lo) for one weight part, (hi, mid, lo, hi, mid) for two."""
    if weight_parts not in (1, 2):
        raise ValueError(f"the router weight comes in one or two bf16 parts, got {weight_parts}")
    dl = dl.contiguous()
    rows, columns = dl.shape
    out = torch.empty(rows, columns * (3 if weight_parts == 1 else 5), dtype=torch.bfloat16, device=dl.device)
    if dl.numel():
        _kernel(columns, weight_parts)[(triton.cdiv(dl.numel(), BLOCK), 1, 1)](dl, out, dl.numel())
    return out
