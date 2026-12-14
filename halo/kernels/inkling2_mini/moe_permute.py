"""Inkling-2-Mini's MoE permute/unpermute in Triton, specialized for the model's geometry: ``H`` a compile-time
constant (2304 = 9 * 256, so no column mask), sentinel rows clamped to row 0 and zeroed by a scalar, fp32
accumulation in ``halo.kernels.moe_permute``'s ``k`` order. The weighted unpermute's backward is that reference's
own (same saved tensors, delegated); ``build_kernels`` compiles the forward bundle ahead of time, and the entry
points fall back to the reference functions off their compiled geometry, dtype or device."""

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot
from halo.kernels.moe_permute import MoEGatherPermute as _RefGatherPermute
from halo.kernels.moe_permute import MoEWeightedUnpermute as _RefWeightedUnpermute

# Measured on H100: a 512-wide one-program-per-row gather on two warps and a 256-wide single-warp reduce.
GATHER_BH, GATHER_WARPS, GATHER_2D = 512, 2, False
REDUCE_BH, REDUCE_WARPS = 256, 1

_DT = {torch.float32: "*fp32", torch.bfloat16: "*bf16"}


def _cdiv(a, b):
    return -(-a // b)


@triton.jit
def _gather_fwd(src, idx, dst, H: tl.constexpr, BLOCK_H: tl.constexpr, NCHUNK: tl.constexpr, EVEN: tl.constexpr):
    # dst[row] = src[idx[row]]; 2D grid (row, column block) with NCHUNK = 1, else one program per row looping chunks.
    row = tl.program_id(0).to(tl.int64)
    src_row = tl.load(idx + row).to(tl.int64)
    for chunk in tl.static_range(NCHUNK):
        cols = tl.program_id(1) * BLOCK_H + chunk * BLOCK_H + tl.arange(0, BLOCK_H)
        cols = tl.max_contiguous(tl.multiple_of(cols, BLOCK_H), BLOCK_H)
        if EVEN:
            tl.store(dst + row * H + cols, tl.load(src + src_row * H + cols))
        else:
            mask = cols < H
            tl.store(dst + row * H + cols, tl.load(src + src_row * H + cols, mask=mask, other=0.0), mask=mask)


@triton.jit
def _gather_reduce_fast(
    src,
    weight,
    inv_map,
    dst,
    n_src,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_SENTINEL: tl.constexpr,
    EVEN: tl.constexpr,
):
    # dst[r] = sum_k w[inv_map[r, k]] * src[inv_map[r, k]] over k < TOP_K, fp32 accumulation. HAS_SENTINEL is picked
    # by the launcher from shapes alone (sentinels pad inv_map to n_out * TOP_K slots), so the dense case loads
    # unguarded; the sentinel case clamps the row and zeroes invalid rows via tl.where, keeping the load unmasked.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    cols = tl.max_contiguous(tl.multiple_of(cols, BLOCK_H), BLOCK_H)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map + row * TOP_K + k).to(tl.int64)
        is_valid = src_row < n_src
        if HAS_SENTINEL:
            src_row = tl.minimum(src_row, (n_src - 1).to(tl.int64))
        if EVEN:
            vals = tl.load(src + src_row * H + cols).to(tl.float32)
        else:
            vals = tl.load(src + src_row * H + cols, mask=cols < H, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight + src_row).to(tl.float32)
        if HAS_SENTINEL:
            vals = tl.where(is_valid, vals, 0.0)
        acc += vals
    if EVEN:
        tl.store(dst + row * H + cols, acc)
    else:
        tl.store(dst + row * H + cols, acc, mask=cols < H)


def _check_block(block, warps):
    if block <= 0 or block & (block - 1) or warps <= 0 or warps & (warps - 1) or warps > 32:
        raise ValueError(f"block {block} and warps {warps} must be powers of two, warps at most 32")


def _gather_kernel(hidden, dtype, block, warps, two_d, arch=None):
    const = {
        "H": hidden,
        "BLOCK_H": block,
        "NCHUNK": 1 if two_d else _cdiv(hidden, block),
        "EVEN": hidden % block == 0,
    }
    sig = {"src": _DT[dtype], "idx": "*i64", "dst": _DT[dtype], **dict.fromkeys(const, "constexpr")}
    return aot.compile_kernel(_gather_fwd, sig, const, arch=arch, num_warps=warps, divisible=("src", "idx", "dst"))


def _reduce_kernels(hidden, top_k, dtype, block, warps, arch=None):
    kernels = {}
    for has_weight, key in ((False, "reduce"), (True, "reduce_weighted")):
        for has_sentinel, suffix in ((True, ""), (False, "_nosentinel")):
            const = {
                "H": hidden,
                "TOP_K": top_k,
                "BLOCK_H": block,
                "HAS_WEIGHT": has_weight,
                "HAS_SENTINEL": has_sentinel,
                "EVEN": hidden % block == 0,
            }
            sig = {
                "src": _DT[dtype],
                "weight": _DT[dtype],
                "inv_map": "*i64",
                "dst": _DT[dtype],
                "n_src": "i32",
                **dict.fromkeys(const, "constexpr"),
            }
            kernels[key + suffix] = aot.compile_kernel(
                _gather_reduce_fast,
                sig,
                const,
                arch=arch,
                num_warps=warps,
                divisible=("src", "weight", "inv_map", "dst"),
            )
    return kernels


def build_kernels(
    hidden=2304,
    top_k=8,
    dtype=torch.bfloat16,
    arch=None,
    *,
    gather_block=GATHER_BH,
    gather_warps=GATHER_WARPS,
    gather_2d=GATHER_2D,
    reduce_block=REDUCE_BH,
    reduce_warps=REDUCE_WARPS,
    only=None,
):
    """The compiled bundle for one (hidden, top_k, dtype): ``gather_fwd`` and the four ``reduce*`` binaries (weighted
    or not, sentinel-guarded or not), plus the geometry the launchers read; the weighted unpermute's backward is the
    reference's own, so no ``bwd*`` binary is compiled. ``only`` ("gather" or "reduce") compiles one part, for
    sweeping a single kernel's tile; the entry points treat a partial bundle as unusable and fall back."""
    if dtype not in _DT:
        raise ValueError(f"moe_permute kernels support {sorted(_DT, key=str)} only, got {dtype}")
    if hidden <= 0 or top_k <= 0 or only not in (None, "gather", "reduce"):
        raise ValueError(f"hidden {hidden}, top_k {top_k} and only {only!r} must be positive / a known part")
    for block, warps in ((gather_block, gather_warps), (reduce_block, reduce_warps)):
        _check_block(block, warps)
    kernels = {
        "hidden": hidden,
        "top_k": top_k,
        "dtype": dtype,
        "gather_block": gather_block,
        "gather_2d": bool(gather_2d),
        "reduce_block": reduce_block,
    }
    if only in (None, "gather"):
        kernels["gather_fwd"] = _gather_kernel(hidden, dtype, gather_block, gather_warps, bool(gather_2d), arch)
    if only in (None, "reduce"):
        kernels.update(_reduce_kernels(hidden, top_k, dtype, reduce_block, reduce_warps, arch))
    return kernels


def _gather_fwd_fast(tokens, sorted_token_idx, kernels):
    """``tokens[sorted_token_idx]``; inputs and index are made contiguous and 16-byte aligned, as compiled."""
    out = torch.empty((sorted_token_idx.shape[0], tokens.shape[1]), device=tokens.device, dtype=tokens.dtype)
    if out.shape[0] == 0:
        return out
    grid = (out.shape[0], _cdiv(kernels["hidden"], kernels["gather_block"]) if kernels["gather_2d"] else 1, 1)
    kernels["gather_fwd"][grid](aot.aligned(tokens), aot.aligned(sorted_token_idx), out)
    return out


def _reduce_rows_fast(src, inv_map, kernels, weight=None):
    """Weighted or plain gather-reduce over ``inv_map`` (see ``_gather_reduce_fast`` the kernel)."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    n_src = src.shape[0]
    if n_out == 0:
        return out
    if n_src == 0:
        return torch.zeros_like(out)
    suffix = "" if n_src != n_out * top_k else "_nosentinel"
    key = ("reduce_weighted" if weight is not None else "reduce") + suffix
    weight_arg = aot.aligned(weight) if weight is not None else aot.aligned(src)
    grid = (n_out, _cdiv(hidden, kernels["reduce_block"]), 1)
    kernels[key][grid](aot.aligned(src), weight_arg, aot.aligned(inv_map), out, n_src)
    return out


def _usable(kernels, data, sorted_token_idx, inv_map, needed, weight=None):
    if not isinstance(kernels, dict) or not data.is_cuda or data.dtype != kernels.get("dtype"):
        return False
    if data.ndim != 2 or data.shape[1] != kernels.get("hidden"):
        return False
    if sorted_token_idx.dtype != torch.int64 or inv_map.dtype != torch.int64 or not sorted_token_idx.is_cuda:
        return False
    if inv_map.ndim != 2 or inv_map.shape[1] != kernels.get("top_k") or not inv_map.is_cuda:
        return False
    if weight is not None and (weight.dtype != kernels["dtype"] or weight.ndim != 1):
        return False
    return all(kernels.get(k) is not None for k in needed)


class _GatherPermute(torch.autograd.Function):
    """``tokens[sorted_token_idx]`` with the gather-reduce backward of ``halo.kernels.moe_permute`` (saves inv_map)."""

    @staticmethod
    def forward(ctx, tokens, sorted_token_idx, inv_map, kernels):
        ctx.kernels = kernels
        ctx.save_for_backward(inv_map)
        return _gather_fwd_fast(tokens, sorted_token_idx, kernels)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return _reduce_rows_fast(grad_sorted, inv_map, ctx.kernels), None, None, None


class _WeightedUnpermute(torch.autograd.Function):
    """Kernel forward of ``halo.kernels.moe_permute.MoEWeightedUnpermute`` with its own backward: ``forward`` saves
    exactly what the reference saves (``expert_out`` only when ``weights`` needs a gradient, the one gradient that
    reads it, plus ``ctx.weight_grad``), so ``backward`` delegates to the reference's."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map, kernels):
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return _reduce_rows_fast(expert_out, inv_map, kernels, weights)

    @staticmethod
    def backward(ctx, grad_out):
        # The reference backward reads only ctx.weight_grad and ctx.saved_tensors and returns the gradients of
        # (expert_out, weights, sorted_token_idx, inv_map); kernels takes the trailing None.
        return (*_RefWeightedUnpermute.backward(ctx, grad_out), None)


def moe_gather_permute(tokens, sorted_token_idx, inv_map, kernels=None):
    """``tokens[sorted_token_idx]`` and its gather-reduce backward; the reference function when ``kernels`` (from
    :func:`build_kernels`) does not cover this geometry, dtype or device."""
    needed = ("gather_fwd", "reduce", "reduce_nosentinel")
    if not _usable(kernels, tokens, sorted_token_idx, inv_map, needed):
        return _RefGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    return _GatherPermute.apply(tokens, sorted_token_idx, inv_map, kernels)


def moe_weighted_unpermute(expert_out, weights, sorted_token_idx, inv_map, kernels=None):
    """``out[r] = sum_k w[j] * expert_out[j]`` over ``j = inv_map[r, k]``, with both gradients; the reference
    function when ``kernels`` does not cover this geometry, dtype or device."""
    needed = ("reduce_weighted", "reduce_weighted_nosentinel")
    if not _usable(kernels, expert_out, sorted_token_idx, inv_map, needed, weights):
        return _RefWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    return _WeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map, kernels)
