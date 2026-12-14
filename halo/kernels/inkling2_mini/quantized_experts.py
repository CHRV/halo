"""Grouped GEMMs of Inkling-2-Mini's frozen experts straight from their release formats (NVFP4, MXFP8) on SM90: quack's
W4A16 mainloop decodes the packed weights in registers into the WGMMA A operand, one expert per batch over a varlen token
dimension, and the input gradient runs on a repack of W^T. NVFP4's per-expert global scale multiplies the fp32
accumulator in the epilogue."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import quack.gemm_sm90 as quack_gemm_sm90
import torch
from cutlass import BFloat16, Float32, Int32, const_expr
from quack import copy_utils
from quack.blockscaled import nvfp4_utils as U
from quack.gemm_default_epi import GemmDefaultSm90
from quack.operand_transform import formats as FM
from quack.operand_transform.transform import TransformAOperand, TransformAW4
from quack.tile_scheduler import (
    PersistenceMode,
    TileSchedulerOptions,
    VarlenMTileScheduler,
    VarlenMTileSchedulerArguments,
    WorkTileInfo,
)
from quack.varlen_utils import VarlenArguments, VarlenManager

TILE_M = 128
# Mean rows per expert above which the wide token tile wins (measured on H100, bit-identical): at or below
# 160 rows/expert tile_n=128 beats 192 by 16-19%; above it tile_n=192 beats 128 and 256 by 3-11%.
WIDE_TILE_MEAN_ROWS = 160
TILE_N_NARROW = 128
TILE_N_WIDE = 192


class Nvfp4Transposed(FM.DecodeFormat):
    """W^T of an NVFP4 bank: e2m1 codes repacked as usual, one e4m3 scale per (m16 block, k). A thread's two rows lie in
    its warp's m16 block, so k16 block b needs the scale pairs of its k columns (2q, 2q + 1) and (2q + 8, 2q + 9): one
    strip word per block. Exact like nvfp4 (e2m1 x e4m3 fits bf16)."""

    name = "nvfp4_transposed"
    sf_words = 2  # strip bytes per m64 block per k-tile: 16 (warp, k quad) slots x 4 words = 256 = 128 * 2

    def make_consts(self):
        return U.make_decode_luts()

    @cute.jit
    def decode_k16(self, xw, sfw, b, consts):
        r0, r1, r2, r3 = U.decode_e2m1x8_to_bf16x8(xw[b], consts)
        pa = U._e4m3x2_to_bf16x2(sfw[b], False)
        pb = U._e4m3x2_to_bf16x2(sfw[b], True)
        return U.mul_bf16x2(r0, pa), U.mul_bf16x2(r1, pa), U.mul_bf16x2(r2, pb), U.mul_bf16x2(r3, pb)


class Mxfp8Transposed(FM.DecodeFormat):
    """W^T of an MXFP8 bank: e4m3 bytes repacked as usual, one e8m0 scale per (m32 block, k), on Nvfp4Transposed's strip
    geometry (a warp's m16 block lies in one m32 block). Exact like mxfp8 (e4m3 x 2^e fits bf16)."""

    name = "mxfp8_transposed"
    w8 = True
    sf_words = 2

    @cute.jit
    def decode_k16(self, xw, sfw, b, consts):
        ra, rb = U.decode_e4m3x4_to_bf16x4(xw[2 * b])
        rc, rd = U.decode_e4m3x4_to_bf16x4(xw[2 * b + 1])
        pa = U.sf_e8m0_pair_to_bf16x2(sfw[b], 0)
        pb = U.sf_e8m0_pair_to_bf16x2(sfw[b], 2)
        return U.mul_bf16x2(ra, pa), U.mul_bf16x2(rb, pa), U.mul_bf16x2(rc, pb), U.mul_bf16x2(rd, pb)


_FORMATS = {"nvfp4": (FM.Nvfp4, Nvfp4Transposed, 16), "mxfp8": (FM.Mxfp8, Mxfp8Transposed, 32)}


class TransformAW4Transposed(TransformAW4):
    """TransformAW4 over a transposed format's strip: slot (warp, k quad) instead of (warp, row pair), one word per k16
    block."""

    @cute.jit
    def make_copy_block(self, tiled_mma, sA, tCrA, tidx, warp_group_idx, sAux=None, mAux=None):
        gemm = self.gemm
        tm64 = gemm.cta_tile_shape_mnk[0] // 64
        nw = self._nw
        kb = const_expr(self.tile_k // 16)
        sA_i32 = cute.make_tensor(
            cute.recast_ptr(sA.iterator, dtype=Int32),
            cute.make_ordered_layout((nw, 128, tm64, gemm.ab_stage), order=(0, 1, 2, 3)),
        )
        sAux_i32 = cute.recast_tensor(sAux, Int32)
        t128 = tidx % 128
        atom_m, wg = gemm.atom_layout_mnk[0], warp_group_idx
        slot = (t128 // 32) * 4 + t128 % 4
        consts = self.fmt.make_consts()
        frag_i32 = cute.recast_tensor(tCrA, Int32)
        mma_m = const_expr(cute.size(tCrA.shape[1]))
        xw = cute.make_rmem_tensor((nw, mma_m), Int32)
        sfw = cute.make_rmem_tensor((kb, mma_m), Int32)

        def copy_block(stage_idx, b, k_tile=None):
            if const_expr(b == 0):
                for m in cutlass.range_constexpr(mma_m):
                    m64 = m * atom_m + wg
                    cute.autovec_copy(sA_i32[None, t128, m64, stage_idx], xw[None, m])
                    for w in cutlass.range_constexpr(kb):
                        sfw[w, m] = sAux_i32[kb * slot + w, m64, stage_idx]
            self._decode_block(xw, sfw, frag_i32, b, mma_m, consts)

        return copy_block


class VarlenNManager(VarlenManager):
    """A per-batch A (one expert's packed weights) against B and D flattened along kernel N (the tokens routed to the
    experts, in expert order): the (E + 1,) row prefix rides VarlenArguments' cu_tiles_m slot, which no epilogue op of
    these GEMMs reads."""

    @staticmethod
    @cute.jit
    def create(params, len_m_static, len_k_static, len_n_static, *, loc=None, ip=None):
        return VarlenNManager(params, len_m_static=len_m_static, len_k_static=len_k_static, len_n_static=len_n_static)

    def offset_batch_B(self, mB_nkl, batch_idx):
        # rows past the batch's end belong to the next batch: loaded, but their outputs are never stored
        return cute.domain_offset((self.params.cu_tiles_m[batch_idx], None), mB_nkl)

    def offset_batch_epi(self, mD_mnl, batch_idx):
        offset = self.params.cu_tiles_m[batch_idx]
        length = self.params.cu_tiles_m[batch_idx + 1] - offset
        return copy_utils.offset_ragged_tensor(
            mD_mnl, offset, length, ragged_dim=1, ptr_shift=const_expr(cute.rank(mD_mnl) == 3)
        )


class VarlenNTileScheduler(VarlenMTileScheduler):
    """VarlenMTileScheduler over the varlen kernel N: built with the tile shape (tile_N, tile_M) and the fixed M tile
    count as its 'N', it hands out its coordinates swapped back to kernel order."""

    @staticmethod
    def to_underlying_arguments(args, *, loc=None, ip=None):
        return VarlenMTileScheduler.Params.create(args, loc=loc, ip=ip)

    @cute.jit
    def _delinearize_work_idx(self, work_idx, bidz=None, is_valid_=None, *, block_zero_only=False, loc=None, ip=None):
        info = VarlenMTileScheduler._delinearize_work_idx(
            self, work_idx, bidz, is_valid_, block_zero_only=block_zero_only, loc=loc, ip=ip
        )
        pid_varlen, pid_fixed, split_idx, batch_idx = info.tile_idx
        return WorkTileInfo((pid_fixed, pid_varlen, split_idx, batch_idx), info.is_valid_tile)


class GroupedW4GemmSm90(GemmDefaultSm90):
    """D[:, rows of e] = dequant(A_e) @ B[rows of e]^T for every batch e, D ragged along N; an epilogue colvec
    (per batch and output row) multiplies the accumulator instead of adding to it."""

    def get_scheduler_class(self, varlen_m: bool = False):
        return VarlenNTileScheduler

    def get_scheduler_arguments(self, mA, mB, mD, scheduler_args, varlen_args, epilogue_args):
        cu_rows = varlen_args.mCuTilesM
        return VarlenMTileSchedulerArguments(
            problem_shape_ntile_mnl=(
                None,
                cute.ceil_div(cute.size(mD, mode=[0]), self.cta_tile_shape_mnk[0]),
                cu_rows.shape[0] - 1,
            ),
            total_m=cute.size(mB, mode=[0]),
            cu_seqlens_m=cu_rows,
            raster_order=scheduler_args.raster_order,
            group_size=scheduler_args.max_swizzle_size,
            tile_shape_mn=(self.cta_tile_shape_mnk[1], self.cta_tile_shape_mnk[0]),
            cluster_shape_mnk=self.cluster_shape_mnk,
            tile_count_semaphore=None,
            persistence_mode=PersistenceMode.STATIC,
        )

    def make_tma_epilogue_atoms_and_tensors(self, mD, mC, epilogue_args, varlen_m):
        tma_atom_d, tma_tensor_d = self._make_tma_epi_atoms_and_tensors(
            copy_utils.create_ragged_tensor_for_tma(mD, ragged_dim=1, ptr_shift=True),
            self.epi_smem_layout_staged,
            self.epi_tile,
            op_type="store",
        )
        return tma_atom_d, tma_tensor_d, None, None

    @cute.jit
    def epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC=None):
        scale = epi_loop_tensors.get("mColVecBroadcast")
        if const_expr(scale is not None):
            for i in cutlass.range(cute.size(tRS_rD), unroll_full=True):
                tRS_rD[i] = tRS_rD[i] * scale[i]
        return ()


@contextmanager
def _patched_varlen_manager():
    """Trace GroupedW4GemmSm90 with VarlenNManager: quack's SM90 kernel builds its varlen manager from its module's
    ``VarlenManager``; the swap only lasts the trace, so no other quack kernel sees it."""
    saved = quack_gemm_sm90.VarlenManager
    quack_gemm_sm90.VarlenManager = VarlenNManager
    try:
        yield
    finally:
        quack_gemm_sm90.VarlenManager = saved


@dataclass(frozen=True)
class PackedOperand:
    """One direction of a bank as the kernel reads it: ``blob``/``sf`` the stacked per-expert repacks (E first),
    ``scale`` the fp32 [E, M] epilogue multiplier or None, ``transposed`` whether it is W^T's repack."""

    quant_format: str
    transposed: bool
    blob: torch.Tensor
    sf: torch.Tensor
    scale: torch.Tensor | None

    @property
    def out_features(self) -> int:
        return self.blob.shape[1] * 64

    def kernel_views(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(256, words, tm64, Gt, Kt, E) and (strip bytes, tm64, Gt, Kt, E): quack's A and aux-strip layouts."""
        e, g, kt = self.blob.shape[:3]
        tm64 = TILE_M // 64
        m_a = self.blob.view(e, g // tm64, tm64, kt, -1, 256).permute(5, 4, 2, 1, 3, 0)
        m_s = self.sf.view(e, g // tm64, tm64, kt, -1).permute(4, 2, 1, 3, 0)
        return m_a, m_s


@dataclass(frozen=True)
class QuantizedExpertBank:
    """A frozen projection's experts for the forward (W) and the input gradient (W^T)."""

    forward: PackedOperand
    backward: PackedOperand


def _transposed_repack(quant_format: str, data: torch.Tensor, scales: torch.Tensor):
    """W^T's per-expert blobs [E, K/64, N/64, 128, words] and strips [E, K/64, N/64, 256]."""
    _, _, block = _FORMATS[quant_format]
    if quant_format == "nvfp4":
        e, n, kh = data.shape
        k = 2 * kh
        codes = torch.stack((data & 0xF, data >> 4), -1).view(e, n, k).transpose(1, 2)
        packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
        blob = torch.stack([U.repack_nvfp4_weight(packed[i]) for i in range(e)])
    else:
        e, n, k = data.shape
        data_t = data.view(torch.int8).transpose(1, 2).contiguous()
        blob = torch.stack([U.repack_w8a16_weight(data_t[i]) for i in range(e)])
    s_t = scales.view(torch.uint8).transpose(1, 2)  # [E, K/block, N]
    dev = data.device
    m64, kt = k // 64, n // 64
    slot, kb = torch.arange(16, device=dev), torch.arange(4, device=dev)
    m16 = 4 * torch.arange(m64, device=dev)[:, None, None, None, None] + (slot // 4)[None, None, :, None, None]
    cols = (
        64 * torch.arange(kt, device=dev)[None, :, None, None, None]
        + 16 * kb[None, None, None, :, None]
        + 2 * (slot % 4)[None, None, :, None, None]
        + torch.tensor((0, 1, 8, 9), device=dev)[None, None, None, None, :]
    )
    strips = s_t[:, m16 // (block // 16), cols].reshape(e, m64, kt, 256)
    return blob, strips


def build_quantized_expert_bank(
    quant_format: str, data: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor | None
) -> QuantizedExpertBank:
    """A bank from the release's tensors in matmul-transposed row order (W is [E, N, K]): NVFP4 codes [E, N, K/2] with
    e4m3 scales [E, N, K/16] and one fp32 global scale per expert, or MXFP8 e4m3 [E, N, K] with e8m0 scales
    [E, N, K/32]."""
    forward_format, _, _ = _FORMATS[quant_format]
    fmt = forward_format()
    e, n = data.shape[:2]
    k = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if n % TILE_M or k % TILE_M:
        raise ValueError(f"{quant_format} bank [{e}, {n}, {k}] needs N and K multiples of {TILE_M}")
    preps = [fmt.prepare(data[i].contiguous(), scales[i].contiguous()) for i in range(e)]
    blob = torch.stack([b.view(torch.uint8) for b, _ in preps])
    sf = torch.stack([s.view(torch.uint8) for _, s in preps])
    blob_t, sf_t = _transposed_repack(quant_format, data, scales)
    scale_fwd = scale_bwd = None
    if global_scale is not None:
        if global_scale.dim() != 1:
            raise ValueError(f"one global scale per expert expected, got {list(global_scale.shape)}")
        g = global_scale.float()
        scale_fwd = g[:, None].expand(e, n).contiguous()
        scale_bwd = g[:, None].expand(e, k).contiguous()
    return QuantizedExpertBank(
        PackedOperand(quant_format, False, blob, sf.view(e, n // 64, k // fmt.tile_k, -1), scale_fwd),
        PackedOperand(quant_format, True, blob_t, sf_t, scale_bwd),
    )


def _tvm(t: torch.Tensor, align: int = 16):
    return cute.runtime.from_dlpack(t, assumed_align=align, enable_tvm_ffi=True)


_compiled: dict[tuple, object] = {}


def _kernel(op: PackedOperand, m_a, m_s, act, out_t, cu, tile_n: int):
    key = (op.quant_format, op.transposed, tuple(m_a.shape), op.scale is not None, tile_n, act.device.index)
    hit = _compiled.get(key)
    if hit is not None:
        return hit
    forward_format, transposed_format, _ = _FORMATS[op.quant_format]
    fmt = transposed_format() if op.transposed else forward_format()
    transform = (
        (lambda gemm: TransformAW4Transposed(gemm, fmt)) if op.transposed else (lambda gemm: TransformAW4(gemm, fmt))
    )
    gemm = GroupedW4GemmSm90(
        Float32,
        BFloat16,
        (TILE_M, tile_n, fmt.tile_k),
        (1, 1, 1),
        pingpong=False,
        is_persistent=True,
        transform_a=transform,
    )
    sms = torch.cuda.get_device_properties(act.device).multi_processor_count
    with _patched_varlen_manager():
        fn = cute.compile(
            gemm,
            TransformAOperand(_tvm(m_a), _tvm(m_s)),
            _tvm(act).mark_layout_dynamic(leading_dim=1),
            _tvm(out_t).mark_layout_dynamic(leading_dim=0),
            None,
            GemmDefaultSm90.EpilogueArguments(mColVecBroadcast=_tvm(op.scale) if op.scale is not None else None),
            TileSchedulerOptions(max_active_clusters=Int32(sms)),
            VarlenArguments(mCuTilesM=_tvm(cu, 4)),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    _compiled[key] = (fn, sms)
    return fn, sms


def grouped_w4_gemm(x: torch.Tensor, cu: torch.Tensor, op: PackedOperand) -> torch.Tensor:
    """[R, K] bf16 rows sorted by expert, cu [E + 1] int32 row prefix -> [R, M] bf16 = rows @ dequant(op)^T per expert."""
    m_a, m_s = op.kernel_views()
    out = torch.empty(x.shape[0], op.out_features, dtype=torch.bfloat16, device=x.device)
    experts = op.blob.shape[0]
    tile_n = TILE_N_WIDE if x.shape[0] > WIDE_TILE_MEAN_ROWS * experts else TILE_N_NARROW
    fn, sms = _kernel(op, m_a, m_s, x, out.t(), cu, tile_n)
    fn(
        TransformAOperand(m_a, m_s),
        x,
        out.t(),
        None,
        GemmDefaultSm90.EpilogueArguments(mColVecBroadcast=op.scale, add_to_output=None, rounding_mode=None),
        TileSchedulerOptions(max_active_clusters=sms, raster_order=None),
        VarlenArguments(mCuTilesM=cu),
    )
    return out


class _QuantizedExpertProjection(torch.autograd.Function):
    """No weight gradient: the experts are frozen."""

    @staticmethod
    def forward(ctx, x, cu, bank):
        ctx.bank = bank
        ctx.save_for_backward(cu)
        return grouped_w4_gemm(x.contiguous(), cu, bank.forward)

    @staticmethod
    def backward(ctx, grad_out):
        (cu,) = ctx.saved_tensors
        return grouped_w4_gemm(grad_out.contiguous(), cu, ctx.bank.backward), None, None


def quantized_expert_projection(x: torch.Tensor, offs: torch.Tensor, bank: QuantizedExpertBank) -> torch.Tensor:
    """x [R, K] bf16 grouped by expert, offs [E] the int32 cumulative group ends -> [R, N] bf16."""
    cu = torch.cat([offs.new_zeros(1), offs]).to(torch.int32)
    return _QuantizedExpertProjection.apply(x.to(torch.bfloat16), cu, bank)
