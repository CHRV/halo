"""Inkling-2-Mini message gate ((1 - forget) * h + message_gate * m, Halo patch _message_gate_forward) on Inductor's
plan: projections on cuBLAS, the rest fused in Triton. Forward: a per-row kernel (norms, cat, bf16), down GEMM 2H->R,
ONE GEMM R->2H on [Wf ; Wg], a 2D kernel for tanh + combination. Backward: a 2D kernel (gate gradients, [dpf | dpg]
bf16), ONE GEMM [dpf | dpg] @ [Wf ; Wg] (both gates summed in the reduction), GEMM dz @ Wd, a per-row kernel (norm
backwards and direct terms). Kept: z (bf16, rank R), rstd; m read by its row stride (not copied)."""

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot
from halo.kernels.inkling2_mini.glu import tanh

BR, BC = 8, 128  # tile of the 2D kernels [rows, columns]; H (2304) is a multiple of BC


@triton.jit
def _norm_cat(h, m, cat, rstd, sm, H: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    """One row: cat[t] = [h * rstd_h, m * rstd_m] in bf16, rstd[t] = (rstd_h, rstd_m)."""
    t = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK)
    km = k < H
    x = tl.load(h + t * H + k, mask=km, other=0.0)
    y = tl.load(m + t * sm + k, mask=km, other=0.0)
    rs_h = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / H + EPS)
    rs_m = 1.0 / tl.sqrt(tl.sum(y * y, axis=0) / H + EPS)
    tl.store(cat + t * (2 * H) + k, (x * rs_h).to(tl.bfloat16), mask=km)
    tl.store(cat + t * (2 * H) + H + k, (y * rs_m).to(tl.bfloat16), mask=km)
    tl.store(rstd + 2 * t, rs_h)
    tl.store(rstd + 2 * t + 1, rs_m)


@triton.jit
def _combine(h, m, p, out, n_rows, sm, H: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = (rows < n_rows)[:, None]
    r = rows.to(tl.int64)[:, None]
    f = tanh(tl.load(p + r * (2 * H) + cols[None, :], mask=mask, other=0.0).to(tl.float32))
    g = tanh(tl.load(p + r * (2 * H) + H + cols[None, :], mask=mask, other=0.0).to(tl.float32))
    x = tl.load(h + r * H + cols[None, :], mask=mask, other=0.0)
    y = tl.load(m + r * sm + cols[None, :], mask=mask, other=0.0)
    tl.store(out + r * H + cols[None, :], (1.0 - f) * x + g * y, mask=mask)


@triton.jit
def _gate_bwd(h, m, p, dout, dp, n_rows, sm, H: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    """dp = [dpf | dpg] in bf16: gradients of the projections before tanh."""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = (rows < n_rows)[:, None]
    r = rows.to(tl.int64)[:, None]
    f = tanh(tl.load(p + r * (2 * H) + cols[None, :], mask=mask, other=0.0).to(tl.float32))
    g = tanh(tl.load(p + r * (2 * H) + H + cols[None, :], mask=mask, other=0.0).to(tl.float32))
    d = tl.load(dout + r * H + cols[None, :], mask=mask, other=0.0)
    x = tl.load(h + r * H + cols[None, :], mask=mask, other=0.0)
    y = tl.load(m + r * sm + cols[None, :], mask=mask, other=0.0)
    tl.store(dp + r * (2 * H) + cols[None, :], (-d * x * (1.0 - f * f)).to(tl.bfloat16), mask=mask)
    tl.store(dp + r * (2 * H) + H + cols[None, :], (d * y * (1.0 - g * g)).to(tl.bfloat16), mask=mask)


@triton.jit
def _norm_bwd(h, m, p, rstd, dcat, dout, dh, dm, sm, H: tl.constexpr, BLOCK: tl.constexpr):
    """One row: backward of both norms (dcat = gradient of [n_h, n_m]) plus the direct terms of the combination."""
    t = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK)
    km = k < H
    rs_h = tl.load(rstd + 2 * t)
    rs_m = tl.load(rstd + 2 * t + 1)
    x = tl.load(h + t * H + k, mask=km, other=0.0)
    y = tl.load(m + t * sm + k, mask=km, other=0.0)
    dn_h = tl.load(dcat + t * (2 * H) + k, mask=km, other=0.0).to(tl.float32)
    dn_m = tl.load(dcat + t * (2 * H) + H + k, mask=km, other=0.0).to(tl.float32)
    nh, nm = x * rs_h, y * rs_m
    c_h = tl.sum(nh * dn_h, axis=0) / H
    c_m = tl.sum(nm * dn_m, axis=0) / H
    d = tl.load(dout + t * H + k, mask=km, other=0.0)
    f = tanh(tl.load(p + t * (2 * H) + k, mask=km, other=0.0).to(tl.float32))
    g = tanh(tl.load(p + t * (2 * H) + H + k, mask=km, other=0.0).to(tl.float32))
    tl.store(dh + t * H + k, d * (1.0 - f) + rs_h * (dn_h - nh * c_h), mask=km)
    tl.store(dm + t * H + k, d * g + rs_m * (dn_m - nm * c_m), mask=km)


def _kernels(cfg, arch=None):
    hidden = cfg.hidden_size
    block = triton.next_power_of_2(hidden)
    eps = float(cfg.rms_norm_eps)

    def compile_(fn, sig, const, warps):
        return aot.compile_kernel(fn, {**sig, **dict.fromkeys(const, "constexpr")}, const, arch=arch, num_warps=warps)

    f32, b16 = "*fp32", "*bf16"
    return (
        compile_(
            _norm_cat,
            {"h": f32, "m": f32, "cat": b16, "rstd": f32, "sm": "i32"},
            {"H": hidden, "EPS": eps, "BLOCK": block},
            8,
        ),
        compile_(
            _combine,
            {"h": f32, "m": f32, "p": b16, "out": f32, "n_rows": "i32", "sm": "i32"},
            {"H": hidden, "BR": BR, "BC": BC},
            4,
        ),
        compile_(
            _gate_bwd,
            {"h": f32, "m": f32, "p": b16, "dout": f32, "dp": b16, "n_rows": "i32", "sm": "i32"},
            {"H": hidden, "BR": BR, "BC": BC},
            4,
        ),
        compile_(
            _norm_bwd,
            {"h": f32, "m": f32, "p": b16, "rstd": f32, "dcat": b16, "dout": f32, "dh": f32, "dm": f32, "sm": "i32"},
            {"H": hidden, "BLOCK": block},
            8,
        ),
    )


def build(ref, ctx):
    module, cfg = ctx.case.module, ctx.config
    weights = [module.down_proj.weight, module.forget_gate_proj.weight, module.message_gate_proj.weight]
    if any(w.requires_grad or w.dtype != torch.bfloat16 for w in weights):
        raise ValueError("the kernels support frozen bf16 projections only")
    hidden = cfg.hidden_size
    if hidden % BC:
        raise ValueError(f"hidden_size {hidden} is not a multiple of BC={BC}")
    wd = module.down_proj.weight.detach().contiguous()  # [R, 2H]
    wfg = torch.cat([module.forget_gate_proj.weight, module.message_gate_proj.weight]).detach().contiguous()  # [2H, R]
    k_norm, k_comb, k_gbwd, k_nbwd = _kernels(cfg)

    class _MessageGate(torch.autograd.Function):
        @staticmethod
        def forward(c, h, m):
            if h.dtype != torch.float32 or m.dtype != torch.float32:
                raise ValueError("the kernels support fp32 states only")
            h, m_shape = h.contiguous(), m.shape
            m = m.reshape(-1, hidden)  # a view of the stacked messages keeps its row stride instead of a copy
            if m.stride(1) != 1:
                m = m.contiguous()
            rows = h.numel() // hidden
            cat = torch.empty(rows, 2 * hidden, dtype=torch.bfloat16, device=h.device)
            rstd = torch.empty(rows, 2, dtype=torch.float32, device=h.device)
            k_norm[(rows, 1, 1)](h, m, cat, rstd, m.stride(0))
            z = torch.mm(cat, wd.t())  # [rows, R] bf16
            p = torch.mm(z, wfg.t())  # [rows, 2H] bf16: forget | message, before tanh
            out = torch.empty_like(h)
            k_comb[(triton.cdiv(rows, BR), hidden // BC, 1)](h, m, p, out, rows, m.stride(0))
            c.save_for_backward(h, m, z, rstd)
            c.m_shape = m_shape
            return out

        @staticmethod
        def backward(c, dout):
            h, m, z, rstd = c.saved_tensors
            dout = dout.contiguous()
            rows = h.numel() // hidden
            p = torch.mm(z, wfg.t())
            dp = torch.empty_like(p)
            k_gbwd[(triton.cdiv(rows, BR), hidden // BC, 1)](h, m, p, dout, dp, rows, m.stride(0))
            dcat = torch.mm(torch.mm(dp, wfg), wd)  # dz = dp @ [Wf ; Wg], then dz @ Wd: [rows, 2H] bf16
            dh = torch.empty_like(h)
            dm = torch.empty(c.m_shape, dtype=m.dtype, device=m.device)
            k_nbwd[(rows, 1, 1)](h, m, p, rstd, dcat, dout, dh, dm, m.stride(0))
            return dh, dm

    return _MessageGate.apply
