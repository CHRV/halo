"""PEFT lora.Linear layer with bf16 adapters (frozen bf16 base, scaling alpha / r), on Unsloth's matmul_lora
"lora_first" plan: cuBLAS GEMMs only, so any shape and rank. Forward: xa = x A^T; y = s xa B^T (addmm beta 0); y +=
x W^T (addmm beta 1, the base accumulates in the same buffer). Backward: dxa = s dy B; dB = s dy^T xa; dA = dxa^T x;
dx = dxa A (beta 0) then dx += dy W. Only x and xa are kept. PEFT rounds s * bf16(xa B^T) and then the sum; here the
sum is rounded once (fp32 epilogue)."""

import torch


def build(ref, ctx):
    lin = ctx.case.module
    w = lin.base_layer.weight
    a_p, b_p = lin.lora_A["default"].weight, lin.lora_B["default"].weight
    if w.requires_grad or {w.dtype, a_p.dtype, b_p.dtype} != {torch.bfloat16}:
        raise ValueError("the plan supports a frozen base and bf16 adapters only")
    out_f, in_f = w.shape

    class _Lora(torch.autograd.Function):
        @staticmethod
        def forward(c, x, a, b):
            s = float(lin.scaling["default"])
            wd = lin.base_layer.weight.detach()
            x2 = x.reshape(-1, in_f)
            xa = torch.mm(x2, a.t())  # [T, r]
            y = torch.empty(x2.shape[0], out_f, dtype=x.dtype, device=x.device)
            y.addmm_(xa, b.t(), beta=0, alpha=s)
            y.addmm_(x2, wd.t())
            c.save_for_backward(x2, xa, a, b)
            c.shape, c.s = x.shape, s
            return y.view(*x.shape[:-1], out_f)

        @staticmethod
        def backward(c, dy):
            x2, xa, a, b = c.saved_tensors
            s = c.s
            wd = lin.base_layer.weight.detach()
            dy2 = dy.reshape(-1, out_f)
            dxa = torch.empty(dy2.shape[0], a.shape[0], dtype=dy.dtype, device=dy.device)
            dxa.addmm_(dy2, b, beta=0, alpha=s)  # [T, r]
            db = torch.empty_like(b)
            db.addmm_(dy2.t(), xa, beta=0, alpha=s)  # [OUT, r]
            da = torch.mm(dxa.t(), x2)  # [r, IN]
            dx = torch.empty(dy2.shape[0], in_f, dtype=dy.dtype, device=dy.device)
            dx.addmm_(dxa, a, beta=0)
            dx.addmm_(dy2, wd)
            return dx.view(c.shape), da, db

    def fn(x):
        return _Lora.apply(x, lin.lora_A["default"].weight, lin.lora_B["default"].weight)

    return fn
