"""Inkling-2-Mini's language-model head, its logit softcap and the token cross entropy as one autograd function over
row chunks: the full fp32 logits the model's forward builds (and keeps for the backward, three times over through the
softcap and the cross entropy) are never built; the backward recomputes each chunk's head output. Per chunk, one Triton
kernel reads the bf16 head output once in each direction: softcap, bf16 logits, logsumexp and target logit forward,
the logit gradient written in place backward. The softcapped logits are returned in bf16 for the trainer's metrics,
outside the graph."""

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot
from halo.kernels.inkling2_mini.glu import tanh

# Rows per chunk: a chunk's head output takes rows x padded vocabulary x 2 bytes.
CHUNK_ROWS = 1024
IGNORE_INDEX = -100
BLOCK = 2048
WARPS = 8


@triton.jit
def _softcap_ce_fwd(
    Z, LOGITS, LSE, PICKED, TARGET, V: tl.constexpr, VP: tl.constexpr, CAP: tl.constexpr, BLOCK: tl.constexpr
):
    """One row per program: s = cap tanh(z / cap) from the bf16 head output z [R, VP], written in bf16 [R, V];
    logsumexp(s) shifted by cap (s <= cap); s at the row's target."""
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BLOCK], tl.float32)
    for c0 in range(0, V, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        mask = cols < V
        s = tanh(tl.load(Z + row * VP + cols, mask=mask, other=0.0).to(tl.float32) / CAP) * CAP
        tl.store(LOGITS + row * V + cols, s.to(tl.bfloat16), mask=mask)
        acc += tl.where(mask, tl.exp(s - CAP), 0.0)
    tl.store(LSE + row, CAP + tl.log(tl.sum(acc, 0)))
    target = tl.load(TARGET + row)
    tl.store(PICKED + row, tanh(tl.load(Z + row * VP + target).to(tl.float32) / CAP) * CAP)


@triton.jit
def _softcap_ce_bwd(Z, LSE, TARGET, SCALE, V: tl.constexpr, VP: tl.constexpr, CAP: tl.constexpr, BLOCK: tl.constexpr):
    """In place on the recomputed bf16 head output z [R, VP]: dz = scale (softmax(s) - onehot(target)) (1 - t^2), t =
    tanh(z / cap), 0 in the padding columns."""
    row = tl.program_id(0).to(tl.int64)
    lse = tl.load(LSE + row)
    target = tl.load(TARGET + row)
    scale = tl.load(SCALE + row)
    for c0 in range(0, VP, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        mask = cols < V
        t = tanh(tl.load(Z + row * VP + cols, mask=mask, other=0.0).to(tl.float32) / CAP)
        p = tl.exp(t * CAP - lse) - (cols == target).to(tl.float32)
        dz = tl.where(mask, p * scale * (1.0 - t * t), 0.0)
        tl.store(Z + row * VP + cols, dz.to(tl.bfloat16), mask=cols < VP)


def supports(cap):
    """The logsumexp is shifted by the cap (every softcapped logit is <= cap): exp(-2 cap) must stay a normal fp32."""
    return cap is not None and 0 < cap <= 40


def build_kernels(vocab, padded_vocab, cap, arch=None):
    """(forward, backward) compiled for one head and its softcap (supports(cap))."""
    const = {"V": vocab, "VP": padded_vocab, "CAP": float(cap), "BLOCK": BLOCK}
    constexprs = dict.fromkeys(const, "constexpr")
    fwd = aot.compile_kernel(
        _softcap_ce_fwd,
        {"Z": "*bf16", "LOGITS": "*bf16", "LSE": "*fp32", "PICKED": "*fp32", "TARGET": "*i64", **constexprs},
        const,
        arch=arch,
        num_warps=WARPS,
        divisible=("Z", "LOGITS", "LSE", "PICKED", "TARGET"),
    )
    bwd = aot.compile_kernel(
        _softcap_ce_bwd,
        {"Z": "*bf16", "LSE": "*fp32", "TARGET": "*i64", "SCALE": "*fp32", **constexprs},
        const,
        arch=arch,
        num_warps=WARPS,
        divisible=("Z", "LSE", "TARGET", "SCALE"),
    )
    return fwd, bwd


class _HeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight_padded, vocab, targets, divisor, kernels):
        fwd, _ = kernels
        rows = hidden.shape[0]
        logits = torch.empty(rows, vocab, dtype=torch.bfloat16, device=hidden.device)
        lse = torch.empty(rows, dtype=torch.float32, device=hidden.device)
        picked = torch.empty(rows, dtype=torch.float32, device=hidden.device)
        valid = targets != IGNORE_INDEX
        safe = torch.where(valid, targets, 0)
        for start in range(0, rows, CHUNK_ROWS):
            part = slice(start, start + CHUNK_ROWS)
            z = torch.mm(hidden[part], weight_padded.t())
            fwd[(z.shape[0], 1, 1)](z, logits[part], lse[part], picked[part], safe[part])
            del z
        loss = torch.where(valid, lse - picked, 0.0).sum() / divisor
        ctx.save_for_backward(hidden, weight_padded, lse, safe, valid, divisor)
        ctx.kernels = kernels
        ctx.mark_non_differentiable(logits)
        ctx.set_materialize_grads(False)  # no zero gradient for the logits, which no loss reads
        return loss, logits

    @staticmethod
    def backward(ctx, grad_loss, _grad_logits):
        if grad_loss is None:
            return None, None, None, None, None, None
        hidden, weight_padded, lse, safe, valid, divisor = ctx.saved_tensors
        _, bwd = ctx.kernels
        scale = ((grad_loss / divisor) * valid.float()).contiguous()
        grad_hidden = torch.empty_like(hidden)
        for start in range(0, hidden.shape[0], CHUNK_ROWS):
            part = slice(start, start + CHUNK_ROWS)
            dz = torch.mm(hidden[part], weight_padded.t())
            bwd[(dz.shape[0], 1, 1)](dz, lse[part], safe[part], scale[part])
            grad_hidden[part] = torch.mm(dz, weight_padded)
            del dz
        return grad_hidden, None, None, None, None, None


def head_loss(kernels, hidden, weight_padded, vocab, labels, num_items_in_batch=None):
    """(loss, bf16 softcapped logits [B, T, V]) for hidden [B, T, H] bf16 and labels [B, T], the loss of
    transformers' ForCausalLMLoss: next-token targets, IGNORE_INDEX skipped, summed over num_items_in_batch when given,
    else averaged over the counted tokens. weight_padded [Vp, H] holds the frozen head in its first vocab rows;
    kernels comes from build_kernels for that head and its softcap."""
    batch, length, width = hidden.shape
    targets = torch.nn.functional.pad(labels, (0, 1), value=IGNORE_INDEX)[..., 1:].reshape(-1)
    if num_items_in_batch is None:
        divisor = (targets != IGNORE_INDEX).sum().float()
    else:
        divisor = torch.as_tensor(num_items_in_batch, device=hidden.device).float()
    loss, logits = _HeadLoss.apply(
        hidden.reshape(-1, width).contiguous(), weight_padded, vocab, targets, divisor, kernels
    )
    return loss, logits.view(batch, length, vocab)
