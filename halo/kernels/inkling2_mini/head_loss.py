"""Inkling-2-Mini's language-model head, logit softcap and token cross entropy as one autograd function over row
chunks, so the model's full fp32 logits are never built; the backward recomputes each chunk's head output. Per chunk,
one Triton kernel reads the bf16 head output once in each direction: softcap, bf16 logits, logsumexp and target logit
forward, the logit gradient in place backward. When the caller does not need them, the forward variant skips the bf16
logits and folds their argmax into the token accuracy; asked for, they go to trainer metrics, outside the graph."""

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_mini import aot
from halo.kernels.inkling2_mini.glu import tanh

# Rows per chunk: a chunk's head output takes rows x padded vocabulary x 2 bytes.
CHUNK_ROWS = 1024
# At most this many valid rows keep their head output for the backward (see _HeadLoss).
KEEP_Z_MAX_ROWS = 4096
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
def _softcap_ce_fwd_skip(
    Z, LSE, PICKED, CORRECT, TARGET, V: tl.constexpr, VP: tl.constexpr, CAP: tl.constexpr, BLOCK: tl.constexpr
):
    """_softcap_ce_fwd without the bf16 logits: the row's argmax of s cast to bf16 (as logits.argmax(-1) reads it,
    first index winning a tie) is folded in registers over the column sweep and compared with the target."""
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BLOCK], tl.float32)
    best_val = tl.full([], float("-inf"), tl.float32)
    best_idx = tl.full([], 0, tl.int32)
    for c0 in range(0, V, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        mask = cols < V
        s = tanh(tl.load(Z + row * VP + cols, mask=mask, other=0.0).to(tl.float32) / CAP) * CAP
        acc += tl.where(mask, tl.exp(s - CAP), 0.0)
        # bf16-rounded s, as in the materialized logits; padding never wins, and the strict > below keeps the first
        # index of a tie, as argmax does.
        vals = tl.where(mask, s.to(tl.bfloat16).to(tl.float32), float("-inf"))
        block_max = tl.max(vals, axis=0)
        block_idx = tl.min(tl.where(vals == block_max, cols, V), axis=0)
        take = block_max > best_val
        best_val = tl.where(take, block_max, best_val)
        best_idx = tl.where(take, block_idx, best_idx)
    tl.store(LSE + row, CAP + tl.log(tl.sum(acc, 0)))
    target = tl.load(TARGET + row)
    tl.store(PICKED + row, tanh(tl.load(Z + row * VP + target).to(tl.float32) / CAP) * CAP)
    tl.store(CORRECT + row, (best_idx == target).to(tl.int32))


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
    """(forward, backward, forward without logits) compiled for one head and its softcap (supports(cap))."""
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
    fwd_skip = aot.compile_kernel(
        _softcap_ce_fwd_skip,
        {"Z": "*bf16", "LSE": "*fp32", "PICKED": "*fp32", "CORRECT": "*i32", "TARGET": "*i64", **constexprs},
        const,
        arch=arch,
        num_warps=WARPS,
        divisible=("Z", "LSE", "PICKED", "CORRECT", "TARGET"),
    )
    bwd = aot.compile_kernel(
        _softcap_ce_bwd,
        {"Z": "*bf16", "LSE": "*fp32", "TARGET": "*i64", "SCALE": "*fp32", **constexprs},
        const,
        arch=arch,
        num_warps=WARPS,
        divisible=("Z", "LSE", "TARGET", "SCALE"),
    )
    return fwd, bwd, fwd_skip


class _HeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight_padded, vocab, targets, divisor, kernels, skip_logits):
        ctx.kernels = kernels
        ctx.skip_logits = skip_logits
        ctx.no_valid_rows = False
        ctx.saved_z = None
        ctx.set_materialize_grads(False)  # no zero gradient for the logits or accuracy, which no loss reads
        if skip_logits:
            _, _, fwd_skip = kernels
            valid = targets != IGNORE_INDEX
            valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            if valid_idx.numel() == 0:
                ctx.no_valid_rows = True
                ctx.hidden_meta = (hidden.shape, hidden.dtype, hidden.device)
                token_accuracy = torch.zeros((), dtype=torch.float32, device=hidden.device)
                ctx.mark_non_differentiable(token_accuracy)
                return hidden.sum() * 0.0, None, token_accuracy
            hidden_v = hidden.index_select(0, valid_idx)
            targets_v = targets.index_select(0, valid_idx)
            n_valid = valid_idx.numel()
            lse = torch.empty(n_valid, dtype=torch.float32, device=hidden.device)
            picked = torch.empty(n_valid, dtype=torch.float32, device=hidden.device)
            correct = torch.empty(n_valid, dtype=torch.int32, device=hidden.device)
            keep_z = n_valid <= KEEP_Z_MAX_ROWS
            saved_z = [] if keep_z else None
            for start in range(0, n_valid, CHUNK_ROWS):
                part = slice(start, start + CHUNK_ROWS)
                z = torch.mm(hidden_v[part], weight_padded.t())
                fwd_skip[(z.shape[0], 1, 1)](z, lse[part], picked[part], correct[part], targets_v[part])
                if keep_z:
                    saved_z.append(z)
                else:
                    del z
            loss = (lse - picked).sum() / divisor
            token_accuracy = correct.float().mean()
            ctx.hidden_meta = (hidden.shape, hidden.dtype, hidden.device)
            ctx.save_for_backward(weight_padded, lse, targets_v, divisor, valid_idx, hidden_v)
            ctx.saved_z = saved_z
            ctx.mark_non_differentiable(token_accuracy)
            return loss, None, token_accuracy
        fwd, _, _ = kernels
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
        valid_count = valid.sum().float()
        correct = (logits.argmax(-1) == targets) & valid
        token_accuracy = correct.float().sum() / valid_count.clamp(min=1)
        ctx.save_for_backward(hidden, weight_padded, lse, safe, valid, divisor)
        ctx.mark_non_differentiable(logits, token_accuracy)
        return loss, logits, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss, _grad_logits, _grad_token_accuracy):
        if grad_loss is None:
            return None, None, None, None, None, None, None
        if ctx.skip_logits:
            shape, dtype, device = ctx.hidden_meta
            if ctx.no_valid_rows:
                return torch.zeros(shape, dtype=dtype, device=device), None, None, None, None, None, None
            weight_padded, lse, targets_v, divisor, valid_idx, hidden_v = ctx.saved_tensors
            _, bwd, _ = ctx.kernels
            scale = (grad_loss / divisor).expand(hidden_v.shape[0]).contiguous()
            saved_z = ctx.saved_z
            grad_v = torch.empty_like(hidden_v)
            for chunk, start in enumerate(range(0, hidden_v.shape[0], CHUNK_ROWS)):
                part = slice(start, start + CHUNK_ROWS)
                # Consume each kept z in place (freeing it right after); fall back to recomputing on a second backward.
                if saved_z is not None and saved_z[chunk] is not None:
                    dz = saved_z[chunk]
                    saved_z[chunk] = None
                else:
                    dz = torch.mm(hidden_v[part], weight_padded.t())
                bwd[(dz.shape[0], 1, 1)](dz, lse[part], targets_v[part], scale[part])
                grad_v[part] = torch.mm(dz, weight_padded)
                del dz
            grad_hidden = torch.zeros(shape, dtype=dtype, device=device)
            grad_hidden.index_copy_(0, valid_idx, grad_v)
            return grad_hidden, None, None, None, None, None, None
        hidden, weight_padded, lse, safe, valid, divisor = ctx.saved_tensors
        _, bwd, _ = ctx.kernels
        scale = ((grad_loss / divisor) * valid.float()).contiguous()
        grad_hidden = torch.empty_like(hidden)
        for start in range(0, hidden.shape[0], CHUNK_ROWS):
            part = slice(start, start + CHUNK_ROWS)
            dz = torch.mm(hidden[part], weight_padded.t())
            bwd[(dz.shape[0], 1, 1)](dz, lse[part], safe[part], scale[part])
            grad_hidden[part] = torch.mm(dz, weight_padded)
            del dz
        return grad_hidden, None, None, None, None, None, None


def head_loss(kernels, hidden, weight_padded, vocab, labels, num_items_in_batch=None, skip_logits=False):
    """(loss, logits, token accuracy) for hidden [B, T, H] bf16 and labels [B, T], the loss of transformers'
    ForCausalLMLoss: next-token targets, IGNORE_INDEX skipped, summed over num_items_in_batch when given, else
    averaged over the counted tokens. With skip_logits the bf16 logits [B, T, V] are not built (None instead) and
    the accuracy is the valid rows' argmax match; without it they are built and returned. weight_padded [Vp, H]
    holds the frozen head in its first vocab rows; kernels comes from build_kernels for that head and its softcap."""
    batch, length, width = hidden.shape
    targets = torch.nn.functional.pad(labels, (0, 1), value=IGNORE_INDEX)[..., 1:].reshape(-1)
    if num_items_in_batch is None:
        divisor = (targets != IGNORE_INDEX).sum().float()
    else:
        divisor = torch.as_tensor(num_items_in_batch, device=hidden.device).float()
    loss, logits, token_accuracy = _HeadLoss.apply(
        hidden.reshape(-1, width).contiguous(), weight_padded, vocab, targets, divisor, kernels, skip_logits
    )
    if skip_logits:
        return loss, None, token_accuracy
    return loss, logits.view(batch, length, vocab), token_accuracy
