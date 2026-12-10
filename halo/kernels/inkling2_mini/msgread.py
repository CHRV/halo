"""Reads Inkling-2-Mini messages (MessageAttentionResidual, 4 queries per looped layer) with AttnRes's Triton kernels
(halo.kernels.inkling2_mini.attnres): same computation, queries of the requested looped layer, output [.., 4, H]
fp32 with no unbind."""

import torch

from halo.kernels.inkling2_mini import attnres as ar


def build(ref, ctx):
    module = ctx.case.module
    if module.query.requires_grad:
        raise ValueError("trained queries: the kernel supports frozen queries only")
    hidden = ctx.config.hidden_size
    queries = module.query.detach().float().contiguous()  # [looped layers, 4, H]
    nq, eps = queries.shape[1], module.norm.eps
    cache = {}

    def kernels(nb, part_dtype):
        key = (nb, part_dtype)
        if key not in cache:
            cache[key] = ar._kernels(nb, nq, ar._DT[part_dtype], hidden, eps)
        return cache[key]

    class _Read(torch.autograd.Function):
        @staticmethod
        def forward(c, blocks, partial, q):
            blocks, partial = blocks.contiguous(), partial.contiguous()
            fwd, _ = kernels(blocks.shape[-2], partial.dtype)
            out = torch.empty(*partial.shape[:-1], nq, hidden, dtype=torch.float32, device=partial.device)
            fwd[(partial.numel() // hidden, 1, 1)](blocks, partial, q, out)
            c.save_for_backward(blocks, partial, q)
            return out

        @staticmethod
        def backward(c, dout):
            blocks, partial, q = c.saved_tensors
            _, bwd = kernels(blocks.shape[-2], partial.dtype)
            dblocks, dpartial = torch.empty_like(blocks), torch.empty_like(partial)
            bwd[(partial.numel() // hidden, 1, 1)](blocks, partial, q, dout.contiguous(), dblocks, dpartial)
            return dblocks, dpartial, None

    def fn(block_states, partial_block_states, loop_layer_idx):
        return _Read.apply(block_states, partial_block_states, queries[loop_layer_idx])

    return fn
