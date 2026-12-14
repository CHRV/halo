"""Inkling-2-Mini's Triton kernels, installed on a loaded model's leaf modules: the softcapped SwiGLU, the attention
residuals, message gates, l2 clips, convolutions, LoRA linears, RMSNorms, router logits, MoE permutes, padded head
and one fused forward per attention module; behind HALO_INKLING2_MINI_QUANTIZED_EXPERTS, expert GEMMs that read the
release's NVFP4/MXFP8 experts instead of their bf16 copies. A call outside the case a kernel covers runs the module's
own forward and warns once."""

from __future__ import annotations

import inspect
import logging
import os
import re
import types
from collections import Counter
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import constants as hub_constants
from huggingface_hub import snapshot_download
from peft.tuners.lora.layer import Linear as LoraLinear
from safetensors import safe_open
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopCausalLMOutputWithPast

from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.env import env_flag
from halo.kernels.inkling2_mini import (
    attention,
    attention_projections,
    attnres,
    dynconv,
    glu,
    head_loss,
    l2clip,
    lora_bf16x3,
    lora_cublas,
    moe_permute,
    msggate,
    msgread,
    quantized_experts,
    rmsnorm,
    router_split,
    sheared_bias,
    shortconv,
)
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.log import warn_once
from halo.models.families.inkling2 import layer_crossing_taps
from halo.models.introspection.unwrapping import unwrap_framework_wrappers

logger = logging.getLogger(__name__)

# The attention kernels tile the sequence by this many rows; a shorter or ragged row is zero-padded at its end.
_ROW_TILE = 128
_ATTENTION_CLASSES = ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention")
_L2_CLIP_CLASSES = ("Inkling2LoopScaledL2Clip", "Inkling2LoopLogScaledL2Clip", "Inkling2LoopL2Clip")
_PLAIN_POSITIONS_ATTR = "_inkling2_mini_plain_positions"
# The decoder norms whose fp32 output every decoder layer class casts to its own (bf16) dtype right away: their kernel
# writes bf16 directly, so the cast and its backward vanish.
_NORMS_CAST_BY_LAYER = (
    "input_layernorm",
    "q_input_layernorm",
    "k_input_layernorm",
    "v_input_layernorm",
    "post_attention_layernorm",
)

# The release's packed experts of decoder layer N, per bf16 parameter of the EP layer.
_RELEASE_EXPERT_KEY = "model.llm.layers.{layer}.mlp.experts.{root}"
_RELEASE_EXPERT_ROOTS = {"gate_up_proj": "w13", "down_proj": "w2"}
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

_warned_fallbacks: set[str] = set()

Undo = Callable[[], None]


def _find_text_config(model: nn.Module):
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None and type(config).__name__ == "Inkling2LoopTextConfig":
            return config
    return None


def supports_inkling2_mini_kernels(model: nn.Module) -> bool:
    """Whether ``model`` is an Inkling-2-Mini on a Hopper GPU, the hardware the kernels are validated on."""
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 9
        and _find_text_config(model) is not None
    )


def _context(module: nn.Module, config) -> types.SimpleNamespace:
    """What each kernel module's build reads: the module it replaces and the text config."""
    return types.SimpleNamespace(case=types.SimpleNamespace(module=module), config=config)


def _set_forward(module: nn.Module, name: str, fn, undo: list[Undo]) -> None:
    """Binds ``fn`` on the instance; the undo restores what the instance held, since Halo sometimes binds its own."""
    had, previous = name in module.__dict__, module.__dict__.get(name)
    module.__dict__[name] = fn
    undo.append(lambda: module.__dict__.__setitem__(name, previous) if had else module.__dict__.pop(name, None))


def _fall_back(unit: str, reason: str) -> None:
    warn_once(
        logger,
        _warned_fallbacks,
        f"{unit}:{reason}",
        f"Inkling-2-Mini kernel '{unit}' ran the module's own forward: {reason}. Set HALO_INKLING2_MINI_KERNELS=0 to "
        "run every module's own forward.",
    )


def _plain_positions(position_ids: torch.Tensor, length: int) -> bool:
    """Whether every row of ``position_ids`` is ``0..length-1`` (no packed documents). One host sync per tensor,
    remembered on it, since one tensor serves every layer of a step."""
    plain = getattr(position_ids, _PLAIN_POSITIONS_ATTR, None)
    if plain is None:
        expected = torch.arange(length, device=position_ids.device, dtype=position_ids.dtype)
        plain = bool(torch.equal(position_ids, expected.expand_as(position_ids)))
        setattr(position_ids, _PLAIN_POSITIONS_ATTR, plain)
    return plain


def _install_glu(module, config, undo) -> None:
    fn, own = glu.build(None, _context(module, config)), module._glu_combine_packed

    def glu_combine_packed(gate_up):
        if gate_up.dtype != torch.bfloat16 or gate_up.dim() != 2:
            _fall_back("glu", f"gate_up {gate_up.dtype} with {gate_up.dim()} dims")
            return own(gate_up)
        return fn(gate_up)

    _set_forward(module, "_glu_combine_packed", glu_combine_packed, undo)


def _install_rmsnorm(module, config, undo, out_dtype=None) -> None:
    fn = rmsnorm.build(module.forward, _context(module, config), out_dtype=out_dtype)
    _set_forward(module, "forward", fn, undo)


def _install_unweighted_rmsnorm(module, config, undo) -> None:
    _set_forward(module, "forward", rmsnorm.build_unweighted(module.forward, _context(module, config)), undo)


def _install_attention_residual(module, config, undo) -> None:
    fn, own = attnres.build(None, _context(module, config)), module.forward

    def forward(block_states, partial_block_states):
        if block_states.dtype != torch.bfloat16 or partial_block_states.dtype not in (torch.bfloat16, torch.float32):
            _fall_back("attnres", f"blocks {block_states.dtype}, partial {partial_block_states.dtype}")
            return own(block_states, partial_block_states)
        return fn(block_states, partial_block_states)

    _set_forward(module, "forward", forward, undo)


def _install_message_read(module, config, undo) -> None:
    fn, own = msgread.build(None, _context(module, config)), module.forward

    def forward(block_states, partial_block_states, loop_layer_idx):
        if block_states.dtype != torch.bfloat16 or partial_block_states.dtype not in (torch.bfloat16, torch.float32):
            _fall_back("msgread", f"blocks {block_states.dtype}, partial {partial_block_states.dtype}")
            return own(block_states, partial_block_states, loop_layer_idx)
        return fn(block_states, partial_block_states, loop_layer_idx)

    _set_forward(module, "forward", forward, undo)


def _install_message_gate(module, config, undo) -> None:
    fn, own = msggate.build(None, _context(module, config)), module.forward

    def forward(hidden_states, message):
        if hidden_states.dtype != torch.float32 or message.dtype != torch.float32:
            _fall_back("msggate", f"hidden {hidden_states.dtype}, message {message.dtype}")
            return own(hidden_states, message)
        return fn(hidden_states, message)

    _set_forward(module, "forward", forward, undo)


def _install_l2_clip(module, config, undo) -> None:
    fn, own = l2clip.build(None, _context(module, config)), module.forward
    log_scaled = type(module).__name__.startswith("Inkling2LoopLog")

    def forward(hidden_states, position_ids=None):
        if hidden_states.dtype != torch.bfloat16 or hidden_states.dim() != 4 or (log_scaled and position_ids is None):
            _fall_back("l2clip", f"input {hidden_states.dtype} with {hidden_states.dim()} dims")
            return own(hidden_states, position_ids) if position_ids is not None else own(hidden_states)
        return fn(hidden_states, position_ids)

    _set_forward(module, "forward", forward, undo)


def _install_convolution(module, config, undo) -> None:
    dynamic = "Dynamic" in type(module).__name__
    fn = (dynconv if dynamic else shortconv).build(None, _context(module, config))
    own = module.forward

    def forward(hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if (
            cache is not None
            or conv_mask is not None
            or kwargs.get("seq_idx") is not None
            or hidden_states.dtype != torch.bfloat16
            or layer_crossing_taps(module, hidden_states)
        ):
            _fall_back("dynconv" if dynamic else "shortconv", "cache, mask, packed documents or a non-bf16 input")
            return own(
                hidden_states, dynamic_input, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
            )
        return fn(hidden_states, dynamic_input)

    _set_forward(module, "forward", forward, undo)


def _install_lora(module, config, undo) -> bool:
    """bf16 adapters take the cuBLAS plan, fp32 adapters the bf16x3 Triton kernels; False when neither covers them."""
    try:
        try:
            fn = lora_cublas.build(None, _context(module, config))
        except ValueError:
            fn = lora_bf16x3.build(None, _context(module, config))
    except ValueError as exc:
        _fall_back("lora", str(exc))
        return False
    own = module.forward

    def forward(x, *args, **kwargs):
        if (
            args
            or kwargs
            or module.disable_adapters
            or module.merged
            or list(module.active_adapters) != ["default"]
            or x.dtype != torch.bfloat16
            or not isinstance(module.lora_dropout["default"], nn.Identity)
        ):
            _fall_back("lora", "extra arguments, merged or several adapters, dropout or a non-bf16 input")
            return own(x, *args, **kwargs)
        return fn(x)

    _set_forward(module, "forward", forward, undo)
    return True


def _split_bf16(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 ``x`` as ``(hi, lo)`` bf16 with ``x ≈ hi + lo`` to 2^-16."""
    hi = x.to(torch.bfloat16)
    return hi, (x - hi.float()).to(torch.bfloat16)


def _router_pairs(weight_parts: int) -> list[tuple[int, int]]:
    """The (gradient part, weight part) products the router's backward sums: the gradient in three parts, the weight
    in ``weight_parts``, products under 2^-24 left out."""
    return [(i, j) for j in range(weight_parts) for i in range(3) if i + j <= 2]


class _RouterLogits(torch.autograd.Function):
    """fp32 ``logits = x Wᵀ`` on tensor cores: W in bf16 parts (``W_hi``, plus ``W_lo`` when W is not already bf16),
    a bf16 ``x`` as is and an fp32 one split in two (the lo·lo product left out). The backward runs ``dx = dl W`` as
    one GEMM over the parts laid end to end along K. The weight is frozen."""

    @staticmethod
    def forward(ctx, x, weight_parts, weight_cat):
        ctx.weight_cat, ctx.weight_parts, ctx.x_dtype = weight_cat, len(weight_parts), x.dtype
        x2 = x.reshape(-1, x.shape[-1])
        x_parts = (x2,) if x2.dtype == torch.bfloat16 else _split_bf16(x2.float())
        out = None
        for i, xp in enumerate(x_parts):
            for j, wp in enumerate(weight_parts):
                if i and j:
                    continue
                term = torch.mm(xp, wp.t(), out_dtype=torch.float32)
                out = term if out is None else out.add_(term)
        return out.view(*x.shape[:-1], weight_parts[0].shape[0])

    @staticmethod
    def backward(ctx, dl):
        d_cat = router_split.split3_cat(dl.reshape(-1, dl.shape[-1]).float(), ctx.weight_parts)
        out_dtype = torch.bfloat16 if ctx.x_dtype == torch.bfloat16 else torch.float32
        dx = torch.mm(d_cat, ctx.weight_cat, out_dtype=out_dtype)
        return dx.view(*dl.shape[:-1], dx.shape[-1]).to(ctx.x_dtype), None, None


def _install_router(module, undo) -> bool:
    """The fp32 router projection (``F.linear`` on fp32 operands, a SIMT kernel) as bf16 tensor-core GEMMs with fp32
    accumulation; False for a trained router."""
    weight = module.gate.weight
    if weight.requires_grad:
        _fall_back("router", "the router weight is trained")
        return False
    hi, lo = _split_bf16(weight.detach().float())
    parts = (hi, lo) if bool(lo.any()) else (hi,)
    weight_cat = torch.cat([parts[j] for _, j in _router_pairs(len(parts))], dim=0).contiguous()
    own = module._router_logits

    def router_logits(flat):
        # A bf16 input is exactly its fp32 upcast with a zero low part: it goes in as is, no cast, split or zero product.
        x = flat if flat.dtype == torch.bfloat16 else module._router_input(flat)
        if not x.is_cuda:
            _fall_back("router", "a CPU input")
            return own(flat)
        with torch.amp.autocast("cuda", enabled=False):
            return _RouterLogits.apply(x, parts, weight_cat)

    _set_forward(module, "_router_logits", router_logits, undo)
    return True


def _install_moe_permute(module: nn.Module, config, undo: list[Undo], cache: dict) -> int:
    """The ``moe_permute`` kernels on an ``EPInkling2*`` layer, in place of the reference permute/unpermute: the two
    grouped-path methods of ``compute.py`` reproduced on the instance with them, ``counts`` from
    ``_require_recv_counts`` at ``ep_size > 1`` exactly as there. The bundle is compiled once per
    ``(hidden_size, top_k, dtype)`` in ``cache`` and shared by every layer; 0 when the layer is not covered."""
    if not (
        hasattr(type(module), "_compute_experts_grouped") and hasattr(type(module), "_sort_tokens_for_grouped_mm")
    ):
        return 0
    top_k, hidden = getattr(module, "top_k", None), getattr(config, "hidden_size", None)
    if not isinstance(top_k, int) or top_k <= 0 or not isinstance(hidden, int) or hidden <= 0:
        _fall_back("moe_permute", f"top_k {top_k!r} or hidden_size {hidden!r}")
        return 0
    key = (hidden, top_k, torch.bfloat16)
    kernels = cache.get(key)
    if kernels is None:
        try:
            kernels = moe_permute.build_kernels(hidden, top_k, torch.bfloat16)
        except ValueError as exc:
            _fall_back("moe_permute", str(exc))
            return 0
        cache[key] = kernels

    def sort_tokens_for_grouped_mm(tokens, experts, weights, *, recv_counts=None):
        counts = module._require_recv_counts(recv_counts) if module.ep_size > 1 else None
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
            experts, weights, module.experts_per_rank, counts
        )
        sorted_tokens = moe_permute.moe_gather_permute(tokens, sorted_token_idx, inv_map, kernels)
        return sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map

    def compute_experts_grouped(tokens, experts, weights, output_dtype, *, recv_counts=None):
        sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map = (
            module._sort_tokens_for_grouped_mm(tokens, experts, weights, recv_counts=recv_counts)
        )
        with torch.amp.autocast("cuda", dtype=output_dtype):
            expert_out = module._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)
        return moe_permute.moe_weighted_unpermute(
            expert_out.to(output_dtype).contiguous(),
            sorted_weights.to(output_dtype),
            sorted_token_idx,
            inv_map,
            kernels,
        )

    _set_forward(module, "_sort_tokens_for_grouped_mm", sort_tokens_for_grouped_mm, undo)
    _set_forward(module, "_compute_experts_grouped", compute_experts_grouped, undo)
    return 1


class _PaddedHead(torch.autograd.Function):
    """``y = x Wᵀ`` with W stored in a ``[Vp, H]`` buffer, Vp a multiple of 8 and rows past V zero, so the bf16 GEMM
    takes the sm90 kernels instead of the off-multiple path; the output is the ``[.., :V]`` view. W is frozen."""

    @staticmethod
    def forward(ctx, x, weight_padded, vocab):
        x2 = x.reshape(-1, x.shape[-1])
        out = torch.mm(x2, weight_padded.t())
        ctx.save_for_backward(weight_padded)
        ctx.vocab, ctx.shape = vocab, x.shape
        return out[:, :vocab].view(*x.shape[:-1], vocab)

    @staticmethod
    def backward(ctx, dy):
        (weight_padded,) = ctx.saved_tensors
        dy2 = dy.reshape(-1, ctx.vocab)
        dyp = torch.empty(dy2.shape[0], weight_padded.shape[0], dtype=dy.dtype, device=dy.device)
        dyp[:, : ctx.vocab].copy_(dy2)
        dyp[:, ctx.vocab :].zero_()
        return torch.mm(dyp, weight_padded).view(ctx.shape), None, None


def _install_head(model: nn.Module, undo, heads: dict) -> int:
    """A frozen, bias-free bf16 ``lm_head`` whose vocabulary is no multiple of 8 gets its weight copied into a buffer
    padded to one; the Parameter becomes the buffer's ``[:V]`` view, so no memory is added. ``heads`` maps each
    such head to its padded buffer."""
    installed = 0
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if (
            not name.endswith("lm_head")
            or not isinstance(module, nn.Linear)
            or module.bias is not None
            or weight is None
            or weight.requires_grad
            or weight.dtype != torch.bfloat16
            or weight.shape[0] % 8 == 0
        ):
            continue
        vocab, hidden = weight.shape
        padded = torch.zeros((vocab + 7) // 8 * 8, hidden, dtype=weight.dtype, device=weight.device)
        padded[:vocab].copy_(weight.data)
        weight.data = padded[:vocab]
        heads[module] = padded

        def forward(x, module=module, padded=padded, vocab=vocab):
            if x.dtype != torch.bfloat16:
                _fall_back("head", f"a {x.dtype} input")
                return F.linear(x, module.weight)
            return _PaddedHead.apply(x, padded, vocab)

        _set_forward(module, "forward", forward, undo)
        installed += 1
    return installed


def _install_head_loss(model: nn.Module, heads: dict, undo) -> int:
    """The causal LM's training forward with labels computes its head, logit softcap and loss in chunks
    (head_loss.head_loss); any other call runs its own forward."""
    installed = 0
    for module in model.modules():
        if type(module).__name__ != "Inkling2LoopForConditionalGeneration" or module.lm_head not in heads:
            continue
        cap = module.logit_softcap.softcap
        if not head_loss.supports(cap):
            _fall_back("head_loss", f"logit softcap {cap}")
            continue
        own = module.forward
        padded = heads[module.lm_head]
        vocab = module.lm_head.weight.shape[0]
        kernels = head_loss.build_kernels(vocab, padded.shape[0], cap)

        def forward(
            *args,
            labels=None,
            logits_to_keep=0,
            module=module,
            own=own,
            padded=padded,
            vocab=vocab,
            kernels=kernels,
            **kwargs,
        ):
            if (
                args
                or labels is None
                or logits_to_keep
                or not module.training
                or not torch.is_grad_enabled()
                or module.lm_head.weight.requires_grad
            ):
                return own(*args, labels=labels, logits_to_keep=logits_to_keep, **kwargs)
            outputs = module.model(**kwargs)
            hidden = outputs.last_hidden_state
            if hidden.dtype != torch.bfloat16:
                _fall_back("head_loss", f"a {hidden.dtype} hidden state")
                return own(labels=labels, logits_to_keep=logits_to_keep, **kwargs)
            loss, _logits, token_accuracy = head_loss.head_loss(
                kernels, hidden, padded, vocab, labels, kwargs.get("num_items_in_batch"), skip_logits=True
            )
            return _causal_lm_output(loss, token_accuracy, outputs)

        _set_forward(module, "forward", forward, undo)
        installed += 1
    return installed


def _causal_lm_output(loss, token_accuracy, outputs) -> Inkling2LoopCausalLMOutputWithPast:
    """The output the model's own forward builds, from its loss and the text model's outputs: no logits (the head
    loss path reads none) and the token accuracy attached for the trainer's metrics."""
    out = Inkling2LoopCausalLMOutputWithPast(
        loss=loss,
        logits=None,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
        router_logits=outputs.router_logits,
    )
    out.token_accuracy = token_accuracy
    return out


def _query_tail(projection, states, positions):
    """``Inkling2LoopQueryProjection.forward`` after its linear."""
    states = states.view(*states.shape[:-1], -1, projection.head_dim)
    return projection.norm(states, positions).transpose(1, 2)


def _key_value_tail(projection, states, hidden_states, conv_mask, cache_offset, extra):
    """``Inkling2LoopKeyValueProjection.forward`` after its linear, without a cache."""
    states = projection.sconv(
        states, hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra
    )
    states = states.view(*states.shape[:-1], -1, projection.head_dim)
    return projection.norm(states).transpose(1, 2)


def _attention_projections(module) -> attention_projections.SharedProjections | None:
    """q, the relative bias, the output gate and the sinks always read the query input, k and v too when they share
    it: one plan over the six, the first four forming a group of their own."""
    parts = [
        ("q", module.q_proj.linear),
        ("rel", module.relative_position_bias.linear),
        ("gate", module.o_proj.gate_proj),
        ("sink", module.sink_proj),
        ("k", module.k_proj.linear),
        ("v", module.v_proj.linear),
    ]
    try:
        return attention_projections.SharedProjections(parts, groups=[4, 6])
    except ValueError as exc:
        _fall_back("attention_projections", str(exc))
        return None


def _fused_attention_forward(module, own, attention_kernels, shear_kernels, seen: Counter):
    """The fused forward of one Sliding or Full attention module. Arguments are read through the own forward's
    signature (the full one takes ``key_hidden_states`` second, the sliding one sixth), and every fallback calls it
    with them unchanged."""
    signature = inspect.signature(own)
    heads, dim = module.num_heads, module.head_dim
    shared = _attention_projections(module)

    def forward(*args, **kwargs):
        bound = signature.bind(*args, **kwargs).arguments
        hidden_states = bound["hidden_states"]
        extra = bound.get("kwargs", {})
        positions = extra.get("position_ids")
        length = hidden_states.shape[1]
        if (
            bound.get("cache") is not None
            or "past_key_values" in extra
            or bound.get("attention_mask") is not None
            or positions is None
            or positions.shape[0] not in (1, hidden_states.shape[0])
            or hidden_states.dtype != torch.bfloat16
            or (module.training and getattr(module, "attention_dropout", 0.0))
            or not _plain_positions(positions, length)
        ):
            _fall_back("attention", "a cache, mask, dropout, packed documents or a non-bf16 input")
            return own(*args, **kwargs)
        conv_mask, cache_offset = bound.get("conv_mask"), bound.get("cache_offset", 0)
        key_in = bound.get("key_hidden_states")
        value_in = bound.get("value_hidden_states")
        key_in = hidden_states if key_in is None else key_in
        value_in = hidden_states if value_in is None else value_in
        bias = module.relative_position_bias
        batch = hidden_states.shape[0]
        shares_kv = key_in is hidden_states and value_in is hidden_states
        count = 6 if shares_kv else 4
        if shared is not None and shared.ready(hidden_states, count):
            seen["shared_projections_qkv" if shares_kv else "shared_projections_q"] += 1
            q_lin, rel_lin, gate_lin, sink_lin, *kv_lin = shared.project(hidden_states, count)
            k_lin, v_lin = kv_lin if shares_kv else (module.k_proj.linear(key_in), module.v_proj.linear(value_in))
            query = _query_tail(module.q_proj, q_lin, positions)
            key = _key_value_tail(module.k_proj, k_lin, key_in, conv_mask, cache_offset, extra)
            value = _key_value_tail(module.v_proj, v_lin, value_in, conv_mask, cache_offset, extra)
        else:
            query = module.q_proj(hidden_states, positions)
            key = module.k_proj(key_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra)
            value = module.v_proj(value_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra)
            rel_lin = bias.linear(hidden_states)
            sink_lin = module.sink_proj(hidden_states)
            gate_lin = module.o_proj.gate_proj(hidden_states)
        relative = bias.norm(rel_lin.view(*hidden_states.shape[:-1], bias.num_heads, -1), positions)
        sinks = sink_lin.transpose(1, 2).unsqueeze(-1)
        gate = gate_lin.view(batch, length, heads, dim).transpose(1, 2)
        if any(t.dtype != torch.bfloat16 for t in (query, key, value, gate)):
            _fall_back("attention", "a non-bf16 projection")
            return own(*args, **kwargs)
        seen["attention_calls"] += 1
        pad = -length % _ROW_TILE
        if pad:  # causal: no real query sees the zero tokens appended to each row, whose outputs are dropped
            query, key, value, gate, sinks = (F.pad(t, (0, 0, 0, pad)) for t in (query, key, value, gate, sinks))
            relative = F.pad(relative, (0, 0, 0, 0, 0, pad))
        with torch.autocast(hidden_states.device.type, enabled=False):
            out = attention.attention_relative(
                attention_kernels,
                shear_kernels,
                query,
                key,
                value,
                relative.to(torch.bfloat16),
                bias.proj,
                sinks,
                gate,
                module.scaling,
            )
        if pad:
            out = out[:, :, :length]
        return module.o_proj.linear(out.transpose(1, 2).reshape(batch, length, heads * dim)), None

    return forward


def _install_attention(model: nn.Module, undo, seen: Counter) -> int:
    attention_kernels, shear_kernels, installed = {}, {}, 0
    for module in model.modules():
        if type(module).__name__ not in _ATTENTION_CLASSES:
            continue
        bias = module.relative_position_bias
        window, extent = module.sliding_window or 0, module.rel_extent
        heads, kv_heads, dim, d_rel = module.num_heads, module.num_key_value_heads, module.head_dim, bias.proj.shape[0]
        if (
            bias.proj.requires_grad
            or bias.proj.dtype != torch.bfloat16
            or not attention.supports(extent, window, dim)
            or not sheared_bias.supports(extent, d_rel)
        ):
            _fall_back(
                "attention", f"window {window}, extent {extent}, head_dim {dim}, d_rel {d_rel} or a trained bias"
            )
            continue
        attention_key, shear_key = (heads, kv_heads, dim, extent, window), (heads, d_rel, extent)
        if attention_key not in attention_kernels:
            attention_kernels[attention_key] = attention.build_kernels(heads, kv_heads, dim, extent, window)
        if shear_key not in shear_kernels:
            shear_kernels[shear_key] = sheared_bias.build_kernels(heads, d_rel, extent)
        forward = _fused_attention_forward(
            module, module.forward, attention_kernels[attention_key], shear_kernels[shear_key], seen
        )
        _set_forward(module, "forward", forward, undo)
        installed += 1
    return installed


def _release_snapshot(config) -> str:
    """The local directory of the checkpoint the model loaded: its own directory, else the cached Hub snapshot at the
    config's commit. Halo names a Hub load by its repo id and may leave no commit on the config, so the repo's only
    cached snapshot answers next, then main's; a cache that holds several snapshots and no main raises."""
    source = config._name_or_path
    if os.path.isdir(source):
        return source
    commit = getattr(config, "_commit_hash", None)
    if commit:
        return snapshot_download(source, revision=commit, local_files_only=True)
    snapshots = os.path.join(hub_constants.HF_HUB_CACHE, f"models--{source.replace('/', '--')}", "snapshots")
    found = sorted(os.listdir(snapshots)) if os.path.isdir(snapshots) else []
    if len(found) == 1:
        return os.path.join(snapshots, found[0])
    if os.path.isfile(os.path.join(os.path.dirname(snapshots), "refs", "main")):
        return snapshot_download(source, local_files_only=True)
    raise ValueError(
        f"the quantized experts read {source!r} from the Hub cache, which holds {len(found)} snapshots of it and no "
        f"main ({snapshots}), and the model config names no commit. Remove the snapshots the run does not use, or "
        "set HALO_INKLING2_MINI_QUANTIZED_EXPERTS=0 to keep the bf16 experts."
    )


class _ReleaseExperts:
    """The release checkpoint's packed experts, read per layer onto the device in the EP layer's row order."""

    def __init__(self, model: nn.Module):
        self._weights = resolve_checkpoint_weights(_release_snapshot(unwrap_framework_wrappers(model).config))
        self._handles: dict[str, object] = {}

    def _tensor(self, key: str, device: torch.device) -> torch.Tensor:
        shard = self._weights.weight_map.get(key)
        if shard is None:
            raise ValueError(f"the release checkpoint has no {key!r}")
        handle = self._handles.get(shard)
        if handle is None:
            handle = self._handles[shard] = safe_open(self._weights.path(shard), framework="pt", device=str(device))
        return handle.get_tensor(key)

    def bank(self, layer: int, attr: str, device: torch.device) -> FrozenExpertBank:
        """The layer's packed experts for ``attr`` as W [E, N, K]; w13's interleaved gate/up rows come back as
        [gate | up], the fused parameter's order."""
        key = _RELEASE_EXPERT_KEY.format(layer=layer, root=_RELEASE_EXPERT_ROOTS[attr])
        data, scales = self._tensor(f"{key}_weight", device), self._tensor(f"{key}_weight_scale", device)
        global_scale = None
        if data.dtype == torch.uint8:
            # transformers' load casts every source to the parameter dtype before dequantizing, the global scale's
            # amax and denominator included: the bf16 experts the model holds use that rounded scale.
            amax, denominator = (
                self._tensor(f"{key}_weight_{part}", device).to(torch.bfloat16).float()
                for part in ("amax", "outer_scale_denominator")
            )
            global_scale = (amax / denominator).contiguous()
        if attr == "gate_up_proj":
            data, scales = (t.unflatten(1, (-1, 2)).transpose(1, 2).flatten(1, 2).contiguous() for t in (data, scales))
        return FrozenExpertBank("nvfp4" if data.dtype == torch.uint8 else "mxfp8", data, scales, global_scale)


def _dequantize_as_loaded(bank: FrozenExpertBank, dtype: torch.dtype) -> torch.Tensor:
    """The [E, N, K] experts in transformers' dequantization order (Inkling2LoopDequantizeExperts): NVFP4 as
    fp32(e2m1 x scale) x global scale, MXFP8 as e4m3 x 2^(e - 127), each rounded once to dtype."""
    out = torch.empty(bank.num_experts, bank.out_features, bank.in_features, dtype=dtype, device=bank.data.device)
    lut = torch.tensor(_E2M1_VALUES, device=bank.data.device)
    for start in range(0, bank.num_experts, 8):
        experts = slice(start, start + 8)
        scale = bank.scales[experts].float() if bank.quant_format == "nvfp4" else bank.scales[experts]
        if bank.quant_format == "nvfp4":
            codes = bank.data[experts].long()
            values = torch.stack((lut[codes & 0xF], lut[codes >> 4]), dim=-1).view(*scale.shape, 16)
            values = values * scale[..., None] * bank.global_scale[experts, None, None, None]
        else:
            values = bank.data[experts].float().view(*scale.shape, 32) * torch.exp2(scale.float() - 127)[..., None]
        out[experts] = values.reshape(out[experts].shape).to(dtype)
    return out


def _verify_release_matches(packed: FrozenExpertBank, param: torch.Tensor, where: str) -> None:
    """Raises when the release's first expert, dequantized as transformers does, is not the loaded parameter's
    (relative L2 over 1e-2): the snapshot read is not the checkpoint the model loaded."""
    first = FrozenExpertBank(
        packed.quant_format,
        packed.data[:1],
        packed.scales[:1],
        None if packed.global_scale is None else packed.global_scale[:1],
    )
    got = _dequantize_as_loaded(first, param.dtype)[0].t().float()
    want = param[0].float()
    err = ((got - want).norm() / want.norm().clamp_min(1e-30)).item()
    if not err <= 1e-2:
        raise ValueError(
            f"{where}: the release snapshot's first expert differs from the loaded parameter (relative L2 {err:.2e}); "
            "the Hub cache holds another commit than the run loaded. Set HALO_INKLING2_MINI_QUANTIZED_EXPERTS=0 to "
            "keep the bf16 experts."
        )


def _quantized_base_proj(banks: dict[str, quantized_experts.QuantizedExpertBank]):
    def base_proj(x, weight_attr, offs, out_dtype):
        return quantized_experts.quantized_expert_projection(x, offs, banks[weight_attr]).to(out_dtype)

    return base_proj


def _drop_expert_param(module: nn.Module, attr: str, release: _ReleaseExperts, layer: int, undo: list[Undo]) -> None:
    """Frees the bf16 copy, leaving a meta tensor of its shape for the code that reads it; the undo dequantizes the
    release back into the parameter."""
    param = module._parameters.pop(attr)
    shape, dtype, device = param.shape, param.dtype, param.device
    module.__dict__[attr] = torch.empty(shape, dtype=dtype, device="meta")
    del param

    def restore():
        module.__dict__.pop(attr, None)
        weight = _dequantize_as_loaded(release.bank(layer, attr, device), dtype).transpose(1, 2).contiguous()
        module._parameters[attr] = nn.Parameter(weight, requires_grad=False)

    undo.append(restore)


def _install_quantized_experts(model: nn.Module, undo: list[Undo]) -> int:
    release, installed = None, 0
    for name, module in model.named_modules():
        is_expert_layer = type(module).__name__.startswith("EPInkling2")
        if not (is_expert_layer and isinstance(module._parameters.get("down_proj"), nn.Parameter)):
            continue
        layer = re.search(r"layers\.(\d+)\.", name)
        if module.ep_size != 1 or module._expert_lora_attrs or layer is None:
            _fall_back("quantized_experts", "expert parallelism, expert adapters or an unnumbered layer")
            continue
        layer = int(layer.group(1))
        release = release or _ReleaseExperts(model)
        banks = {}
        for attr in _RELEASE_EXPERT_ROOTS:
            param = module._parameters[attr]
            packed = release.bank(layer, attr, param.device)
            if (packed.num_experts, packed.in_features, packed.out_features) != tuple(param.shape):
                raise ValueError(
                    f"layer {layer} {attr}: release bank [{packed.num_experts}, {packed.out_features}, "
                    f"{packed.in_features}] does not match the parameter {list(param.shape)}"
                )
            _verify_release_matches(packed, param, f"layer {layer} {attr}")
            banks[attr] = quantized_experts.build_quantized_expert_bank(
                packed.quant_format, packed.data, packed.scales, packed.global_scale
            )
        _set_forward(module, "_expert_base_proj", _quantized_base_proj(banks), undo)
        for attr in _RELEASE_EXPERT_ROOTS:
            _drop_expert_param(module, attr, release, layer, undo)
        installed += 1
    torch.cuda.empty_cache()
    return installed


def apply_inkling2_mini_kernels(model: nn.Module) -> list[Undo]:
    """Installs the kernels on ``model``'s modules and returns the undos, in the order to run them. Apply once per
    model. Raises ValueError when ``model`` is no Inkling-2-Mini."""
    config = _find_text_config(model)
    if config is None:
        raise ValueError("apply_inkling2_mini_kernels needs an Inkling-2-Mini model: no Inkling2LoopTextConfig found.")
    undo: list[Undo] = []
    counts: Counter = Counter()
    moe_permute_cache: dict = {}
    for name, module in model.named_modules():
        cls = type(module).__name__
        try:
            if cls.startswith("EPInkling2") and hasattr(type(module), "_glu_combine_packed"):
                _install_glu(module, config, undo)
                counts["glu"] += 1
            if cls.startswith("EPInkling2"):
                counts["moe_permute"] += _install_moe_permute(module, config, undo, moe_permute_cache)
            if cls.startswith("EPInkling2") and hasattr(type(module), "_router_logits"):
                counts["router"] += _install_router(module, undo)
            elif cls == "Inkling2LoopRMSNorm" and getattr(module, "native_rms_casting_mode", None) == "gemma":
                cast = name.rsplit(".", 1)[-1] in _NORMS_CAST_BY_LAYER and module.weight.dtype == torch.bfloat16
                _install_rmsnorm(module, config, undo, out_dtype=torch.bfloat16 if cast else None)
                counts["rmsnorm"] += 1
            elif cls == "Inkling2LoopUnweightedRMSNorm":
                _install_unweighted_rmsnorm(module, config, undo)
                counts["rmsnorm_unweighted"] += 1
            elif cls == "Inkling2LoopBlockAttentionResidual":
                _install_attention_residual(module, config, undo)
                counts["attnres"] += 1
            elif cls == "Inkling2LoopMessageAttentionResidual":
                _install_message_read(module, config, undo)
                counts["msgread"] += 1
            elif cls == "Inkling2LoopMessageGate":
                _install_message_gate(module, config, undo)
                counts["msggate"] += 1
            elif cls in _L2_CLIP_CLASSES and not name.endswith(".l2_clip"):
                _install_l2_clip(module, config, undo)
                counts["l2clip"] += 1
            elif cls in ("Inkling2LoopShortConvolution", "Inkling2LoopDynamicShortConvolution"):
                _install_convolution(module, config, undo)
                counts["dynconv" if "Dynamic" in cls else "shortconv"] += 1
            elif isinstance(module, LoraLinear):
                counts["lora"] += _install_lora(module, config, undo)
        except ValueError as exc:  # a module a kernel refuses (dtype, trained weight) keeps its own forward
            _fall_back(cls, str(exc))
    counts["attention"] = _install_attention(model, undo, counts)
    heads: dict = {}
    counts["head"] = _install_head(model, undo, heads)
    counts["head_loss"] = _install_head_loss(model, heads, undo)
    if env_flag("HALO_INKLING2_MINI_QUANTIZED_EXPERTS", default=True):
        counts["quantized_experts"] = _install_quantized_experts(model, undo)
    logger.info(f"Inkling-2-Mini kernels installed: {dict(counts)}")
    return undo[::-1]
