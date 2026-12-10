"""Inkling-2-Mini's Triton kernels, installed on a loaded model's leaf modules: the softcapped SwiGLU, the block and
message attention residuals, the message gates, the l2 clips, the short and dynamic convolutions, the LoRA linears, the
weighted RMSNorms, the router logits, the padded output head, and one fused forward per attention module (sheared
relative bias, sinks and output gate in the kernel's epilogue). A call outside the case a kernel covers runs the
module's own forward and warns once."""

from __future__ import annotations

import inspect
import logging
import types
from collections import Counter
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.kernels.inkling2_mini import (
    attention,
    attnres,
    dynconv,
    glu,
    l2clip,
    lora_bf16x3,
    lora_cublas,
    msggate,
    msgread,
    rmsnorm,
    sheared_bias,
    shortconv,
)
from halo.log import warn_once
from halo.models.families.inkling2 import layer_crossing_taps

logger = logging.getLogger(__name__)

# The attention kernels tile the sequence by this many rows; a shorter or ragged row is zero-padded at its end.
_ROW_TILE = 128
_ATTENTION_CLASSES = ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention")
_L2_CLIP_CLASSES = ("Inkling2LoopScaledL2Clip", "Inkling2LoopLogScaledL2Clip", "Inkling2LoopL2Clip")
_PLAIN_POSITIONS_ATTR = "_inkling2_mini_plain_positions"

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


def _install_rmsnorm(module, config, undo) -> None:
    fn = rmsnorm.build(module.forward, _context(module, config))
    _set_forward(module, "forward", fn, undo)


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


def _split3_bf16(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp32 ``x`` as ``(hi, mid, lo)`` bf16 with ``x ≈ hi + mid + lo`` to 2^-24, fp32's whole mantissa."""
    hi = x.to(torch.bfloat16)
    rest = x - hi.float()
    mid = rest.to(torch.bfloat16)
    return hi, mid, (rest - mid.float()).to(torch.bfloat16)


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
        parts = _split3_bf16(dl.reshape(-1, dl.shape[-1]).float())
        d_cat = torch.cat([parts[i] for i, _ in _router_pairs(ctx.weight_parts)], dim=-1)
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
        x = module._router_input(flat)
        if not x.is_cuda:
            _fall_back("router", "a CPU input")
            return own(flat)
        with torch.amp.autocast("cuda", enabled=False):
            return _RouterLogits.apply(x, parts, weight_cat)

    _set_forward(module, "_router_logits", router_logits, undo)
    return True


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


def _install_head(model: nn.Module, undo) -> int:
    """A frozen, bias-free bf16 ``lm_head`` whose vocabulary is no multiple of 8 gets its weight copied into a buffer
    padded to one; the Parameter becomes the buffer's ``[:V]`` view, so no memory is added."""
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

        def forward(x, module=module, padded=padded, vocab=vocab):
            if x.dtype != torch.bfloat16:
                _fall_back("head", f"a {x.dtype} input")
                return F.linear(x, module.weight)
            return _PaddedHead.apply(x, padded, vocab)

        _set_forward(module, "forward", forward, undo)
        installed += 1
    return installed


def _fused_attention_forward(module, own, attention_kernels, shear_kernels, seen: Counter):
    """The fused forward of one Sliding or Full attention module. Arguments are read through the own forward's
    signature (the full one takes ``key_hidden_states`` second, the sliding one sixth), and every fallback calls it
    with them unchanged."""
    signature = inspect.signature(own)
    heads, dim = module.num_heads, module.head_dim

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
        query = module.q_proj(hidden_states, positions)
        key = module.k_proj(key_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra)
        value = module.v_proj(value_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra)
        bias = module.relative_position_bias
        relative = bias.norm(bias.linear(hidden_states).view(*hidden_states.shape[:-1], bias.num_heads, -1), positions)
        sinks = module.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
        batch = hidden_states.shape[0]
        gate = module.o_proj.gate_proj(hidden_states).view(batch, length, heads, dim).transpose(1, 2)
        if any(t.dtype != torch.bfloat16 for t in (query, key, value, gate)):
            _fall_back("attention", "a non-bf16 projection")
            return own(*args, **kwargs)
        seen["attention_calls"] += 1
        pad = -length % _ROW_TILE
        if pad:  # causal: no real query sees the zero tokens appended to each row, whose outputs are dropped
            query, key, value, gate, sinks = (F.pad(t, (0, 0, 0, pad)) for t in (query, key, value, gate, sinks))
            relative = F.pad(relative, (0, 0, 0, 0, 0, pad))
        with torch.autocast(hidden_states.device.type, enabled=False):
            sheared = sheared_bias.sheared_bias(shear_kernels, relative.to(torch.bfloat16), bias.proj)
            out = attention.attention(attention_kernels, query, key, value, sheared, sinks, gate, module.scaling)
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


def apply_inkling2_mini_kernels(model: nn.Module) -> list[Undo]:
    """Installs the kernels on ``model``'s modules and returns the undos, in the order to run them. Apply once per
    model. Raises ValueError when ``model`` is no Inkling-2-Mini."""
    config = _find_text_config(model)
    if config is None:
        raise ValueError("apply_inkling2_mini_kernels needs an Inkling-2-Mini model: no Inkling2LoopTextConfig found.")
    undo: list[Undo] = []
    counts: Counter = Counter()
    for name, module in model.named_modules():
        cls = type(module).__name__
        try:
            if cls.startswith("EPInkling2") and hasattr(type(module), "_glu_combine_packed"):
                _install_glu(module, config, undo)
                counts["glu"] += 1
            if cls.startswith("EPInkling2") and hasattr(type(module), "_router_logits"):
                counts["router"] += _install_router(module, undo)
            elif cls == "Inkling2LoopRMSNorm" and getattr(module, "native_rms_casting_mode", None) == "gemma":
                _install_rmsnorm(module, config, undo)
                counts["rmsnorm"] += 1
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
    counts["head"] = _install_head(model, undo)
    logger.info(f"Inkling-2-Mini kernels installed: {dict(counts)}")
    return undo[::-1]
