"""Runs Inkling-2-Mini's text model, forward and backward, as one CUDA graph on one GPU once none of its decoder
layers is checkpointed: a step at a shape seen before replays the graph captured for it instead of launching each
kernel from the host. Any other call, or a capture that fails, runs the model's own forward."""

import gc
import logging
import weakref

import torch
import torch.nn as nn
from transformers.models.inkling2_loop.modeling_inkling2_loop import MoeModelOutputWithPast

logger = logging.getLogger(__name__)

# Above this many tokens per step the GPU work hides the host launches, and the graph's pool only costs memory.
MAX_TOKENS = 8192
# Free device memory a capture needs: its warm-up runs the forward and backward beside the eager step's leftovers.
MIN_FREE_BYTES = 18 * 2**30
_REFUSED_FLAGS = ("output_hidden_states", "output_attentions", "output_router_logits", "use_cache")
# The mapping the text model takes in place of building its masks: every attention and convolution type gets none on
# rows of one document without padding.
_NO_MASKS = {"full_attention": None, "sliding_attention": None, "linear_attention": None}


class _Trunk(nn.Module):
    def __init__(self, text: nn.Module, forward, names: list[str], static: dict):
        super().__init__()
        self.text, self._forward, self.names, self.static = text, forward, names, static

    def forward(self, *tensors):
        return self._forward(**dict(zip(self.names, tensors, strict=True)), **self.static).last_hidden_state


class _InFlight:
    """Owned by a graphed output's backward hook: a forward whose backward never runs clears itself when collected."""


class TrunkGraph:
    """Replaces ``model.forward`` until ``remove``; ``layers`` are the decoder layers whose checkpointing it checks."""

    def __init__(self, model: nn.Module, layers: list[nn.Module]):
        self.text, self.layers = model, layers
        self._forward = model.forward
        self._key = None
        self._graphed = None
        self._seen: list = []
        self._failed = False
        self._in_flight = None
        model.forward = self._call

    def remove(self) -> None:
        self.text.__dict__.pop("forward", None)
        # The graph's private memory pool is released only when every tensor it holds is gone; the undos that follow
        # dequantize the experts and need the device memory back.
        self._graphed = None
        self._seen.clear()
        self._key = None
        self._in_flight = None
        gc.collect()
        torch.cuda.empty_cache()

    def _eligible(self, tensors: dict, static: dict) -> bool:
        embeds = tensors.get("inputs_embeds")
        return (
            not self._failed
            and embeds is not None
            and embeds.is_cuda
            and embeds.shape[:-1].numel() <= MAX_TOKENS
            and static.get("cache") is None
            and not any(static.get(flag) for flag in _REFUSED_FLAGS)
            and self.text.training
            and torch.is_grad_enabled()
            and not torch.cuda.is_current_stream_capturing()
            and not any(getattr(layer, "gradient_checkpointing", False) for layer in self.layers)
            and (self._in_flight is None or self._in_flight() is None)
        )

    def _call(self, **kwargs):
        unmasked = self._unmasked(kwargs)
        if unmasked is None:
            return self._forward(**kwargs)
        tensors = {k: v for k, v in unmasked.items() if isinstance(v, torch.Tensor)}
        static = {k: v for k, v in unmasked.items() if not isinstance(v, torch.Tensor)}
        if not self._eligible(tensors, static):
            return self._forward(**kwargs)
        names = sorted(tensors)
        key = (
            tuple(names),
            tuple((tuple(tensors[n].shape), tensors[n].dtype, tensors[n].requires_grad) for n in names),
            tuple(sorted(static.items(), key=str)),
        )
        if key != self._key and not self._capture(key, names, tensors, static):
            return self._forward(**kwargs)
        out = self._graphed(*(tensors[n] for n in names))
        if out.grad_fn is not None:
            token = _InFlight()
            self._in_flight = weakref.ref(token)

            def done(_grad_inputs, _grad_outputs, _token=token):
                self._in_flight = None

            out.grad_fn.register_hook(done)
        return MoeModelOutputWithPast(last_hidden_state=out)

    def _unmasked(self, kwargs: dict) -> dict | None:
        """kwargs with explicit positions and the precomputed no-mask mapping, so the forward builds no mask: the mask
        builders read the positions on the host, which a capture refuses. None (the call runs eagerly) with a padding
        mask (an all-ones one is none) or positions other than 0..T-1 on every row (packed documents): one host read
        of the mask and positions per call, outside the graph."""
        embeds, mask = kwargs.get("inputs_embeds"), kwargs.get("attention_mask")
        if self._failed or embeds is None:
            return None
        if mask is not None and not (isinstance(mask, torch.Tensor) and mask.dim() == 2 and bool(mask.all())):
            return None
        plain = torch.arange(embeds.shape[1], device=embeds.device)
        positions = kwargs.get("position_ids")
        if positions is None:
            positions = plain.expand(embeds.shape[0], -1)
        elif positions.dim() != 2 or not torch.equal(positions, plain.to(positions.dtype).expand_as(positions)):
            return None
        return {**kwargs, "position_ids": positions, "attention_mask": dict(_NO_MASKS)}

    def _capture(self, key, names: list[str], tensors: dict, static: dict) -> bool:
        """Captures on the second call at ``key``: the first, eager, has built every kernel the shape needs."""
        if key not in self._seen:
            self._seen.append(key)
            return False
        params = [p for p in self.text.parameters() if p.requires_grad]
        device = tensors["inputs_embeds"].device
        if any(p.grad is not None for p in params) or torch.cuda.mem_get_info(device)[0] < MIN_FREE_BYTES:
            return False
        self._key, self._graphed = None, None
        rng = torch.cuda.get_rng_state(device)
        sample = tuple(tensors[n].detach().clone().requires_grad_(tensors[n].requires_grad) for n in names)
        try:
            graphed = torch.cuda.make_graphed_callables(
                _Trunk(self.text, self._forward, names, static), sample, num_warmup_iters=2, allow_unused_input=True
            )
        except RuntimeError as exc:
            self._failed = True
            logger.warning("Inkling-2-Mini trunk CUDA graph not captured, the model runs eagerly: %s", exc)
            return False
        finally:
            for p in params:
                p.grad = None
            torch.cuda.set_rng_state(rng, device)
        self._key, self._graphed = key, graphed
        logger.info("Inkling-2-Mini trunk captured as one CUDA graph at %s", tuple(tensors["inputs_embeds"].shape))
        return True
