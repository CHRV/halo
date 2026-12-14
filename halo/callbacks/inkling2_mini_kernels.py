"""Installs Inkling-2-Mini's Triton kernels on the trained model before the first step and removes them after the
last. On one GPU, after a first fully checkpointed step, it also stops checkpointing the decoder layers whose saved
activations fit the memory that step left free: the recompute those layers skip replays the same forward, so losses
and gradients are those of full checkpointing."""

import logging

import torch
import torch.distributed as dist
from transformers import TrainerCallback

from halo.env import env_flag
from halo.models.families.inkling2_mini_kernels import apply_inkling2_mini_kernels
from halo.models.families.inkling2_mini_trunk_graph import MAX_TOKENS, TrunkGraph
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)

# Share of the device the planned step may fill, and what is kept back for allocator fragmentation.
_MEMORY_FRACTION = 0.94
_HEADROOM_BYTES = 2 * 2**30
# First guess of the activations one unchecked decoder-layer call keeps per token; the second plan uses the peak the
# first one's unchecked layers added, by this factor.
_SAVED_BYTES_PER_TOKEN_CALL = 480 * 2**10
_MEASURED_COST_MARGIN = 1.04


class Inkling2MiniKernelsCallback(TrainerCallback):
    """Installing at train begin, once the adapters are attached, lets the LoRA kernels see the PEFT linears."""

    def __init__(self) -> None:
        self._undo: list = []
        self._layers = None
        self._loop = (0, 0, 1)
        self._tokens = 0
        self._hook = None
        self._plans = 0
        self._peak = 0
        self._unchecked_calls = 0
        self._unchecked_passes: dict[int, int] = {}
        self._pass_hooks: dict = {}
        self._pass_index: dict[int, int] = {}
        self._graph = None
        self._backbone = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if model is None or self._undo:
            return
        self._undo = apply_inkling2_mini_kernels(model)
        backbone = backbone_with_layers(base_transformers_model(model))
        layers = decoder_layers(backbone) if backbone is not None else None
        single_gpu = not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1
        if not layers or not single_gpu or not torch.cuda.is_available():
            return
        if not all(getattr(layer, "gradient_checkpointing", False) for layer in layers):
            return
        config = backbone.config
        self._layers, self._backbone = layers, backbone
        self._loop = (config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes)
        self._hook = layers[0].register_forward_pre_hook(self._count_tokens)

    def _count_tokens(self, module, args):
        hidden = args[0] if args else None
        if isinstance(hidden, torch.Tensor):
            self._tokens = max(self._tokens, hidden.numel() // hidden.shape[-1])

    def on_step_begin(self, args, state, control, **kwargs):
        if self._layers is not None:
            for index in self._pass_index:
                self._pass_index[index] = 0
            if self._plans < 2:
                torch.cuda.reset_peak_memory_stats(torch.cuda.current_device())

    def on_step_end(self, args, state, control, **kwargs):
        """Plans twice: after step 1 from a first guess of each call's cost, after step 2 from the peak it added."""
        if self._layers is None or self._plans >= 2 or not self._tokens:
            return
        device = torch.cuda.current_device()
        peak = torch.cuda.max_memory_allocated(device)
        if self._plans == 0:
            per_call = self._tokens * _SAVED_BYTES_PER_TOKEN_CALL
        elif self._unchecked_calls and peak > self._peak:
            per_call = (peak - self._peak) / self._unchecked_calls * _MEASURED_COST_MARGIN
        else:
            per_call = None
        self._plans += 1
        self._peak = peak
        if per_call is not None:
            self._uncheck(
                per_call,
                _MEMORY_FRACTION * torch.cuda.get_device_properties(device).total_memory - peak - _HEADROOM_BYTES,
            )
        if self._plans == 2:
            self._hook.remove()
            self._install_graph()

    def _calls(self, index: int) -> int:
        start, end, passes = self._loop
        return passes if start <= index < end else 1

    def _apply_unchecked_passes(self, index: int) -> None:
        layer = self._layers[index]
        unchecked = self._unchecked_passes.get(index, 0)
        if unchecked >= self._calls(index):
            hook = self._pass_hooks.pop(index, None)
            if hook is not None:
                hook.remove()
            self._pass_index.pop(index, None)
            layer.gradient_checkpointing = False
        elif unchecked and index not in self._pass_hooks:
            self._pass_hooks[index] = layer.register_forward_pre_hook(
                lambda module, _args, _index=index: self._before_pass(_index, module)
            )
            layer.gradient_checkpointing = True

    def _before_pass(self, index: int, module) -> None:
        # A module pre-hook fires once at the outer call: a checkpointed pass recomputes in backward by calling the
        # layer function directly, never through __call__, so this counter advances only on the forward passes.
        if not torch.is_grad_enabled():
            return
        calls = self._calls(index)
        pass_idx = self._pass_index.get(index, 0) % calls
        module.gradient_checkpointing = pass_idx >= self._unchecked_passes.get(index, 0)
        self._pass_index[index] = (pass_idx + 1) % calls

    def _uncheck(self, per_call: float, budget: float) -> None:
        start, end, _passes = self._loop

        def rank(index: int) -> tuple[int, int]:
            full = not getattr(getattr(self._layers[index], "self_attn", None), "sliding_window", None)
            return (0 if full else 2) + int(start <= index < end), index

        def allocate(amount: float) -> tuple[int, float]:
            added_calls = 0
            for index in sorted(range(len(self._layers)), key=rank):
                calls = self._calls(index)
                unchecked = self._unchecked_passes.get(index, 0)
                if unchecked >= calls:
                    continue
                added = min(calls - unchecked, max(0, int(amount // per_call)))
                if not added:
                    continue
                self._unchecked_passes[index] = unchecked + added
                added_calls += added
                amount -= per_call * added
                self._apply_unchecked_passes(index)
            return added_calls, amount

        self._unchecked_calls, _ = allocate(budget)
        total_calls = sum(self._calls(i) for i in range(len(self._layers)))
        logger.info(
            "Inkling-2-Mini: %d of %d decoder layers (%d of %d calls) run unchecked from step %d (%d tokens per step, "
            "%.0f KiB per token and layer call)",
            sum(self._unchecked_passes.get(i, 0) >= self._calls(i) for i in range(len(self._layers))),
            len(self._layers),
            sum(self._unchecked_passes.values()),
            total_calls,
            self._plans + 1,
            self._tokens,
            per_call / self._tokens / 2**10,
        )

    def _install_graph(self) -> None:
        if (
            env_flag("HALO_INKLING2_MINI_TRUNK_GRAPH", default=True)
            and self._tokens <= MAX_TOKENS
            and not any(layer.gradient_checkpointing for layer in self._layers)
        ):
            self._graph = TrunkGraph(self._backbone, self._layers)

    def on_train_end(self, args, state, control, **kwargs):
        if self._graph is not None:
            self._graph.remove()
            self._graph = None
        for hook in self._pass_hooks.values():
            hook.remove()
        self._pass_hooks.clear()
        self._pass_index.clear()
        if self._layers is not None:
            for layer in self._layers:
                layer.gradient_checkpointing = True
        for undo in self._undo:
            undo()
        self._undo = []
