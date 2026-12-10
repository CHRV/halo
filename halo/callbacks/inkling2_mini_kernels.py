"""Installs Inkling-2-Mini's Triton kernels on the trained model before the first step and removes them after the
last."""

from transformers import TrainerCallback

from halo.models.families.inkling2_mini_kernels import apply_inkling2_mini_kernels


class Inkling2MiniKernelsCallback(TrainerCallback):
    """Installing at train begin, once the adapters are attached, lets the LoRA kernels see the PEFT linears."""

    def __init__(self) -> None:
        self._undo: list = []

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if model is not None and not self._undo:
            self._undo = apply_inkling2_mini_kernels(model)

    def on_train_end(self, args, state, control, **kwargs):
        for undo in self._undo:
            undo()
        self._undo = []
