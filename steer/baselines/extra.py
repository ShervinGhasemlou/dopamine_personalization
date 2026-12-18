"""Extra PEFT baselines for the reviewer-requested comparison: prompt-tuning,
prefix-tuning (via peft), and BitFit (train only bias/norm parameters)."""

from __future__ import annotations

from typing import List

import torch
from steer.common.config import TrainHP
from peft import get_peft_model, PrefixTuningConfig, PromptTuningConfig, TaskType


def make_prompt_model(base_model: torch.nn.Module, n_virtual_tokens: int = 16):
    cfg = PromptTuningConfig(
        task_type=TaskType.CAUSAL_LM, num_virtual_tokens=n_virtual_tokens
    )
    return get_peft_model(base_model, cfg)


def make_prefix_model(base_model: torch.nn.Module, n_virtual_tokens: int = 16):
    cfg = PrefixTuningConfig(
        task_type=TaskType.CAUSAL_LM, num_virtual_tokens=n_virtual_tokens
    )
    return get_peft_model(base_model, cfg)


class BitFitController:
    """BitFit-style baseline: unfreeze only bias and normalization parameters.

    On Llama/Qwen the projection layers have no bias, so this reduces to tuning the
    RMSNorm gains (and attention biases where present)---a faithful BitFit analogue
    for modern decoder LLMs. Not a no-op at init, but starts at the base values.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.mode = "bitfit"
        self.use_threshold = False
        self.use_gain = True
        self._params: List[torch.nn.Parameter] = []
        self._orig: dict = {}
        for name, p in model.named_parameters():
            if ("bias" in name) or ("norm" in name.lower()) or ("ln" in name.lower()):
                self._orig[name] = p.detach().clone()
                p.requires_grad_(True)
                self._params.append(p)

    def attach(self):
        return self

    def calibrate(self, *_a, **_k):
        return None

    def trainable_parameters(self) -> List[torch.nn.Parameter]:
        return self._params

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self._params)

    def remove(self) -> None:
        # restore base values and refreeze so the shared backbone is untouched
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if name in self._orig:
                    p.copy_(self._orig[name])
                    p.requires_grad_(False)
        self._orig = {}
        self._params = []
