"""IA3-TTL baseline: peft IA3Config (learned rescaling vectors)."""

import torch
from steer.baselines._peft_common import IA3_FF, IA3_TARGETS
from steer.common.config import TrainHP
from peft import get_peft_model, IA3Config, TaskType

NAME = "ia3_ttl"


def make_ia3_model(base_model: torch.nn.Module, hp: TrainHP) -> torch.nn.Module:
    cfg = IA3Config(
        task_type=TaskType.CAUSAL_LM,
        target_modules=IA3_TARGETS,
        feedforward_modules=IA3_FF,
    )
    return get_peft_model(base_model, cfg)
