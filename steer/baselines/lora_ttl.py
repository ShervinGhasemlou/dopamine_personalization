"""LoRA-TTL baseline: peft LoraConfig on attn + MLP projections."""

from typing import Tuple

import torch
from steer.baselines._peft_common import LORA_TARGETS
from steer.common.config import TrainHP
from peft import get_peft_model, LoraConfig, TaskType

NAME = "lora_ttl"


def make_lora_model(base_model: torch.nn.Module, hp: TrainHP) -> torch.nn.Module:
    cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=hp.lora_r,
        lora_alpha=hp.lora_alpha,
        lora_dropout=0.0,
        target_modules=LORA_TARGETS,
        bias="none",
    )
    return get_peft_model(base_model, cfg)
