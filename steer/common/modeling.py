"""Load a frozen base model + tokenizer in fp32 for clean no-op behavior."""

import logging
import os
from typing import Tuple

import torch
from steer.common.config import ModelSpec
from transformers import AutoModelForCausalLM, AutoTokenizer

logger: logging.Logger = logging.getLogger(__name__)

# Offline: everything is in the local HF cache.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def load_frozen_model(
    spec: ModelSpec,
    device: str = "cuda",
) -> Tuple[torch.nn.Module, "AutoTokenizer"]:
    """Load model, move to device, freeze all params, eval mode.

    Small models load in fp32 (clean no-op test, avoids bf16 autocast issues).
    Large models load in the spec's dtype (bfloat16) with SDPA attention for
    memory/speed; the no-op still holds because the modulation multiplies by
    exactly 1.0 at init regardless of dtype.
    """
    path = spec.path
    dtype = getattr(torch, spec.dtype)
    logger.info(
        f"Loading {spec.name} from {path} (dtype={spec.dtype}, attn={spec.attn})"
    )
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=dtype,
        attn_implementation=spec.attn,
    )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def get_mlp_modules(model: torch.nn.Module):
    """Return the list of decoder-layer MLP submodules (Llama/Qwen2 compatible)."""
    return [layer.mlp for layer in model.model.layers]


def get_down_proj(mlp: torch.nn.Module) -> torch.nn.Module:
    return mlp.down_proj
