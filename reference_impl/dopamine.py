"""Dopamine: additive, per-user MLP-output modes on a frozen decoder.

Reference implementation of the manuscript operator, not recovered run code.
Supported layout: Transformers LlamaForCausalLM (including SmolLM2) and
Qwen2ForCausalLM. See README.md for the tested scope and unsupported features.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Sequence
import json

import torch
from torch import Tensor, nn
from safetensors import safe_open
from safetensors.torch import save_file


def read_mode_metadata(path: str | Path) -> dict:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        raw = handle.metadata() or {}
    if raw.get("format") != "dopamine-v1":
        raise ValueError("Not a Dopamine v1 mode checkpoint.")
    return json.loads(raw["description"])


class Dopamine(nn.Module):
    """Freeze the backbone and learn one [L, d] parameter tensor per user.

    Separate Parameter objects prevent Adam momentum from updating inactive
    users. Call optimizer.zero_grad(set_to_none=True) between training steps.
    Modes remain fp32 when the already-loaded backbone uses a lower precision.
    """

    def __init__(
        self,
        backbone: nn.Module,
        user_keys: Sequence[str],
        *,
        backbone_id: str,
        backbone_revision: str | None = None,
    ) -> None:
        super().__init__()
        if not user_keys or any(not isinstance(k, str) or not k for k in user_keys):
            raise ValueError("user_keys must contain nonempty strings.")
        if len(set(user_keys)) != len(user_keys):
            raise ValueError("user_keys must be unique.")
        if not backbone_id:
            raise ValueError("Supply the base model identifier or local path.")
        if getattr(backbone.config, "model_type", None) not in {"llama", "qwen2"}:
            raise ValueError("This implementation supports Llama/SmolLM2 and Qwen2.")
        if getattr(backbone, "_dopamine_attached", False):
            raise ValueError("A Dopamine adapter is already attached to this backbone.")
        devices = {p.device for p in backbone.parameters()}
        if len(devices) != 1 or next(iter(devices)).type == "meta":
            raise ValueError("Load the complete backbone on one CPU or GPU first.")
        if getattr(backbone, "is_gradient_checkpointing", False):
            raise ValueError("Disable gradient checkpointing before attaching Dopamine.")

        self.backbone = backbone.requires_grad_(False)
        self.backbone.eval()
        for parameter in self.backbone.parameters():
            parameter.grad = None
        self.user_keys = list(user_keys)
        self.user_to_index = {key: i for i, key in enumerate(user_keys)}
        self.backbone_id = backbone_id
        self.backbone_revision = backbone_revision
        layers = backbone.model.layers
        self.num_layers = len(layers)
        self.hidden_size = int(backbone.config.hidden_size)
        self.modes = nn.ParameterList([
            nn.Parameter(torch.zeros(
                self.num_layers, self.hidden_size,
                device=next(iter(devices)), dtype=torch.float32,
            ))
            for _ in user_keys
        ])
        self._active: ContextVar[Tensor | None] = ContextVar("dopamine_modes", default=None)
        self._handles = [
            layer.mlp.register_forward_hook(self._make_hook(i))
            for i, layer in enumerate(layers)
        ]
        self._closed = False
        backbone._dopamine_attached = True

    @property
    def parameters_per_user(self) -> int:
        return self.num_layers * self.hidden_size

    def train(self, mode: bool = True) -> "Dopamine":
        super().train(mode)
        # Freezing gradients alone does not disable dropout.
        self.backbone.eval()
        return self

    def _make_hook(self, layer_index: int):
        def add_mode(_module: nn.Module, _inputs: tuple, output: Tensor) -> Tensor:
            selected = self._active.get()
            if selected is None:
                return output
            if not isinstance(output, Tensor) or output.ndim != 3:
                raise ValueError("Expected an MLP output with shape [batch, tokens, width].")
            if output.shape[0] != selected.shape[0] or output.shape[-1] != self.hidden_size:
                raise ValueError("MLP output and selected user modes have incompatible shapes.")
            offset = selected[:, layer_index, :].to(device=output.device, dtype=output.dtype)
            # Out-of-place addition preserves the frozen computation's autograd graph.
            return output + offset[:, None, :]
        return add_mode

    def _indices(self, user_ids: Tensor | Sequence[int], batch_size: int) -> list[int]:
        ids = torch.as_tensor(user_ids)
        if ids.ndim != 1 or ids.numel() != batch_size:
            raise ValueError("Provide one user index per batch row.")
        if ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise TypeError("User indices must be integers.")
        values = ids.detach().cpu().tolist()
        if any(i < 0 or i >= len(self.modes) for i in values):
            raise IndexError("User index is outside the mode bank.")
        return values

    @contextmanager
    def _select(self, user_ids: Tensor | Sequence[int], batch_size: int):
        if self._closed:
            raise RuntimeError("This adapter was closed.")
        if getattr(self.backbone, "is_gradient_checkpointing", False):
            raise ValueError("Gradient checkpointing is unsupported by this hook implementation.")
        if self._active.get() is not None:
            raise RuntimeError("Nested calls on the same Dopamine instance are unsupported.")
        ids = self._indices(user_ids, batch_size)
        selected = torch.stack([self.modes[i] for i in ids], dim=0)
        token = self._active.set(selected)
        try:
            yield
        finally:
            self._active.reset(token)

    def forward(
        self,
        input_ids: Tensor,
        user_ids: Tensor | Sequence[int],
        attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
        **kwargs,
    ):
        if input_ids.ndim != 2 or input_ids.shape[0] == 0:
            raise ValueError("input_ids must have shape [nonempty batch, sequence].")
        if kwargs.get("past_key_values") is not None or kwargs.get("use_cache", False):
            raise ValueError("Use generate() for caching; forward() expects complete sequences.")
        kwargs["use_cache"] = False
        with self._select(user_ids, input_ids.shape[0]):
            return self.backbone(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels, **kwargs
            )

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        user_ids: Tensor | Sequence[int],
        attention_mask: Tensor,
        *,
        max_new_tokens: int = 32,
        use_cache: bool = True,
        **kwargs,
    ) -> Tensor:
        """Greedy decoding with fixed user-to-row assignment and a fresh cache.

        Left-pad unequal prompts. Beam search, cache reuse, continuous batching,
        and mode changes within a sequence are deliberately not implemented.
        """
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("input_ids and attention_mask must be matching 2-D tensors.")
        if not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
            raise ValueError("attention_mask must contain only zeros and ones.")
        if not bool(attention_mask[:, -1].all()):
            raise ValueError("For batched generation, use left padding.")
        if bool((attention_mask[:, 1:] < attention_mask[:, :-1]).any()):
            raise ValueError("Generation masks must have contiguous left padding.")
        if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer.")
        forbidden = {"past_key_values", "generation_config", "inputs_embeds",
                     "assistant_model", "constraints", "force_words_ids"}
        if forbidden.intersection(kwargs):
            raise ValueError("Unsupported generation configuration or external cache.")
        for key, value in (("do_sample", False), ("num_beams", 1),
                           ("num_beam_groups", 1), ("num_return_sequences", 1)):
            if key in kwargs and kwargs.pop(key) != value:
                raise ValueError(f"Only {key}={value} is supported.")
        self.backbone.eval()
        with self._select(user_ids, input_ids.shape[0]):
            return self.backbone.generate(
                input_ids=input_ids, attention_mask=attention_mask,
                max_new_tokens=max_new_tokens, use_cache=use_cache,
                do_sample=False, num_beams=1, num_beam_groups=1,
                num_return_sequences=1, **kwargs,
            )

    def _description(self) -> dict:
        return {
            "backbone_id": self.backbone_id,
            "backbone_revision": self.backbone_revision,
            "model_type": self.backbone.config.model_type,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "user_keys": self.user_keys,
            "insertion": "mlp_output_before_residual_add",
        }

    def save_modes(self, path: str | Path, *, storage_dtype: torch.dtype | None = None) -> None:
        """Save mode tensors and their identity, excluding backbone/optimizer weights."""
        if storage_dtype not in (None, torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError("Mode storage must use a floating-point dtype.")
        save_file(
            {f"user_{i}": mode.detach().to(device="cpu", dtype=storage_dtype or mode.dtype).contiguous()
             for i, mode in enumerate(self.modes)},
            str(path),
            metadata={"format": "dopamine-v1",
                      "description": json.dumps(self._description(), sort_keys=True)},
        )

    def load_modes(self, path: str | Path) -> None:
        description = read_mode_metadata(path)
        if description != self._description():
            raise ValueError("Checkpoint model identity, dimensions, or user ordering mismatch.")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {f"user_{i}" for i in range(len(self.modes))}:
                raise ValueError("Unexpected mode tensor keys.")
            values = [handle.get_tensor(f"user_{i}") for i in range(len(self.modes))]
        # Validate every tensor before mutating any mode.
        for mode, value in zip(self.modes, values):
            if value.shape != mode.shape or not value.is_floating_point():
                raise ValueError("Invalid mode tensor shape or dtype.")
            if not bool(torch.isfinite(value).all()):
                raise ValueError("Nonfinite mode values.")
        with torch.no_grad():
            for mode, value in zip(self.modes, values):
                mode.copy_(value)

    def close(self) -> None:
        """Remove hooks so the supplied backbone can be reused."""
        if self._closed:
            return
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.backbone._dopamine_attached = False
        self._closed = True


def causal_nll(logits: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
    """Per-sequence target NLL sums and counts, with causal shifting and -100 masking."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Expected logits [B,T,V] and labels [B,T].")
    targets = labels[:, 1:]
    losses = nn.functional.cross_entropy(
        logits[:, :-1].float().transpose(1, 2), targets,
        ignore_index=-100, reduction="none",
    )
    counts = (targets != -100).sum(dim=1)
    return losses.sum(dim=1), counts
