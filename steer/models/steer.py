"""Additive residual-stream steering modes (a higher-capacity alternative to the
multiplicative TauGate gate).

Where TauGate multiplicatively re-weights the MLP intermediate (which lowers CE
but does not change the argmax token), a steering mode *adds* a learned per-layer
vector to the MLP output, i.e. directly shifts the residual stream that determines
the logits. This is the learned, per-user analogue of activation-steering vectors.

Two parameterizations, both no-ops at init (bias = 0) and both multi-tenant
batchable (per-row additive broadcast):
  * "steer"      : a full per-layer bias b_l in R^hidden (hidden * n_layers params)
  * "steercode"  : a low-dim code c in R^d expanded by a frozen projection
"""

from contextlib import contextmanager
from typing import List

import torch
import torch.nn as nn


class SteerParams(nn.Module):
    def __init__(
        self,
        layer_indices: List[int],
        hidden_size: int,
        device: str,
        code_dim: int = 0,
        proj_seed: int = 1234,
        basis: str = "random",
        basis_path: str = "",
    ) -> None:
        super().__init__()
        self.layer_indices = list(layer_indices)
        self.hidden = hidden_size
        self.code_dim = code_dim
        total = len(self.layer_indices) * hidden_size
        if code_dim > 0:
            self.c = nn.Parameter(torch.zeros(code_dim, device=device))
            if basis == "pca":
                import numpy as np

                if not basis_path:
                    raise ValueError("basis='pca' requires basis_path")
                B = torch.from_numpy(np.load(basis_path)["B_steer"]).float()
                if B.shape[1] != total:
                    raise ValueError(
                        f"pca basis total {B.shape[1]} != expected {total}"
                    )
                if B.shape[0] < code_dim:
                    raise ValueError(
                        f"pca basis has {B.shape[0]} comps < code_dim {code_dim}"
                    )
                B = B[:code_dim].contiguous()
            else:
                g = torch.Generator(device="cpu").manual_seed(proj_seed)
                B = torch.randn(code_dim, total, generator=g)
                B = B / B.norm(dim=0, keepdim=True).clamp_min(1e-8)
            self.register_buffer("B", B.to(device))
        else:
            self.b = nn.Parameter(torch.zeros(total, device=device))

    def bias(self, layer_idx: int) -> torch.Tensor:
        i = self.layer_indices.index(layer_idx)
        d = self.hidden
        sl = slice(i * d, (i + 1) * d)
        if self.code_dim > 0:
            return self.c @ self.B[:, sl]
        return self.b[sl]

    @torch.no_grad()
    def export_vector(self):
        """Concatenated steering vector over hooked layers, CPU float32 numpy
        (full mode only; used to collect modes for PCA-basis fitting)."""
        import numpy as np

        parts = [self.bias(li).detach().float().cpu() for li in self.layer_indices]
        return torch.cat(parts).numpy().astype(np.float32)

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [self.c] if self.code_dim > 0 else [self.b]


class SteerController:
    """Attach learned additive steering to a frozen model via post-hooks on each
    adapted layer's mlp.down_proj output."""

    def __init__(
        self,
        model: nn.Module,
        layer_indices: List[int],
        hidden_size: int,
        device: str = "cuda",
        code_dim: int = 0,
        alpha: float = 1.0,
        basis: str = "random",
        basis_path: str = "",
    ) -> None:
        self.model = model
        self.layer_indices = list(layer_indices)
        self.device = device
        self.alpha = alpha
        self.code_dim = code_dim
        self.params = SteerParams(
            self.layer_indices,
            hidden_size,
            device,
            code_dim=code_dim,
            basis=basis,
            basis_path=basis_path,
        )
        self.mode = "steercode" if code_dim > 0 else "steer"
        self.use_threshold = False
        self.use_gain = True
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._enabled = True

    def _down_proj(self, li: int) -> nn.Module:
        return self.model.model.layers[li].mlp.down_proj

    def _make_hook(self, li: int):
        def hook(module, args, output):
            if not self._enabled:
                return None
            b = self.params.bias(li).to(output.dtype)
            return output + self.alpha * b

        return hook

    def attach(self) -> "SteerController":
        if self._handles:
            return self
        for li in self.layer_indices:
            self._handles.append(
                self._down_proj(li).register_forward_hook(self._make_hook(li))
            )
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    @contextmanager
    def disabled(self):
        prev = self._enabled
        self._enabled = False
        try:
            yield
        finally:
            self._enabled = prev

    def calibrate(self, *_args, **_kw) -> None:  # additive modes need no calibration
        return None

    def trainable_parameters(self) -> List[nn.Parameter]:
        return self.params.trainable_parameters()

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def export_modes(self):
        return self.params.export_vector()
