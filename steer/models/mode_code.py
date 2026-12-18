"""ModeCode: learn only a low-dim code c; generate full tau/gamma via frozen projections.

    tau_raw   = tau0   + B_tau^T  c
    gamma_raw = gamma0 + B_gamma^T c

B_tau, B_gamma are frozen, seeded Gaussian, column-normalized projections mapping
R^d -> R^(sum_l intermediate_size). c is initialized at 0 -> exact no-op at start
(tau_raw=tau0, gamma_raw=gamma0 with gamma0 ~ N(0,1e-4)). Only c is trainable: the
headline memory claim is d in {16..256} numbers.
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from steer.models.taugate_modules import inverse_softplus


class ModeCode(nn.Module):
    def __init__(
        self,
        layer_indices: List[int],
        intermediate_size: int,
        code_dim: int,
        gamma_init_std: float,
        variant: str,
        proj_seed: int,
        device: str,
        basis: str = "random",
        basis_path: str = "",
    ) -> None:
        super().__init__()
        self.layer_indices = list(layer_indices)
        self.intermediate_size = intermediate_size
        self.code_dim = code_dim
        self.variant = variant
        self.use_threshold = variant in ("threshold_only", "threshold_gain")
        self.use_gain = variant in ("gain_only", "threshold_gain")
        self.n_layers = len(self.layer_indices)
        total = self.n_layers * intermediate_size

        # The single learnable object.
        self.c = nn.Parameter(torch.zeros(code_dim, device=device))

        if basis == "pca":
            b_tau, b_gamma = self._load_pca_basis(basis_path, code_dim, total)
        else:
            b_tau, b_gamma = self._random_basis(proj_seed, code_dim, total)
        self.register_buffer("B_tau", b_tau.to(device))
        self.register_buffer("B_gamma", b_gamma.to(device))

        # Frozen offsets. tau0 overwritten by calibration; gamma0 ~ N(0,std).
        self.register_buffer("tau0", torch.zeros(total, device=device))
        self.register_buffer(
            "gamma0", torch.randn(total, device=device) * gamma_init_std
        )

    @staticmethod
    def _random_basis(
        proj_seed: int, code_dim: int, total: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator(device="cpu").manual_seed(proj_seed)
        b_tau = torch.randn(code_dim, total, generator=g)
        b_gamma = torch.randn(code_dim, total, generator=g)
        # column-normalize so each output coordinate has unit-norm combiner.
        b_tau = b_tau / b_tau.norm(dim=0, keepdim=True).clamp_min(1e-8)
        b_gamma = b_gamma / b_gamma.norm(dim=0, keepdim=True).clamp_min(1e-8)
        return b_tau, b_gamma

    @staticmethod
    def _load_pca_basis(
        basis_path: str, code_dim: int, total: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load a learned PCA basis (rows = principal directions). The first
        `code_dim` rows are used; total (n_layers*intermediate) must match."""
        import numpy as np

        if not basis_path:
            raise ValueError("basis='pca' requires basis_path")
        data = np.load(basis_path)
        b_tau = torch.from_numpy(data["B_tau"]).float()
        b_gamma = torch.from_numpy(data["B_gamma"]).float()
        if b_tau.shape[1] != total or b_gamma.shape[1] != total:
            raise ValueError(
                f"pca basis total {b_tau.shape[1]} != expected {total} "
                "(layer subset / intermediate size mismatch)"
            )
        if b_tau.shape[0] < code_dim:
            raise ValueError(
                f"pca basis has {b_tau.shape[0]} components < code_dim {code_dim}"
            )
        return b_tau[:code_dim].contiguous(), b_gamma[:code_dim].contiguous()

    def set_threshold_from_percentile(
        self, percentiles: Dict[int, torch.Tensor]
    ) -> None:
        with torch.no_grad():
            parts = []
            for li in self.layer_indices:
                thr = percentiles[li].to(self.tau0.device)
                parts.append(inverse_softplus(thr))
            self.tau0.copy_(torch.cat(parts))

    def _generate(self) -> Tuple[torch.Tensor, torch.Tensor]:
        tau_all = self.tau0 + (self.c @ self.B_tau)
        gamma_all = self.gamma0 + (self.c @ self.B_gamma)
        return tau_all, gamma_all

    def generate_layer(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate (tau_raw, gamma_raw) for one layer; gradient flows to c."""
        i = self.layer_indices.index(layer_idx)
        d = self.intermediate_size
        sl = slice(i * d, (i + 1) * d)
        tau = self.tau0[sl] + (self.c @ self.B_tau[:, sl])
        gamma = self.gamma0[sl] + (self.c @ self.B_gamma[:, sl])
        return tau, gamma

    def per_layer(self) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        tau_all, gamma_all = self._generate()
        out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        d = self.intermediate_size
        for i, li in enumerate(self.layer_indices):
            sl = slice(i * d, (i + 1) * d)
            out[li] = (tau_all[sl], gamma_all[sl])
        return out

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [self.c]
