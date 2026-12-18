"""TauGate activation-mode op and per-layer trainable parameters.

Op applied to the MLP intermediate activation h = up_proj(x) * silu(gate_proj(x)),
which is exactly the input to mlp.down_proj:

    thr  = softplus(tau_raw)                       # per-channel threshold
    mask = sigmoid(s * (|h| - thr))                # soft gate, in (0,1)
    gain = tanh(gamma_raw)                          # per-channel gain, in (-1,1)
    h'   = h * (1 + alpha * gain * mask)

With gamma_raw ~ 0 the modulation vanishes -> exact no-op (the hard gate).
"""

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_softplus(y: torch.Tensor) -> torch.Tensor:
    """x such that softplus(x) = y, for y > 0."""
    y = y.clamp_min(1e-4)
    return torch.log(torch.expm1(y))


def taugate_apply(
    h: torch.Tensor,
    tau_raw: torch.Tensor,
    gamma_raw: torch.Tensor,
    s: float,
    alpha: float,
    use_threshold: bool = True,
    use_gain: bool = True,
) -> torch.Tensor:
    """Apply the TauGate op to intermediate activation h: [..., intermediate].

    Mode params (tau_raw/gamma_raw) are kept in fp32 for stable optimization even
    when h is bf16; we compute the multiplier in fp32 and cast back to h.dtype so
    the downstream projection receives the model's native dtype.
    """
    hf = h.float()
    if use_threshold:
        thr = F.softplus(tau_raw)
        mask = torch.sigmoid(s * (hf.abs() - thr))
    else:
        mask = torch.ones((), dtype=hf.dtype, device=hf.device)
    gain = torch.tanh(gamma_raw) if use_gain else torch.ones_like(gamma_raw)
    out = hf * (1.0 + alpha * gain * mask)
    return out.to(h.dtype)


class TauGateParams(nn.Module):
    """Per-layer trainable tau_raw / gamma_raw vectors.

    Keyed by decoder layer index. `tau_raw` initialized from per-channel
    activation percentiles (set by the controller's calibration pass);
    `gamma_raw` initialized ~ N(0, gamma_init_std) so the op starts near no-op.
    """

    def __init__(
        self,
        layer_indices: List[int],
        intermediate_size: int,
        gamma_init_std: float,
        variant: str,
        device: str,
    ) -> None:
        super().__init__()
        self.layer_indices = list(layer_indices)
        self.intermediate_size = intermediate_size
        self.variant = variant
        self.use_threshold = variant in ("threshold_only", "threshold_gain")
        self.use_gain = variant in ("gain_only", "threshold_gain")

        self.tau_raw = nn.ParameterDict()
        self.gamma_raw = nn.ParameterDict()
        for li in self.layer_indices:
            key = str(li)
            # default threshold ~0 (softplus(0)=ln2); overwritten by calibration
            tau = torch.zeros(intermediate_size, device=device)
            gam = torch.randn(intermediate_size, device=device) * gamma_init_std
            self.tau_raw[key] = nn.Parameter(tau, requires_grad=self.use_threshold)
            self.gamma_raw[key] = nn.Parameter(gam, requires_grad=self.use_gain)

    def set_threshold_from_percentile(
        self, percentiles: Dict[int, torch.Tensor]
    ) -> None:
        with torch.no_grad():
            for li, thr in percentiles.items():
                self.tau_raw[str(li)].copy_(
                    inverse_softplus(thr.to(self.tau_raw[str(li)].device))
                )

    def trainable_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        if self.use_threshold:
            params += [self.tau_raw[str(li)] for li in self.layer_indices]
        if self.use_gain:
            params += [self.gamma_raw[str(li)] for li in self.layer_indices]
        return params

    def get(self, layer_idx: int):
        return self.tau_raw[str(layer_idx)], self.gamma_raw[str(layer_idx)]
