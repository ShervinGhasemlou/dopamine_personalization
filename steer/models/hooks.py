"""TauGateController: registers forward_pre_hooks on mlp.down_proj, owns the
trainable activation-mode params (TauGate per-layer, or ModeCode code), and runs
the calibration pass that initializes per-channel thresholds.
"""

import logging
from contextlib import contextmanager
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from steer.common.config import layer_indices, ModeCodeHP, TauGateHP
from steer.models.mode_code import ModeCode
from steer.models.taugate_modules import taugate_apply, TauGateParams

logger: logging.Logger = logging.getLogger(__name__)


class TauGateController:
    """Attach to a frozen model; modulate MLP intermediate activations.

    mode = "taugate"  -> per-layer trainable tau_raw/gamma_raw
    mode = "modecode" -> single trainable code c + frozen projections
    """

    def __init__(
        self,
        model: nn.Module,
        hp: TauGateHP,
        mode: str,
        device: str = "cuda",
    ) -> None:
        assert mode in ("taugate", "modecode")
        self.model = model
        self.hp = hp
        self.mode = mode
        self.device = device

        num_layers = len(model.model.layers)
        self.layer_indices: List[int] = layer_indices(num_layers, hp.layer_subset)
        inter = model.config.intermediate_size

        if mode == "taugate":
            self.params: nn.Module = TauGateParams(
                self.layer_indices, inter, hp.gamma_init_std, hp.variant, device
            )
        else:
            assert isinstance(hp, ModeCodeHP)
            self.params = ModeCode(
                self.layer_indices,
                inter,
                hp.code_dim,
                hp.gamma_init_std,
                hp.variant,
                hp.proj_seed,
                device,
                basis=hp.basis,
                basis_path=hp.basis_path,
            )
        self.use_threshold = self.params.use_threshold
        self.use_gain = self.params.use_gain

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._enabled = True
        self._modecode_cache: Optional[Dict[int, tuple]] = None

    # ----------------------------------------------------------------- hooks
    def _down_proj(self, layer_idx: int) -> nn.Module:
        return self.model.model.layers[layer_idx].mlp.down_proj

    def _make_hook(self, layer_idx: int):
        def hook(module, args):
            if not self._enabled:
                return None
            h = args[0]
            if self.mode == "taugate":
                tau_raw, gamma_raw = self.params.get(layer_idx)
            else:
                tau_raw, gamma_raw = self.params.generate_layer(layer_idx)
            h2 = taugate_apply(
                h,
                tau_raw,
                gamma_raw,
                s=self.hp.sharpness_s,
                alpha=self.hp.alpha,
                use_threshold=self.use_threshold,
                use_gain=self.use_gain,
            )
            return (h2,)

        return hook

    def attach(self) -> "TauGateController":
        if self._handles:
            return self
        for li in self.layer_indices:
            h = self._down_proj(li).register_forward_pre_hook(self._make_hook(li))
            self._handles.append(h)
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

    def set_enabled(self, val: bool) -> None:
        self._enabled = val

    # ----------------------------------------------------------- calibration
    @torch.no_grad()
    def calibrate(self, input_ids_batches: List[torch.Tensor]) -> None:
        """Compute per-channel percentile of |h| at each layer's down_proj input,
        over a few calibration batches, and set thresholds.
        """
        captured: Dict[int, List[torch.Tensor]] = {li: [] for li in self.layer_indices}
        cap_handles: List[torch.utils.hooks.RemovableHandle] = []

        def make_cap(li):
            def cap(module, args):
                h = args[0].detach()
                captured[li].append(h.reshape(-1, h.shape[-1]).float().cpu())
                return None

            return cap

        with self.disabled():
            for li in self.layer_indices:
                cap_handles.append(
                    self._down_proj(li).register_forward_pre_hook(make_cap(li))
                )
            for ids in input_ids_batches[: self.hp.calib_batches]:
                ids = ids.to(self.device)
                self.model(input_ids=ids)
            for h in cap_handles:
                h.remove()

        pct: Dict[int, torch.Tensor] = {}
        q = self.hp.tau_percentile / 100.0
        for li in self.layer_indices:
            allh = torch.cat(captured[li], dim=0).abs()  # [tokens, inter]
            # per-channel quantile across tokens
            pct[li] = torch.quantile(allh, q, dim=0)
        self.params.set_threshold_from_percentile(pct)
        logger.info(
            f"calibrated thresholds for {len(self.layer_indices)} layers "
            f"(percentile={self.hp.tau_percentile})"
        )

    # ------------------------------------------------------------- params I/O
    def trainable_parameters(self) -> List[nn.Parameter]:
        return self.params.trainable_parameters()

    @torch.no_grad()
    def export_modes(self):
        """Return concatenated learned (tau_raw, gamma_raw) over the hooked layers
        as CPU float numpy arrays (TauGate mode only). Used to collect per-user
        modes for PCA-basis fitting."""
        import numpy as np

        assert self.mode == "taugate", "export_modes is for TauGate controllers"
        taus, gammas = [], []
        for li in self.layer_indices:
            tau_raw, gamma_raw = self.params.get(li)
            taus.append(tau_raw.detach().float().cpu())
            gammas.append(gamma_raw.detach().float().cpu())
        tau = torch.cat(taus).numpy().astype(np.float32)
        gamma = torch.cat(gammas).numpy().astype(np.float32)
        return tau, gamma

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    @torch.no_grad()
    def mask_sparsity(self, input_ids: torch.Tensor) -> float:
        """Fraction of (token,channel) gate values > 0.5 on a batch, averaged."""
        fracs: List[float] = []
        cap: Dict[int, float] = {}
        handles = []

        def make_cap(li):
            def c(module, args):
                h = args[0]
                tau_raw, _ = (
                    self.params.get(li)
                    if self.mode == "taugate"
                    else self.params.generate_layer(li)
                )
                thr = torch.nn.functional.softplus(tau_raw)
                mask = torch.sigmoid(self.hp.sharpness_s * (h.abs() - thr))
                cap[li] = (mask > 0.5).float().mean().item()
                return None

            return c

        with self.disabled():
            for li in self.layer_indices:
                handles.append(
                    self._down_proj(li).register_forward_pre_hook(make_cap(li))
                )
            self.model(input_ids=input_ids.to(self.device))
            for h in handles:
                h.remove()
        fracs = list(cap.values())
        return float(sum(fracs) / max(1, len(fracs)))
