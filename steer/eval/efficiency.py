"""Efficiency reframing: turn a method's aggregated metrics into the on/off-device
cost-effectiveness numbers that the report leads with.

Single source of truth used by both `scripts/plot_results.py` and the report. All
inputs are plain dicts (DB rows / aggregated means) so this module has no torch /
numpy / GPU dependency — only `eval.flops` and `common.config`.

Two quality numerators (see METRICS.md):
  * Δnll = base_ce − method_ce   (held-out CE reduction, primary)
  * Δacc = method_overall_acc − base_overall_acc   (generation-accuracy gain)

Both are divided by every Section-A/B/C cost to produce the per-param, per-byte,
per-FLOP, per-second and per-stored-byte leaderboards.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional

from steer.common.config import ModelSpec
from steer.eval import flops

_EPS = 1e-12


def _f(x) -> float:
    """Coerce to float, mapping None/missing to nan."""
    if x is None:
        return float("nan")
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _ratio(num: float, den: float) -> float:
    """num/den, returning nan when the denominator is non-positive or unknown."""
    if den is None or not math.isfinite(den) or den <= 0:
        return float("nan")
    if not math.isfinite(num):
        return float("nan")
    return num / den


def stored_params(method: str, hp: Dict, trainable_params: float) -> float:
    """What actually has to be stored / transmitted per user.

    ModeCode only ships the code (code_dim numbers); everyone else ships the full
    trainable delta.
    """
    if method == "modecode_ttl":
        return float(hp.get("code_dim", 64))
    return _f(trainable_params)


@dataclass
class CostLedger:
    trainable_params: float = float("nan")
    optimizer_bytes: float = float("nan")
    peak_mem_bytes: float = float("nan")
    adapt_seconds: float = float("nan")
    adapt_flops: float = float("nan")
    backward_depth_fraction: float = float("nan")
    inference_flops_per_token: float = float("nan")
    mode_materialization_flops: float = float("nan")
    stored_params: float = float("nan")
    delta_bytes_fp32: float = float("nan")
    delta_bytes_fp16: float = float("nan")
    delta_bytes_int8: float = float("nan")


@dataclass
class EfficiencyRow:
    method: str
    n: float = float("nan")
    base_ce: float = float("nan")
    method_ce: float = float("nan")
    dnll: float = float("nan")
    base_acc: float = float("nan")
    method_acc: float = float("nan")
    dacc: float = float("nan")
    kl_drift: float = float("nan")
    generic_ce_delta: float = float("nan")
    cost: CostLedger = field(default_factory=CostLedger)
    # quality-per-cost (filled by _fill_ratios), one block per numerator
    ratios: Dict[str, float] = field(default_factory=dict)

    def flat(self) -> Dict[str, float]:
        out: Dict[str, float] = {
            "method": self.method,
            "n": self.n,
            "base_ce": self.base_ce,
            "method_ce": self.method_ce,
            "dnll": self.dnll,
            "base_acc": self.base_acc,
            "method_acc": self.method_acc,
            "dacc": self.dacc,
            "kl_drift": self.kl_drift,
            "generic_ce_delta": self.generic_ce_delta,
        }
        for k, v in asdict(self.cost).items():
            out[f"cost.{k}"] = v
        out.update(self.ratios)
        return out


def _fill_ratios(row: EfficiencyRow) -> None:
    c = row.cost
    denoms = {
        "per_param": c.trainable_params,
        "per_optbyte": c.optimizer_bytes,
        "per_adaptflop": c.adapt_flops,
        "per_second": c.adapt_seconds,
        "per_storedbyte_fp16": c.delta_bytes_fp16,
        "per_storedbyte_fp32": c.delta_bytes_fp32,
    }
    for num_name, num in (("dnll", row.dnll), ("dacc", row.dacc)):
        for den_name, den in denoms.items():
            row.ratios[f"{num_name}_{den_name}"] = _ratio(num, den)
    # safe-efficiency: quality bought per unit of damage
    row.ratios["dnll_per_kl"] = _ratio(row.dnll, row.kl_drift)
    row.ratios["dnll_per_genericregress"] = _ratio(
        row.dnll, max(0.0, row.generic_ce_delta)
    )
    row.ratios["dacc_per_kl"] = _ratio(row.dacc, row.kl_drift)


def compute_row(
    method: str,
    metrics: Dict,
    base_metrics: Dict,
    spec: ModelSpec,
    hp: Dict,
    steps: int,
    tokens_per_step: int,
) -> EfficiencyRow:
    """Build the full efficiency row for one method given its aggregated metrics
    and the matching base aggregate (same model / task / n_train / user set).
    """
    base_ce = _f(base_metrics.get("eval_ce"))
    method_ce = _f(metrics.get("eval_ce"))
    base_acc = _f(base_metrics.get("overall_acc"))
    method_acc = _f(metrics.get("overall_acc"))

    params = _f(metrics.get("trainable_params"))
    sp = stored_params(method, hp, params)
    subset = hp.get("subset", hp.get("layers", "last25"))

    is_mode = method in ("taugate_ttl", "modecode_ttl")
    cost = CostLedger(
        trainable_params=params,
        optimizer_bytes=_f(metrics.get("optimizer_bytes")),
        peak_mem_bytes=_f(metrics.get("peak_mem_bytes")),
        adapt_seconds=_f(metrics.get("adapt_seconds")),
        adapt_flops=flops.adaptation_flops(
            spec, method, steps, tokens_per_step, subset
        ),
        backward_depth_fraction=(
            flops.backward_depth_fraction(spec, subset) if is_mode else 1.0
        ),
        inference_flops_per_token=flops.adapter_inference_flops_per_token(
            method, spec, hp
        ),
        mode_materialization_flops=(
            flops.mode_materialization_flops(spec, hp)
            if method == "modecode_ttl"
            else 0.0
        ),
        stored_params=sp,
        delta_bytes_fp32=float(flops.delta_storage_bytes(int(sp), "fp32"))
        if math.isfinite(sp)
        else float("nan"),
        delta_bytes_fp16=float(flops.delta_storage_bytes(int(sp), "fp16"))
        if math.isfinite(sp)
        else float("nan"),
        delta_bytes_int8=float(flops.delta_storage_bytes(int(sp), "int8"))
        if math.isfinite(sp)
        else float("nan"),
    )

    row = EfficiencyRow(
        method=method,
        n=_f(metrics.get("n")),
        base_ce=base_ce,
        method_ce=method_ce,
        dnll=base_ce - method_ce,
        base_acc=base_acc,
        method_acc=method_acc,
        dacc=method_acc - base_acc,
        kl_drift=_f(metrics.get("kl_drift")),
        generic_ce_delta=_f(metrics.get("generic_ce_delta")),
        cost=cost,
    )
    _fill_ratios(row)
    return row


def serve_n_storage(
    stored_params_count: float, n_users: int, dtype: str = "fp16"
) -> float:
    if not math.isfinite(stored_params_count):
        return float("nan")
    return float(flops.storage_to_serve_n(int(stored_params_count), n_users, dtype))
