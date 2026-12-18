"""Analytic, deterministic FLOP / byte accounting for the efficiency reframing.

Pure functions of a ModelSpec plus a small hyperparameter dict — no torch / numpy
and no GPU. These are the single source of truth for every "per-FLOP" and
"per-byte" claim in the report, so they are intentionally simple and auditable.

Conventions
-----------
* A matmul of shape (m, k) x (k, n) costs ~2*m*k*n FLOPs (one multiply + one add).
  Per token (m = 1) a (k, n) projection costs 2*k*n.
* "non-embedding params" counts only the per-layer transformer weights (attention
  + MLP projections); embeddings / LM head are excluded because they dominate
  parameter count on small models but not the per-token compute we care about.
* Backward depth: with activation modes only on a contiguous top slice of layers,
  the backward pass only needs to traverse from the LM head down to the shallowest
  adapted layer. That fraction is a genuine on-device advantage (less retained
  activation memory, cheaper backward) and is what `backward_depth_fraction`
  returns.
"""

from __future__ import annotations

from typing import Dict, Optional

from steer.common.config import DTYPE_BYTES, layer_indices, ModelSpec


# ---------------------------------------------------------------------------
# Parameter / forward accounting
# ---------------------------------------------------------------------------
def attn_params_per_layer(spec: ModelSpec) -> int:
    """q/k/v/o projections, approximated as 4 * hidden^2 (ignores GQA shrink)."""
    h = spec.hidden_size
    return 4 * h * h


def mlp_params_per_layer(spec: ModelSpec) -> int:
    """gate_proj + up_proj + down_proj = 3 * hidden * intermediate."""
    return 3 * spec.hidden_size * spec.intermediate_size


def non_embedding_params(spec: ModelSpec) -> int:
    per_layer = attn_params_per_layer(spec) + mlp_params_per_layer(spec)
    return per_layer * spec.num_layers


def base_forward_flops_per_token(spec: ModelSpec) -> float:
    """~2 * non-embedding params (the standard 2N rule); excludes attention's
    sequence-quadratic term, which is negligible at the short lengths here."""
    return 2.0 * non_embedding_params(spec)


# ---------------------------------------------------------------------------
# Backward depth (the on-device adaptation advantage)
# ---------------------------------------------------------------------------
def backward_depth_fraction(spec: ModelSpec, layer_subset: str) -> float:
    """Fraction of decoder layers the backward pass must traverse to reach the
    shallowest adapted layer. last25 -> 0.25, all -> 1.0, middle50 -> 0.75."""
    idxs = layer_indices(spec.num_layers, layer_subset)
    shallowest = min(idxs)
    return (spec.num_layers - shallowest) / spec.num_layers


# ---------------------------------------------------------------------------
# Adaptation (test-time training) cost
# ---------------------------------------------------------------------------
def adaptation_flops(
    spec: ModelSpec,
    method: str,
    steps: int,
    tokens_per_step: int,
    layer_subset: str = "last25",
) -> float:
    """steps * tokens/step * fwd_flops * (1 + 2 * backward_depth_frac).

    Mode methods (taugate/modecode) only backward through the adapted top slice;
    full-model adapters (lora/ia3) backward through everything (frac = 1.0).
    """
    fwd = base_forward_flops_per_token(spec)
    if method in ("taugate_ttl", "modecode_ttl"):
        bdf = backward_depth_fraction(spec, layer_subset)
    else:
        bdf = 1.0
    return float(steps) * float(tokens_per_step) * fwd * (1.0 + 2.0 * bdf)


# ---------------------------------------------------------------------------
# Added inference cost per generated token
# ---------------------------------------------------------------------------
def adapter_inference_flops_per_token(
    method: str,
    spec: ModelSpec,
    hp: Optional[Dict] = None,
) -> float:
    """Extra FLOPs/token a deployed adapter adds above the frozen base forward.

    * taugate/modecode: ~8 elementwise ops per hooked channel (|h|, compare,
      sigmoid, scale, add); tau/gamma are precomputed (modecode materialized once).
    * lora (unmerged): two extra matmuls per target module per layer.
    * lora (merged): 0, but the merge bakes one user into the weights and blocks
      multi-tenant batching.
    * ia3: one elementwise rescale per gated vector.
    """
    h, inter, L = spec.hidden_size, spec.intermediate_size, spec.num_layers
    hp = hp or {}
    if method in ("taugate_ttl", "modecode_ttl"):
        subset = hp.get("subset", hp.get("layers", "last25"))
        n_hooked = len(layer_indices(L, subset))
        return 8.0 * inter * n_hooked
    if method in ("lora_ttl_unmerged", "lora_unmerged"):
        r = int(hp.get("lora_r", 8))
        # sum over targets of (in+out): q,k,v,o -> 8h ; gate,up -> 2(h+inter) ;
        # down -> (inter+h)  == 11h + 3*inter
        per_layer = 2.0 * r * (11 * h + 3 * inter)
        return per_layer * L
    if method in ("lora_ttl", "lora_merged"):
        return 0.0
    if method == "ia3_ttl":
        # rescale k, v (~h each) and the feedforward intermediate (inter)
        return float((2 * h + inter) * L)
    return 0.0


def mode_materialization_flops(spec: ModelSpec, hp: Dict) -> float:
    """One-time ModeCode cost to expand the code c -> (tau, gamma):
    two (1 x code_dim) x (code_dim x total) matmuls."""
    subset = hp.get("subset", hp.get("layers", "last25"))
    n_hooked = len(layer_indices(spec.num_layers, subset))
    total = n_hooked * spec.intermediate_size
    return 4.0 * float(hp.get("code_dim", 64)) * float(total)


# ---------------------------------------------------------------------------
# Storage / transmission
# ---------------------------------------------------------------------------
def delta_storage_bytes(params: int, dtype: str = "fp16") -> int:
    """Per-user delta size = stored params * dtype bytes.

    For ModeCode the stored object is the code (code_dim numbers), so pass
    code_dim as `params`; for LoRA pass the trainable-param count.
    """
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unknown dtype {dtype}")
    return int(params) * DTYPE_BYTES[dtype]


def storage_to_serve_n(params: int, n_users: int, dtype: str = "fp16") -> int:
    return delta_storage_bytes(params, dtype) * int(n_users)
