"""HARD GATE: verify TauGate (gamma~0) and ModeCode (c=0) are no-ops vs the base.

Loads the model in fp32, attaches each method initialized to its no-op point,
calibrates thresholds, and compares logits to the frozen base on a batch of
prompts. Requires max|delta logits| < 1e-3 for both. If this fails the
implementation is dirty and no experiment should be run.
"""

import argparse
import logging
import sys

import torch
from steer.common.config import ModeCodeHP, MODELS, PRIMARY_MODEL, TauGateHP
from steer.common.modeling import load_frozen_model
from steer.common.textbatch import build_lm_batch
from steer.models.hooks import TauGateController

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True
)
logger: logging.Logger = logging.getLogger("noop_test")

PROMPTS = [
    "Tell me about the ocean.",
    "What should I know about gravity?",
    "Give me an overview of the violin.",
    "Tell me about honeybees.",
    "Explain how volcanoes work.",
    "Describe the immune system.",
    "What is photosynthesis?",
    "Give me an overview of glaciers.",
]

TOL = 1e-3


@torch.no_grad()
def _logits(model, batch):
    return model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
    ).logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=PRIMARY_MODEL)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    spec = MODELS[args.model]
    model, tok = load_frozen_model(spec, device=args.device)
    batch = build_lm_batch(
        tok, [(p, "x") for p in PROMPTS], max_len=64, device=args.device
    )
    calib = [batch["input_ids"]]

    base_logits = _logits(model, batch).float()

    results = {}

    # The no-op point of the op is gamma = 0 (tanh(0)=0 -> zero modulation), which
    # must reduce to the identity regardless of thresholds. We therefore test at
    # gamma_init_std = 0 (TauGate) and c = 0 with gamma0 = 0 (ModeCode). This is a
    # strict cleanliness check on the implementation, not a check of the training
    # init (which uses a tiny random gamma to break symmetry).

    # --- TauGate (threshold_gain, gamma = 0 exactly) ---
    tg = TauGateController(
        model, TauGateHP(gamma_init_std=0.0), mode="taugate", device=args.device
    )
    tg.attach()
    tg.calibrate(calib)
    tg_logits = _logits(model, batch).float()
    results["taugate"] = float((tg_logits - base_logits).abs().max())
    tg.remove()

    # --- ModeCode (c = 0, gamma0 = 0 exactly) ---
    mc = TauGateController(
        model, ModeCodeHP(gamma_init_std=0.0), mode="modecode", device=args.device
    )
    mc.attach()
    mc.calibrate(calib)
    mc_logits = _logits(model, batch).float()
    results["modecode"] = float((mc_logits - base_logits).abs().max())
    mc.remove()

    # base must be restored after removing hooks
    restored = float((_logits(model, batch).float() - base_logits).abs().max())

    logger.info("=" * 60)
    logger.info(f"model               : {args.model}")
    logger.info(f"max|d logits| TauGate : {results['taugate']:.3e}")
    logger.info(f"max|d logits| ModeCode: {results['modecode']:.3e}")
    logger.info(f"max|d logits| restore : {restored:.3e}")
    logger.info(f"tolerance           : {TOL:.1e}")
    logger.info("=" * 60)
    print("=" * 60)
    print(f"NOOP model={args.model}")
    print(f"max|d logits| TauGate  = {results['taugate']:.3e}")
    print(f"max|d logits| ModeCode = {results['modecode']:.3e}")
    print(f"max|d logits| restore  = {restored:.3e}")
    print(f"tolerance              = {TOL:.1e}")
    print("=" * 60)

    ok = results["taugate"] < TOL and results["modecode"] < TOL and restored < TOL
    if ok:
        logger.info("NO-OP GATE: PASS")
        sys.exit(0)
    logger.error("NO-OP GATE: FAIL — implementation is dirty, fix before experiments")
    sys.exit(1)


if __name__ == "__main__":
    main()
