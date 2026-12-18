"""Collect per-user learned TauGate modes (tau, gamma) for PCA-basis fitting.

Runs TauGate adaptation for each user (default grid config) and saves the
concatenated learned (tau_raw, gamma_raw) over the hooked layers to
results/modes/<task>_<model>/user_<id>.npz. These are the inputs to
scripts/fit_pca_basis.py.
"""

import argparse
import logging
import os

import numpy as np
from steer.common.config import (
    DataHP,
    ensure_dirs,
    MODELS,
    PRIMARY_MODEL,
    RESULTS_DIR,
    task_axes,
    TauGateHP,
    TrainHP,
)
from steer.common.modeling import load_frozen_model
from steer.data.synthetic_users import make_user_data
from steer.methods.supervised_ttl import adapt_controller
from steer.models.hooks import TauGateController

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger: logging.Logger = logging.getLogger("collect_modes")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=PRIMARY_MODEL)
    ap.add_argument("--task", default="format", choices=["format", "lexical"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-users", type=int, default=100)
    ap.add_argument("--n-train", type=int, default=20)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--layers", default="last25")
    ap.add_argument("--sharpness", type=float, default=3.0)
    ap.add_argument("--variant", default="threshold_gain")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ensure_dirs()
    out_dir = os.path.join(RESULTS_DIR, "modes", f"{args.task}_{args.model}")
    os.makedirs(out_dir, exist_ok=True)

    spec = MODELS[args.model]
    base, tok = load_frozen_model(spec, device=args.device)
    data = DataHP(n_users=args.n_users, n_train=args.n_train, seed=args.seed)
    train = TrainHP(steps=args.steps)
    hp = TauGateHP(
        layer_subset=args.layers,
        variant=args.variant,
        sharpness_s=args.sharpness,
        alpha=args.alpha,
    )

    for uid in range(args.n_users):
        ud = make_user_data(uid, data, n_train=args.n_train, task=args.task)
        ctrl = TauGateController(base, hp, mode="taugate", device=args.device)
        adapt_controller(
            base, tok, ctrl, ud.train_pairs, train, device=args.device, seed=args.seed
        )
        tau, gamma = ctrl.export_modes()
        np.savez(
            os.path.join(out_dir, f"user_{uid}.npz"),
            tau=tau,
            gamma=gamma,
        )
        ctrl.remove()
        if (uid + 1) % 10 == 0:
            logger.info(f"collected {uid + 1}/{args.n_users}")

    logger.info(f"wrote {args.n_users} mode files to {out_dir}")


if __name__ == "__main__":
    main()
