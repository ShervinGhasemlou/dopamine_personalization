"""Fit a PCA basis from collected full-steer vectors (for compressed steercode).

Reads results/steer_modes/<task>_<model>/user_*.npz (saved by run_steer
--save-modes) and writes B_steer [max_dim, total] to
results/pca_basis/steer_<task>_<model>.npz, consumable by SteerParams(basis=pca).
"""

import argparse
import glob
import logging
import os

import numpy as np
from steer.common.config import ensure_dirs, PRIMARY_MODEL, RESULTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger: logging.Logger = logging.getLogger("fit_steer_pca")


def _pca(mat: np.ndarray, max_dim: int):
    mat = np.nan_to_num(mat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mean = mat.mean(axis=0)
    centered = mat - mean
    gram = centered @ centered.T
    w, u = np.linalg.eigh(gram)
    order = np.argsort(w)[::-1]
    w = np.clip(w[order], 0.0, None)
    u = u[:, order]
    sv = np.sqrt(w)
    k = max(1, int(min(max_dim, np.count_nonzero(sv > 1e-8))))
    comps = np.zeros((k, centered.shape[1]), dtype=np.float64)
    for i in range(k):
        comps[i] = centered.T @ u[:, i] / sv[i]
        n = np.linalg.norm(comps[i])
        if n > 1e-12:
            comps[i] /= n
    return comps.astype(np.float32), mean.astype(np.float32), sv[:k].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=PRIMARY_MODEL)
    ap.add_argument("--task", default="format", choices=["format", "lexical"])
    ap.add_argument("--max-dim", type=int, default=256)
    args = ap.parse_args()
    ensure_dirs()
    d = os.path.join(RESULTS_DIR, "steer_modes", f"{args.task}_{args.model}")
    files = sorted(glob.glob(os.path.join(d, "user_*.npz")))
    if not files:
        raise SystemExit(f"no steer modes in {d}; run run_steer --save-modes first")
    mat = np.stack([np.load(f)["steer"] for f in files], axis=0)
    logger.info(f"stacked steer {mat.shape} from {len(files)} users")
    B, mean, sv = _pca(mat, args.max_dim)
    out_dir = os.path.join(RESULTS_DIR, "pca_basis")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"steer_{args.task}_{args.model}.npz")
    np.savez(out, B_steer=B, steer_mean=mean, singular_values=sv)
    var = sv**2
    evr = np.cumsum(var) / var.sum() if var.sum() > 0 else var
    for k in (16, 32, 64, 128, 256):
        if k <= len(evr):
            logger.info(f"d={k:4d}  steer EVR={evr[k - 1]:.3f}")
    logger.info(f"wrote {out}  (B_steer {B.shape})")


if __name__ == "__main__":
    main()
