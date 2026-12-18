"""Fit a PCA basis from collected per-user TauGate modes.

Reads results/modes/<task>_<model>/user_*.npz, stacks the per-user tau and gamma
deviations, and computes the top-d principal directions for each. Saves
B_tau / B_gamma (rows = principal directions, shape [max_dim, total]) plus the
means to results/pca_basis/<task>_<model>.npz, consumable by ModeCode(basis=pca).
"""

import argparse
import glob
import logging
import os

import numpy as np
from steer.common.config import ensure_dirs, PRIMARY_MODEL, RESULTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger: logging.Logger = logging.getLogger("fit_pca")


def _pca_components(mat: np.ndarray, max_dim: int):
    """Return (components [k, D], mean [D], singular_values [k]). Rows of
    components are the top-k principal directions of the centered rows of `mat`
    ([N, D]).

    Computed via the N x N Gram matrix (N << D here, N=#users, D=#params), which
    is both far cheaper and numerically far more robust than a wide SVD (the
    LAPACK gesdd driver fails to converge on 100 x 20480 inputs).
    """
    mat = np.nan_to_num(mat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mean = mat.mean(axis=0)
    centered = mat - mean
    gram = centered @ centered.T  # [N, N], symmetric PSD
    w, u = np.linalg.eigh(gram)  # ascending eigenvalues
    order = np.argsort(w)[::-1]
    w = np.clip(w[order], 0.0, None)
    u = u[:, order]
    sv = np.sqrt(w)
    k = int(min(max_dim, np.count_nonzero(sv > 1e-8)))
    k = max(k, 1)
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
    modes_dir = os.path.join(RESULTS_DIR, "modes", f"{args.task}_{args.model}")
    files = sorted(glob.glob(os.path.join(modes_dir, "user_*.npz")))
    if not files:
        raise SystemExit(f"no mode files in {modes_dir}; run collect_modes first")

    taus, gammas = [], []
    for f in files:
        d = np.load(f)
        taus.append(d["tau"])
        gammas.append(d["gamma"])
    tau_mat = np.stack(taus, axis=0)
    gamma_mat = np.stack(gammas, axis=0)
    logger.info(
        f"stacked tau {tau_mat.shape}, gamma {gamma_mat.shape} from {len(files)} users"
    )

    b_tau, tau_mean, tau_sv = _pca_components(tau_mat, args.max_dim)
    b_gamma, gamma_mean, gamma_sv = _pca_components(gamma_mat, args.max_dim)

    out_dir = os.path.join(RESULTS_DIR, "pca_basis")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{args.task}_{args.model}.npz")
    np.savez(
        out,
        B_tau=b_tau,
        B_gamma=b_gamma,
        tau_mean=tau_mean,
        gamma_mean=gamma_mean,
        tau_singular_values=tau_sv,
        gamma_singular_values=gamma_sv,
    )

    # explained-variance summary at the swept code dims
    def evr(sv):
        var = sv**2
        return (np.cumsum(var) / var.sum()) if var.sum() > 0 else var

    tev, gev = evr(tau_sv), evr(gamma_sv)
    for d in (16, 32, 64, 128, 256):
        if d <= len(tev):
            logger.info(
                f"d={d:4d}  tau EVR={tev[d - 1]:.3f}  gamma EVR={gev[d - 1]:.3f}"
            )
    logger.info(f"wrote {out}  (B_tau {b_tau.shape}, B_gamma {b_gamma.shape})")


if __name__ == "__main__":
    main()
