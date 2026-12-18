"""Paired statistics for the rebuttal (rules in Section 5.3 and Appendix A.3 of the paper).

Unit = the user. Every comparison is paired on the same (user, seed) units. Resampling: users with replacement,
stratified by seed (within each seed stratum draw n_s users from that stratum), 10,000 resamples, percentile CIs.

  paired_bootstrap(a, b, strata=None, n_boot=10000, seed=0)
      -> mean_a, mean_b, diff (= mean of a-b), ci95, ci90, p_boot (two-sided), n, n_per_stratum
  tost(a, b, delta, strata=None, ...)
      -> paired_bootstrap(...) + equivalent (90% CI of the paired difference inside [-delta, +delta], i.e. TOST at 0.05)
  paired_from_db(conn, sql_a, sql_b)  -> aligned arrays from two SELECT user_id, seed, value queries (inner join)

Example (P1 parity, v2, matched users 0-99 x seeds 0-2):
  a, b, s = paired_from_db(conn, "SELECT user_id, seed, overall_acc_v2 FROM runs WHERE method='steer_ttl' ...",
                                 "SELECT user_id, seed, overall_acc_v2 FROM runs WHERE method='lora_ttl' AND ...")
  tost(a, b, delta=0.02, strata=s)
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def _boot_means(d: np.ndarray, strata: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    total = np.zeros(n_boot)
    for s in np.unique(strata):
        ds = d[strata == s]
        idx = rng.integers(0, len(ds), size=(n_boot, len(ds)))
        total += ds[idx].sum(axis=1)
    return total / len(d)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], strata: Optional[Sequence] = None, n_boot: int = 10000,
                     seed: int = 0) -> Dict:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("a and b must be equal-length 1-D, non-empty (paired units)")
    if np.isnan(a).any() or np.isnan(b).any():
        raise ValueError("NaN in inputs; drop units explicitly and report it")
    st = np.zeros(len(a), dtype=int) if strata is None else np.asarray(strata)
    d = a - b
    bm = _boot_means(d, st, n_boot, np.random.default_rng(seed))
    p = 2 * min((bm <= 0).mean(), (bm >= 0).mean())
    return {
        "n": int(len(d)),
        "n_per_stratum": {str(k): int((st == k).sum()) for k in np.unique(st)},
        "mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(d.mean()),
        "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
        "ci90": [float(np.percentile(bm, 5)), float(np.percentile(bm, 95))],
        "p_boot": float(min(1.0, p)), "n_boot": n_boot, "boot_seed": seed,
    }


def tost(a: Sequence[float], b: Sequence[float], delta: float, strata: Optional[Sequence] = None,
         n_boot: int = 10000, seed: int = 0) -> Dict:
    r = paired_bootstrap(a, b, strata, n_boot, seed)
    lo, hi = r["ci90"]
    r.update({"delta": delta, "equivalent": bool(lo > -delta and hi < delta)})
    return r


def paired_from_db(conn, sql_a: str, sql_b: str, params_a: Tuple = (), params_b: Tuple = ()):
    """Inner-join two (user_id, seed, value) queries on (user_id, seed). Returns (a, b, seeds, keys)."""
    A = {(int(u), int(s)): v for u, s, v in conn.execute(sql_a, params_a)}
    B = {(int(u), int(s)): v for u, s, v in conn.execute(sql_b, params_b)}
    keys = sorted(k for k in A if k in B and A[k] is not None and B[k] is not None)
    a = np.array([A[k] for k in keys], dtype=float)
    b = np.array([B[k] for k in keys], dtype=float)
    return a, b, np.array([k[1] for k in keys]), keys


if __name__ == "__main__":  # self-test
    rng = np.random.default_rng(1)
    x = rng.normal(0.87, 0.1, 300)
    y = x + rng.normal(0.004, 0.01, 300)
    st = np.repeat([0, 1, 2], 100)
    r = tost(x, y, 0.02, st)
    assert r["equivalent"] and r["ci90"][0] < r["diff"] < r["ci90"][1], r
    r2 = tost(x, x + 0.05, 0.02, st)
    assert not r2["equivalent"] and abs(r2["diff"] + 0.05) < 1e-12, r2
    print("stats self-test ok", r)
