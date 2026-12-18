"""(8) Atypicality stratification: per-user gain of per-user adaptation over the pooled model vs user atypicality.
  python -m exp.S3.atypicality   -> results/S3/atypicality_<model>.csv + printed table
Atypicality measures (pre-registered):
  A1 = |user history mean rating - pooled-train mean rating| (pool mean from runs/S3/<model>/pool_labels.json)
  A2 = pooled model's MAE on the user's 16 history reviews (row field hist_mae of the pooled@0 cell)
Gain = acc(method) - acc(pooled same-family @0); methods: per-user from scratch (p1) and pooled-then-per-user (@60).
Strata: tertiles of each measure; 95% bootstrap CI of mean gain per tertile; Spearman rho over users.
"""

import csv
import json
import os

import numpy as np


def spearmanr(a, b, nperm=2000):
    """Spearman rho (average ranks) with a permutation p-value (no scipy on the Mac)."""
    def rk(x):
        x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
        for v in np.unique(x):
            m = x == v; r[m] = r[m].mean()
        return r
    ra, rb = rk(a), rk(b)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    rng = np.random.default_rng(0)
    null = np.array([np.corrcoef(ra, rng.permutation(rb))[0, 1] for _ in range(nperm)])
    return rho, float((np.sum(np.abs(null) >= abs(rho)) + 1) / (nperm + 1))


from exp.S3.aggregate import OUT, RUNS, load
from exp.common.stats import paired_bootstrap


def main():
    lines = []
    for model in ("smol", "qwen"):
        pl = json.load(open(os.path.join(RUNS, model, "pool_labels.json")))["pool_label_counts"]
        pool_mean = sum(int(k) * v for k, v in pl.items()) / sum(pl.values())
        recs = []
        for fam in ("dop", "lora"):
            if not os.path.isdir(os.path.join(RUNS, model, f"pooled_{fam}")):
                continue
            P0 = load(f"{model}/pooled_{fam}@0")
            for lab, cell in ((f"{fam}_per_user", f"{model}/p1_{fam}"), (f"{fam}_pooled+user", f"{model}/pooled_{fam}@60")):
                C = load(cell)
                us = sorted(set(P0) & set(C))
                if len(us) < 30:
                    continue
                a1 = np.array([abs(np.mean(P0[u]["hist"]) - pool_mean) for u in us])
                a2 = np.array([P0[u]["hist_mae"] for u in us])
                gain = np.array([C[u]["acc"] - P0[u]["acc"] for u in us])
                gmae = np.array([P0[u]["mae"] - C[u]["mae"] for u in us])  # positive = per-user better
                for mname, a in (("A1_|mean-pool|", a1), ("A2_pooled_hist_MAE", a2)):
                    rho, p = spearmanr(a, gain)
                    rho2, p2 = spearmanr(a, gmae)
                    q = np.quantile(a, [1 / 3, 2 / 3])
                    t = np.digitize(a, q, right=True)
                    for k in range(3):
                        m = t == k
                        b = paired_bootstrap(gain[m], np.zeros(m.sum()))
                        bm = paired_bootstrap(gmae[m], np.zeros(m.sum()))
                        r = {"model": model, "method": lab, "measure": mname, "tertile": k, "n": int(m.sum()),
                             "a_lo": float(a[m].min()), "a_hi": float(a[m].max()),
                             "gain_acc": b["diff"], "gain_acc_lo": b["ci95"][0], "gain_acc_hi": b["ci95"][1],
                             "gain_mae": bm["diff"], "gain_mae_lo": bm["ci95"][0], "gain_mae_hi": bm["ci95"][1],
                             "spearman_acc": rho, "spearman_acc_p": p, "spearman_mae": rho2, "spearman_mae_p": p2,
                             "n_total": len(us)}
                        recs.append(r)
                        lines.append(f"{model} {lab:18s} {mname:20s} T{k} n={r['n']:3d} [{r['a_lo']:.2f},{r['a_hi']:.2f}] "
                                     f"gain_acc {b['diff']:+.3f} [{b['ci95'][0]:+.3f},{b['ci95'][1]:+.3f}] "
                                     f"gain_mae {bm['diff']:+.3f} [{bm['ci95'][0]:+.3f},{bm['ci95'][1]:+.3f}] "
                                     f"rho_acc {rho:+.2f} (p={p:.3g}) rho_mae {rho2:+.2f} (p={p2:.3g})")
        if recs:
            with open(os.path.join(OUT, f"atypicality_{model}.csv"), "w") as f:
                w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
                w.writeheader()
                w.writerows(recs)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
