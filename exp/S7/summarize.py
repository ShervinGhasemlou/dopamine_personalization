"""S7 summaries: per-cell means (CSV) and paired differences vs Dopamine with 95% bootstrap CIs.

python -m exp.S7.summarize --db runs/S7/ctx.db --variant ctx --out results/S7/ctx
Cell = (model, method, hp). Paired comparisons use (user, seed) units present for both methods (inner join);
the n of each comparison is reported. Bootstrap: exp.common.stats.paired_bootstrap (10,000, stratified by seed).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
from collections import defaultdict

import numpy as np

from exp.common.stats import paired_bootstrap

METRICS = ["overall_acc_v2", "overall_acc", "format_acc_v2", "eval_ce", "oracle_reach_v2", "oracle_acc_v1"]


def cell_name(method, hp):
    if method == "prompt32":
        return f"prompt32(lr={hp.get('lr')})"
    return method


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--variant", default="ctx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="steer_ttl")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    q = (f"SELECT model, method, hp_json, user_id, seed, {', '.join(METRICS)}, axis_v2_json, metrics_json "
         "FROM runs WHERE variant=?")
    data = defaultdict(dict)  # (model, cell) -> {(u,s): row}
    for r in con.execute(q, (a.variant,)):
        model, method, hp = r[0], r[1], json.loads(r[2])
        m = dict(zip(METRICS, r[5:5 + len(METRICS)]))
        ax = json.loads(r[5 + len(METRICS)] or "{}")
        for k, v in ax.items():
            m[f"v2_{k}"] = v
        mj = json.loads(r[-1] or "{}")
        for c, v in (mj.get("per_cat_v2") or {}).items():
            m[f"v2_cat_{c}"] = v
        data[(model, cell_name(method, hp))][(r[3], r[4])] = m
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    keys = sorted({k for d in data.values() for row in d.values() for k in row})
    with open(a.out + "_cells.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "cell", "n_units", "n_users", "seeds"] + keys)
        for (model, cell), d in sorted(data.items()):
            units = sorted(d)
            row = [model, cell, len(units), len({u for u, _ in units}), "|".join(map(str, sorted({s for _, s in units})))]
            for k in keys:
                vals = [d[x].get(k) for x in units if d[x].get(k) is not None]
                row.append(f"{np.mean(vals):.4f}" if vals else "")
            wr.writerow(row)
    with open(a.out + "_paired.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "a", "b", "metric", "n_units", "n_users", "mean_a", "mean_b", "diff_a_minus_b",
                     "ci95_lo", "ci95_hi", "p_boot"])
        models = sorted({m for m, _ in data})
        for model in models:
            if (model, a.ref) not in data:
                continue
            ref = data[(model, a.ref)]
            for (mm, cell), d in sorted(data.items()):
                if mm != model or cell == a.ref:
                    continue
                units = sorted(set(ref) & set(d))
                if len(units) < 2:
                    continue
                for metric in ("overall_acc_v2", "overall_acc", "eval_ce"):
                    pa = [ref[x][metric] for x in units]
                    pb = [d[x][metric] for x in units]
                    if any(v is None for v in pa + pb):
                        continue
                    r = paired_bootstrap(pa, pb, strata=[s for _, s in units])
                    wr.writerow([model, a.ref, cell, metric, r["n"], len({u for u, _ in units}), f"{r['mean_a']:.4f}",
                                 f"{r['mean_b']:.4f}", f"{r['diff']:+.4f}", f"{r['ci95'][0]:+.4f}",
                                 f"{r['ci95'][1]:+.4f}", f"{r['p_boot']:.4f}"])
    if not a.quiet:
        print(open(a.out + "_cells.csv").read())
        print(open(a.out + "_paired.csv").read())


if __name__ == "__main__":
    main()
