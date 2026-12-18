"""Aggregate S3 rows (in runs/S3) into tables with paired bootstrap CIs.
  python -m exp.S3.aggregate  (run from the repository root; writes results/S3/*.csv and prints markdown)
Cells are directories <model>/<cell>/rows_*.jsonl; a row is (user, step). For multi-checkpoint cells, the step to use is
given in the cell spec 'dir@step'. Pairing: inner join on user; n reported per comparison.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sqlite3
import sys

import numpy as np

from exp.common.stats import paired_bootstrap

ROOT = os.environ.get("DOPA_ROOT", ".")
RUNS = os.path.join(ROOT, "runs/S3")
OUT = os.path.join(ROOT, "results/S3")
METRICS = ["acc", "mae", "mae_orig", "unparse", "eval_ce", "generic_ce"]


def load(cell: str, lr=None):
    d, _, step = cell.partition("@")
    rows = {}
    for f in glob.glob(os.path.join(RUNS, d, "rows_*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if step and r["step"] != int(step):
                continue
            if lr is not None and abs(r.get("lr", 0) - lr) > 1e-12:
                continue
            rows[r["user"]] = r
    return rows


def summ(rows, users=None):
    us = sorted(rows if users is None else [u for u in users if u in rows])
    out = {"n": len(us)}
    for m in METRICS:
        v = [rows[u].get(m) for u in us]
        v = [x for x in v if x is not None]
        out[m] = float(np.mean(v)) if v else None
    return out


def paired(A, B, metric, users=None):
    us = sorted(set(A) & set(B) if users is None else set(A) & set(B) & set(users))
    a = [A[u][metric] for u in us]
    b = [B[u][metric] for u in us]
    if not us or any(x is None for x in a + b):
        return None
    return paired_bootstrap(a, b)


def archive(model, task="amazon_rating"):
    con = sqlite3.connect(f"file:{ROOT}/archive/real.db?mode=ro&immutable=1", uri=True)
    q = ("select method, coalesce(json_extract(hp_json,'$.lora_r'),''), count(*), avg(json_extract(metrics_json,'$.overall_acc')),"
         " avg(json_extract(metrics_json,'$.rating_mae')), avg(eval_ce) from runs where model=? and json_extract(hp_json,'$.task')=?"
         " group by 1,2")
    return {(m, r): dict(n=n, acc=a, mae_orig=mae, eval_ce=ce) for m, r, n, a, mae, ce in con.execute(q, (model, task))}


def fmt(x, nd=4):
    return "NA" if x is None else f"{x:.{nd}f}"


def table(title, cells, ref, metrics=("acc", "mae", "unparse", "eval_ce"), users=None, csv_name=None):
    """cells: list of (label, rows). ref: label of the reference cell for paired diffs."""
    R = dict(cells)
    lines = [f"\n### {title}\n", "| cell | n | " + " | ".join(metrics) + " | " +
             " | ".join(f"d_{m} vs {ref} [95% CI] (n)" for m in metrics[:2]) + " |",
             "|---" * (2 + len(metrics) + 2) + "|"]
    recs = []
    for lab, rows in cells:
        s = summ(rows, users)
        diffs = []
        for m in metrics[:2]:
            if lab == ref:
                diffs.append("-")
                continue
            p = paired(rows, R[ref], m, users)
            diffs.append("NA" if p is None else f"{p['diff']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] ({p['n']})")
            if p:
                s[f"d_{m}"] = p["diff"]; s[f"d_{m}_lo"] = p["ci95"][0]; s[f"d_{m}_hi"] = p["ci95"][1]; s[f"d_{m}_n"] = p["n"]
        lines.append(f"| {lab} | {s['n']} | " + " | ".join(fmt(s.get(m)) for m in metrics) + " | " + " | ".join(diffs) + " |")
        recs.append({"cell": lab, **s})
    if csv_name:
        os.makedirs(OUT, exist_ok=True)
        keys = sorted({k for r in recs for k in r}, key=lambda k: (k != "cell", k))
        with open(os.path.join(OUT, csv_name), "w") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(recs)
    return "\n".join(lines)


if __name__ == "__main__":
    import importlib
    spec = importlib.import_module("exp.S3.report_spec")
    print(spec.build(sys.modules[__name__]))
