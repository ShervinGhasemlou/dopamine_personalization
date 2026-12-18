"""Validation selection (users 300-349) for P4 grids, pooled checkpoints and Amazon-LM grids.
  python -m exp.S3.select_val   -> prints tables, writes results/S3/val_*.csv and results/S3/selected.json
Rule (Appendices A.1 and C of the paper): rating = max mean acc, tie-break lower MAE then fewer steps; LM = min mean eval_ce.
Only configs with all 50 users are eligible.
"""

import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

RUNS = os.path.join(os.environ.get("DOPA_ROOT", "."), "runs", "S3")
OUT = os.path.join(os.environ.get("DOPA_ROOT", "."), "results", "S3")


def grid(pattern, key_fn):
    cfg = defaultdict(dict)
    for d in glob.glob(os.path.join(RUNS, pattern)):
        for f in glob.glob(os.path.join(d, "rows_*.jsonl")):
            for l in open(f):
                r = json.loads(l)
                cfg[key_fn(d, r)][r["user"]] = r
    return cfg


def summarize(cfg, metric_keys):
    rows = []
    for k, us in sorted(cfg.items()):
        rec = {"config": k, "n": len(us)}
        for m in metric_keys:
            rec[m] = float(np.mean([r[m] for r in us.values()]))
        rows.append(rec)
    return rows


def write(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def pick_rating(rows):
    ok = [r for r in rows if r["n"] == 50]
    if not ok:
        return None
    return sorted(ok, key=lambda r: (-round(r["acc"], 6), round(r["mae"], 6), r["steps"]))[0]


def main():
    sel = {}
    for meth in ("dop", "lora"):
        cfg = grid(f"val/p4_{meth}_lr*", lambda d, r: (r["lr"], r["step"]))
        rows = summarize(cfg, ["acc", "mae", "unparse", "eval_ce"])
        for r in rows:
            r["lr"], r["steps"] = r.pop("config")
        rows = [{"lr": r["lr"], "steps": r["steps"], **{k: v for k, v in r.items() if k not in ("lr", "steps")}} for r in rows]
        if rows:
            write(f"val_p4_{meth}.csv", rows)
            sel[f"p4_{meth}"] = pick_rating(rows)
            print(f"\nP4 {meth} (val 300-349)")
            for r in rows:
                print(r)
        for tag in ("smol", "qwen"):
            cfg = grid(f"val/pooled_{tag}_{meth}_lr*_s*",
                       lambda d, r: tuple(re.search(r"_lr([0-9e.-]+)_s(\d+)$", d).groups()))
            rows = summarize(cfg, ["acc", "mae", "unparse", "eval_ce"])
            rows = [{"lr": float(r["config"][0]), "steps": int(r["config"][1]),
                     **{k: v for k, v in r.items() if k != "config"}} for r in rows]
            if rows:
                write(f"val_pooled_{tag}_{meth}.csv", rows)
                sel[f"pooled_{tag}_{meth}"] = pick_rating(rows)
                print(f"\npooled {tag} {meth}")
                for r in rows:
                    print(r)
        cfg = grid(f"lmval/{meth}_lr*", lambda d, r: (r["lr"], r["step"]))
        rows = summarize(cfg, ["eval_ce", "generic_ce"])
        rows = [{"lr": r["config"][0], "steps": r["config"][1], **{k: v for k, v in r.items() if k != "config"}}
                for r in rows]
        if rows:
            write(f"val_lm_{meth}.csv", rows)
            ok = [r for r in rows if r["n"] == 50]
            sel[f"lm_{meth}"] = min(ok, key=lambda r: r["eval_ce"]) if ok else None
            print(f"\nLM {meth}")
            for r in rows:
                print(r)
    base = grid("lmval/base", lambda d, r: 0)
    if base:
        print("\nLM frozen val CE", np.mean([r["eval_ce"] for r in base[0].values()]), len(base[0]))
    for k in ("major_user", "major_global"):
        g = grid(f"val/{k}", lambda d, r: 0)
        if g:
            print(k, "val acc", np.mean([r["acc"] for r in g[0].values()]), "mae", np.mean([r["mae"] for r in g[0].values()]))
    json.dump(sel, open(os.path.join(OUT, "selected.json"), "w"), indent=1)
    print("\nSELECTED", json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()
