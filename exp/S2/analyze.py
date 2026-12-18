"""S2 analysis (Mac or box). python -m exp.S2.analyze select|test [--runs runs/S2] [--out results/S2]

select: validation grids (users 100-129, seed 0) -> results/S2/val_grid.csv, results/S2/selected.json
        rule: max mean v2 overall accuracy; ties -> lower mean eval CE -> smaller lr/alpha. Edge flags reported.
test:   test rows (variant test*) -> results/S2/test_table.csv, results/S2/paired_vs_dopamine.json
        paired bootstrap (exp.common.stats, 10,000 resamples over users, stratified by seed) vs Dopamine rows of the
        SAME process family (S2's own dopamine@1e-2 run), on the intersection of (user, seed).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sqlite3
from collections import defaultdict

import numpy as np

from exp.common.stats import paired_bootstrap


def rows(dbs, where):
    out = []
    for db in dbs:
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        q = (f"select method, hp_json, user_id, seed, overall_acc, overall_acc_v2, eval_ce, trainable_params, "
             f"adapt_seconds, metrics_json, oracle_reach_v2, variant, model || '/' || task from runs where {where}")
        for r in c.execute(q):
            d = dict(zip(["method", "hp", "user", "seed", "v1", "v2", "ce", "params", "secs", "m", "reach",
                          "variant", "task"], r))
            if d["method"] in ("stylevector", "contrast_all"):
                d["method"] = f"{d['method']}_{json.loads(d['hp']).get('neg', 'self')}"
            out.append(d)
        c.close()
    return out


def key_of(r):
    h = json.loads(r["hp"])
    if r["method"].startswith("stylevector"):
        return f"{r['method']}:L{h['layer']}:a{h['alpha']:g}:{h['pos_mode']}"
    if r["method"].startswith("contrast_all"):
        return f"{r['method']}:a{h['alpha']:g}"
    return f"{r['method']}@{h['lr']:g}"


def cmd_select(a):
    dbs = [d for d in glob.glob(os.path.join(a.runs, "val*.db"))]
    R = rows(dbs, "variant='val'")
    g = defaultdict(list)
    for r in R:
        g[(r["task"], key_of(r))].append(r)
    grid = []
    for (task, k), rs in sorted(g.items()):
        obj = "v2" if task.endswith("format") else "v1"  # synthetic: v2 style accuracy; Amazon: exact-match accuracy
        grid.append({"task": task, "config": k, "method": rs[0]["method"], "n": len(rs),
                     "v1": np.mean([r["v1"] for r in rs]),
                     "v2": np.mean([r[obj] for r in rs]), "ce": np.mean([r["ce"] for r in rs])})
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "val_grid.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(grid[0]))
        w.writeheader()
        for x in grid:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()})
    sel = {}
    fam = defaultdict(list)
    for x in grid:
        fam[(x["task"], x["method"])].append(x)
    for (task, m), xs in fam.items():
        nmax = max(x["n"] for x in xs)
        full = [x for x in xs if x["n"] == nmax]
        if not full:
            continue

        def num(x):
            return float(x["config"].split("@")[1]) if "@" in x["config"] else float(x["config"].split(":a")[1].split(":")[0])

        best = sorted(full, key=lambda x: (-round(x["v2"], 6), round(x["ce"], 6), num(x)))[0]
        vals = sorted({num(x) for x in full})
        sel[f"{task}|{m}"] = {"n_users": nmax, "objective": "v2" if task.endswith("format") else "acc", "config": best["config"], "v2": best["v2"], "ce": best["ce"], "n_configs": len(full),
                  "n_incomplete": len(xs) - len(full), "edge": num(best) in (vals[0], vals[-1]) and len(vals) > 1}
    json.dump(sel, open(os.path.join(a.out, "selected.json"), "w"), indent=1)
    print(json.dumps(sel, indent=1))


def cmd_test(a):
    dbs = [d for d in glob.glob(os.path.join(a.runs, "test*.db"))]
    R = rows(dbs, "variant like 'test%'")
    g = defaultdict(dict)
    meta = {}
    for r in R:
        k = (r["task"], key_of(r))
        g[k][(r["user"], r["seed"])] = r
        meta[k] = r
    out, paired = [], {}
    for (task, k), d in sorted(g.items()):
        ref_key = [kk for kk in g if kk[0] == task and kk[1] == a.ref][0] if any(
            kk[0] == task and kk[1] == a.ref for kk in g) else None
        rs = list(d.values())
        mj = [json.loads(r["m"]) for r in rs]
        row = {"task": task, "config": k, "n": len(rs), "seeds": ",".join(sorted({str(r["seed"]) for r in rs})),
               "params": rs[0]["params"], "v1": np.mean([r["v1"] for r in rs]) if rs[0]["v1"] is not None else None,
               "v2": np.mean([r["v2"] for r in rs]) if rs[0]["v2"] is not None else None,
               "ce": np.mean([r["ce"] for r in rs]),
               "argmax_agree": np.mean([m.get("argmax_agreement") for m in mj]) if mj[0].get("argmax_agreement") is not None else None,
               "adapt_s": np.mean([r["secs"] or 0 for r in rs])}
        for mk in ("rating_mae", "unparseable_rate"):
            if mj[0].get(mk) is not None:
                row[mk] = np.mean([m[mk] for m in mj])
        if ref_key and ref_key[1] != k:
            ref = g[ref_key]
            ks = sorted(set(d) & set(ref))
            for met in (["v2", "v1", "ce"] if task.endswith("format") else ["v1", "ce"]):
                av = [d[x][met] for x in ks]
                bv = [ref[x][met] for x in ks]
                if None in av or None in bv:
                    continue
                pb = paired_bootstrap(av, bv, [x[1] for x in ks])
                paired[f"{task}|{k}|{met}"] = pb
                row[f"d_{met}"] = pb["diff"]
                row[f"ci_{met}"] = f"[{pb['ci95'][0]:+.4f}, {pb['ci95'][1]:+.4f}]"
                row["n_paired"] = pb["n"]
        out.append(row)
    os.makedirs(a.out, exist_ok=True)
    fields = sorted({f for r in out for f in r}, key=lambda f: list(out[0]).index(f) if f in out[0] else 99)
    with open(os.path.join(a.out, "test_table.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for x in out:
            w.writerow({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in x.items()})
    json.dump(paired, open(os.path.join(a.out, "paired_vs_dopamine.json"), "w"), indent=1)
    for x in out:
        print({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in x.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "test"])
    ap.add_argument("--runs", default="runs/S2")
    ap.add_argument("--out", default="results/S2")
    ap.add_argument("--ref", default="dopamine@0.01")
    a = ap.parse_args()
    {"select": cmd_select, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
