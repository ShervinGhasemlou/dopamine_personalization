"""GAP synthetic P4 + pooled-extension summary.
  python -m exp.GAP.p4_analyze --p4db runs/GAP/p4syn/results.db --s1db runs/S1/matched/results.db --pooled runs/GAP/pooled/results.db --s1pooled runs/S1/pooled/results.db --out results/GAP
Selection rule (pre-registered P4): highest mean v2 overall accuracy on validation users 100-129 seed 0; ties -> lower eval CE.
Test: paired on users 0-99 seed 0 vs S1 matched rows (default protocol) and vs the other method's selected config."""
import argparse, csv, json, os, sqlite3
import numpy as np
from exp.common.stats import paired_bootstrap

ap = argparse.ArgumentParser()
for k in ("p4db", "s1db", "pooled", "s1pooled", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def rows(db, where, args=()):
    c = sqlite3.connect(db)
    return {(u, s): (v, ce) for u, s, v, ce in c.execute(
        f"select user_id, seed, overall_acc_v2, eval_ce from runs where {where}", args)}


c = sqlite3.connect(a.p4db)
grid = []
for (var,) in c.execute("select distinct variant from runs where variant like 'p4val_%'"):
    kind, lr, st = var.split("_")[1], var.split("_lr")[1].split("_st")[0], int(var.rsplit("_st", 1)[1])
    r = rows(a.p4db, "variant=? and method!='base'", (var,))
    v = [x[0] for x in r.values()]; ce = [x[1] for x in r.values()]
    grid.append(dict(kind=kind, lr=lr, steps=st, n=len(v), v2=float(np.mean(v)), eval_ce=float(np.mean(ce))))
grid.sort(key=lambda g: (g["kind"], float(g["lr"]), g["steps"]))
with open(f"{a.out}/p4syn_val_grid.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(grid[0])); w.writeheader(); w.writerows(grid)
sel = {}
for kind in ("steer", "lora"):
    g = [x for x in grid if x["kind"] == kind and x["n"] >= 30]
    if g:
        sel[kind] = max(g, key=lambda x: (round(x["v2"], 6), -x["eval_ce"]))
out = {"selected_on_val": sel, "tests": {}}
m = {"steer": "steer_ttl", "lora": "lora_ttl"}
default = {k: rows(a.s1db, "variant='matched' and method=? " + (" and json_extract(hp_json,'$.lora_r')=8" if k == "lora" else ""), (m[k],)) for k in m}
test = {}
for k, s in sel.items():
    var = f"p4test_{k}_lr{s['lr']}_st{s['steps']}"
    test[k] = rows(a.p4db, "variant=? and method!='base'", (var,))
    if not test[k] and float(s["lr"]) == (1e-2 if k == "steer" else 5e-4) and s["steps"] == 60:
        test[k] = default[k]
def cmp(name, A, B):
    ks = sorted(set(A) & set(B))
    if not ks: return
    r = paired_bootstrap([A[x][0] for x in ks], [B[x][0] for x in ks], strata=[x[1] for x in ks])
    out["tests"][name] = {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in r.items()}
for k in test:
    cmp(f"{k}_tuned_minus_default", test[k], default[k])
if "steer" in test and "lora" in test:
    cmp("steer_tuned_minus_lora_tuned", test["steer"], test["lora"])
    cmp("steer_default_minus_lora_tuned", default["steer"], test["lora"])
# pooled extension (val 100-129): S1 grid + GAP extension
pv = []
for db in (a.s1pooled, a.pooled):
    for var, meth, n, v in sqlite3.connect(db).execute(
            "select variant, method, count(*), avg(overall_acc_v2) from runs where variant like 'pooledval_%' group by 1,2"):
        pv.append(dict(variant=var, method=meth, n=n, v2=v, src=db))
out["pooled_val_grid"] = pv
json.dump(out, open(f"{a.out}/p4syn_summary.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
