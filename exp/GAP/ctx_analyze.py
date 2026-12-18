"""GAP contextual-task tuned-lr Dopamine summary.
  python -m exp.GAP.ctx_analyze --gap runs/GAP/ctx/ctx.db --s7 runs/S7/ctx.db --out results/GAP
Val grid: users 100-111 seed 0 (mean v2 per lr). Test: tuned Dopamine (val-selected lr) vs S7 rows (variant ctx) on users 0-59 x
seeds 0,1, paired by (user, seed), strata = seed."""
import argparse, csv, json, sqlite3
from exp.common.stats import paired_bootstrap
ap = argparse.ArgumentParser(); ap.add_argument("--gap"); ap.add_argument("--s7"); ap.add_argument("--out"); a = ap.parse_args()
g = sqlite3.connect(a.gap); s7 = sqlite3.connect(a.s7)
val = [dict(model=m, lr=v.replace("ctx_doplr", ""), n=n, v2=x, eval_ce=ce) for m, v, n, x, ce in g.execute(
    "select model, variant, count(*), avg(overall_acc_v2), avg(eval_ce) from runs where user_id>=100 group by 1,2 order by 1,2")]
with open(f"{a.out}/ctx_doplr_val_grid.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(val[0])); w.writeheader(); w.writerows(val)
sel = {}
for r in val:
    if r["n"] >= 12 and (r["model"] not in sel or r["v2"] > sel[r["model"]]["v2"]): sel[r["model"]] = r
out = {"selected": sel, "tests": []}
def q(c, sql, args): return {(u, s): v for u, s, v in c.execute(sql, args)}
for m, r in sel.items():
    tuned = q(g, "select user_id, seed, overall_acc_v2 from runs where model=? and variant=? and user_id<60", (m, "ctx_doplr" + r["lr"]))
    if r["lr"] == "1e-2" or not tuned: continue
    for meth in ("steer_ttl", "lora_ttl", "icl8", "prompt32"):
        B = q(s7, "select user_id, seed, overall_acc_v2 from runs where model=? and variant='ctx' and method=? and user_id<60", (m, meth))
        ks = sorted(set(tuned) & set(B))
        if not ks: continue
        res = paired_bootstrap([tuned[k] for k in ks], [B[k] for k in ks], strata=[k[1] for k in ks])
        out["tests"].append(dict(model=m, a=f"steer_lr{r['lr']}", b=meth, **{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in res.items()}))
json.dump(out, open(f"{a.out}/ctx_doplr_summary.json", "w"), indent=1, default=str)
for t in out["tests"]: print(t["model"], t["a"], "-", t["b"], t.get("n"), round(t["mean_a"], 4), round(t["mean_b"], 4), round(t["diff"], 4), t["ci95"])
