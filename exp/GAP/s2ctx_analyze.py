"""GAP: S2 baselines on the contextual task, paired vs Dopamine run through the same S2 code path (users 0-19 x seeds 0,1)
and vs S7's LoRA-r8 rows. python -m exp.GAP.s2ctx_analyze --db runs/GAP/s2ctx/s2ctx.db --s7 runs/S7/ctx.db --out results/GAP"""
import argparse, csv, sqlite3
from exp.common.stats import paired_bootstrap
ap = argparse.ArgumentParser(); ap.add_argument("--db"); ap.add_argument("--s7"); ap.add_argument("--out"); a = ap.parse_args()
c = sqlite3.connect(a.db)
D = {}
for m, lr, u, s, v, ce, tp in c.execute("select method,json_extract(hp_json,'$.lr'),user_id,seed,overall_acc_v2,eval_ce,trainable_params from runs where variant='s2ctx'"):
    if m == "dopamine" and abs(lr - 0.01) > 1e-9: m = f"dopamine_lr{lr:g}"
    D.setdefault(m, {})[(u, s)] = (v, ce, tp)
s7 = sqlite3.connect(a.s7)
for meth in ("lora_ttl", "steer_ttl", "icl8"):
    D["S7_" + meth] = {(u, s): (v, ce, None) for u, s, v, ce in s7.execute(
        "select user_id,seed,overall_acc_v2,eval_ce from runs where model='smollm2-360m' and variant='ctx' and method=? and user_id<20", (meth,))}
rows = []
for refname in [x for x in ("dopamine", "dopamine_lr0.03") if x in D]:
  ref = D[refname]
  for m, R in sorted(D.items()):
    ks = sorted(set(R) & set(ref))
    r = paired_bootstrap([R[k][0] for k in ks], [ref[k][0] for k in ks], strata=[k[1] for k in ks]) if m != refname else None
    rows.append(dict(ref=refname, method=m, n=len(ks), params=R[ks[0]][2] if ks else None, v2=sum(R[k][0] for k in ks) / len(ks),
                     eval_ce=sum(R[k][1] for k in ks) / len(ks), d_v2_vs_ref=r and r["diff"],
                     ci95_lo=r and r["ci95"][0], ci95_hi=r and r["ci95"][1]))
with open(f"{a.out}/s2ctx_vs_dopamine.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
