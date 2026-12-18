"""GAP: pooled LoRA at the extended-grid pick (lr 3e-5) on users 0-99 x seeds 0-2; own LoRA-r8 minus pooled (P2) and vs the
S1 pooled LoRA (lr 1e-4). python -m exp.GAP.pooled_retest -> runs/GAP/analysis/pooled_retest.csv"""
import csv, sqlite3
from exp.common.stats import paired_bootstrap
def q(db, sql): return {(u, s): v for u, s, v in sqlite3.connect(db).execute(sql)}
new = q("runs/GAP/pooled/results.db", "select user_id,seed,overall_acc_v2 from runs where variant='pooled_lr3e-5'")
old = q("runs/S1/pooled/results.db", "select user_id,seed,overall_acc_v2 from runs where variant='pooled_lr1e-4'")
own = q("runs/S1/matched/results.db", "select user_id,seed,overall_acc_v2 from runs where variant='matched' and method='lora_ttl' and json_extract(hp_json,'$.lora_r')=8")
rows = []
for name, A, B in (("own_lora8_minus_pooled_lr3e-5", own, new), ("pooled_lr3e-5_minus_pooled_lr1e-4", new, old)):
    ks = sorted(set(A) & set(B)); r = paired_bootstrap([A[k] for k in ks], [B[k] for k in ks], strata=[k[1] for k in ks])
    rows.append(dict(contrast=name, n=r["n"], mean_a=r["mean_a"], mean_b=r["mean_b"], diff=r["diff"], ci95_lo=r["ci95"][0], ci95_hi=r["ci95"][1]))
with open("runs/GAP/analysis/pooled_retest.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
