"""Summarize code re-optimization TEST runs (val-selected lr=1, 60 steps, k=64) from runs/S4/code_reopt_test_mac*.db,
paired vs the full trained mode ('full' rows of runs/S4/pca_project.db). -> results/S4/code_reopt_test.csv"""
import glob, sqlite3
import numpy as np
from exp.common.stats import paired_bootstrap
D = {}
for db in sorted(glob.glob("runs/S4/code_reopt_test_mac*.db")):
    for v, u, a1, a2, ce in sqlite3.connect(db).execute("select variant,user_id,overall_acc,overall_acc_v2,eval_ce from runs"):
        D.setdefault(v, {})[u] = (a1, a2, ce)
full = {u: (a1, a2, ce) for u, a1, a2, ce in sqlite3.connect("runs/S4/pca_project.db").execute(
    "select user_id,overall_acc,overall_acc_v2,eval_ce from runs where variant='full'")}
D["full"] = full
out = ["variant,ref,n_users,v1,v2,eval_ce,ref_v2,d_v2,ci95_lo,ci95_hi"]
users = set.intersection(*[set(D[v]) for v in D if v != "full"]) & set(full)
us = sorted(users)
for v, ref in [("orig_k64_lr1_s60", "full"), ("mean_k64_lr1_s60", "full"), ("orig_k64_lr1_s60", "mean_k64_lr1_s60")]:
    x = np.array([D[v][u] for u in us], float); r = np.array([D[ref][u] for u in us], float)
    b = paired_bootstrap(x[:, 1], r[:, 1])
    out.append(f"{v},{ref},{len(us)},{x[:,0].mean():.4f},{x[:,1].mean():.4f},{x[:,2].mean():.4f},{r[:,1].mean():.4f},"
               f"{b['diff']:.4f},{b['ci95'][0]:.4f},{b['ci95'][1]:.4f}")
open("results/S4/code_reopt_test.csv", "w").write("\n".join(out) + "\n"); print("\n".join(out))
