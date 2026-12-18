"""Summarize S4 pca_project.db -> results/S4/pca_project.csv (per variant; paired vs full mode and vs the archived
original-SteerCode rows where k matches). Usage: python -m exp.S4.summarize_pca [db]"""
import json, sqlite3, sys
import numpy as np
from exp.common.stats import paired_bootstrap

db = sys.argv[1] if len(sys.argv) > 1 else "runs/S4/pca_project.db"
c = sqlite3.connect(db)
rows = c.execute("select variant,user_id,overall_acc,overall_acc_v2,eval_ce,json_extract(metrics_json,'$.rel_l2_err') from runs").fetchall()
D = {}
for v, u, a1, a2, ce, rel in rows:
    D.setdefault(v, {})[u] = (a1, a2, ce, rel)
arch = sqlite3.connect("file:archive/steer.db?immutable=1", uri=True)
A = {}
for u, hp, acc, ce in arch.execute("select user_id,hp_json,json_extract(metrics_json,'$.overall_acc'),eval_ce from runs "
                                    "where model='smollm2-360m' and seed=0 and method='steercode_ttl'"):
    h = json.loads(hp)
    A.setdefault(f"archived_steercode_{h['basis']}_k{h['code_dim']}", {})[u] = (acc, ce)
full = D.get("full", {})


def order(v):
    import re
    m = re.match(r"(.*)_k(\d+)$", v)
    return (m.group(1), int(m.group(2))) if m else (v, 0)


out = ["variant,n_users,v1,v2,eval_ce,rel_l2_err,d_v2_vs_full,ci95_lo,ci95_hi,d_ce_vs_full,ce_ci95_lo,ce_ci95_hi"]
for v in sorted(D, key=order):
    us = sorted(set(D[v]) & set(full))
    if not us:
        continue
    x = np.array([D[v][u] for u in us], dtype=float); f = np.array([full[u] for u in us], dtype=float)
    b2 = paired_bootstrap(x[:, 1], f[:, 1]); bc = paired_bootstrap(x[:, 2], f[:, 2])
    out.append(f"{v},{len(us)},{x[:,0].mean():.4f},{x[:,1].mean():.4f},{x[:,2].mean():.4f},{x[:,3].mean():.4f},"
               f"{b2['diff']:.4f},{b2['ci95'][0]:.4f},{b2['ci95'][1]:.4f},{bc['diff']:.4f},{bc['ci95'][0]:.4f},{bc['ci95'][1]:.4f}")
for v in sorted(A):
    us = sorted(set(A[v]) & set(full))
    if us:
        x = np.array([A[v][u] for u in us], dtype=float)
        out.append(f"{v} (archive v1 only),{len(us)},{x[:,0].mean():.4f},,{x[:,1].mean():.4f},,,,,,,")
open("results/S4/pca_project.csv", "w").write("\n".join(out) + "\n")
print("\n".join(out))
