"""GAP copy of exp/S4/summarize_rest.py reading runs/GAP/s4/*.db (users 0-99 eval-zero, 0-29 layers/mech, val 100-129 reopt) -> results/GAP/s4_*.csv"""
import json, os, re, sqlite3
import numpy as np
from exp.common.stats import paired_bootstrap

R = "runs/GAP/analysis"


def q(db, sql):
    return sqlite3.connect(db).execute(sql).fetchall() if os.path.exists(db) else []


# mech
rows = q("runs/GAP/s4/mech.db", "select method,user_id,overall_acc,overall_acc_v2,eval_ce,json_extract(metrics_json,'$.argmax_agreement'),"
         "json_extract(metrics_json,'$.top5_agreement'),json_extract(metrics_json,'$.edit_rate'),json_extract(metrics_json,'$.frac_prompts_changed') from runs")
D = {}
for r in rows: D.setdefault(r[0], {})[r[1]] = r[2:]
out = ["method,n_users,v1,v2,eval_ce,argmax_agreement,top5_agreement,edit_rate,frac_prompts_changed,d_v2_vs_steer,ci95_lo,ci95_hi"]
st = D.get("steer_ttl", {})
for m in ["base", "steer_ttl", "lora_ttl", "ia3_ttl", "taugate_ttl", "modecode_ttl"]:
    if m not in D: continue
    us = sorted(set(D[m]) & set(st)) or sorted(D[m])
    x = np.array([[np.nan if v is None else v for v in D[m][u]] for u in us], float)
    if m != "steer_ttl" and set(us) <= set(st):
        b = paired_bootstrap(x[:, 1], np.array([st[u][1] for u in us]))
        d = f"{b['diff']:.4f},{b['ci95'][0]:.4f},{b['ci95'][1]:.4f}"
    else: d = ",,"
    mm = np.nanmean(x, 0) if len(x) else []
    out.append(f"{m},{len(us)}," + ",".join("" if np.isnan(v) else f"{v:.4f}" for v in mm) + "," + d)
open(f"{R}/s4_mech_argmax_edit.csv", "w").write("\n".join(out) + "\n"); print("\n".join(out))

# reopt (val and test)
for tag in ("val", "test"):
    rows = q(f"runs/GAP/s4/reopt_{tag}.db", "select variant,user_id,overall_acc,overall_acc_v2,eval_ce from runs")
    D = {}
    for v, u, a1, a2, ce in rows: D.setdefault(v, {})[u] = (a1, a2, ce)
    out = ["variant,n_users,v1,v2,eval_ce"]
    for v in sorted(D):
        x = np.array(list(D[v].values()), float); out.append(f"{v},{len(x)},{x[:,0].mean():.4f},{x[:,1].mean():.4f},{x[:,2].mean():.4f}")
    if rows:
        open(f"{R}/s4_code_reopt_{tag}.csv", "w").write("\n".join(out) + "\n"); print("\n".join(out))

# layers / insertion (trained) and eval-time layer zeroing (from pca_project.db lz_* vs full)
for db, ref, fn in (("runs/GAP/s4/layers.db", "mlp_all", "layers_trained.csv"), ("runs/GAP/s4/evalzero.db", "full", "layers_evalzero.csv")):
    rows = q(db, "select variant,user_id,overall_acc,overall_acc_v2,eval_ce,trainable_params from runs")
    D = {}
    for v, u, a1, a2, ce, tp in rows: D.setdefault(v, {})[u] = (a1, a2, ce)
    if ref not in D: continue
    out = ["variant,n_users,v1,v2,eval_ce,d_v2_vs_" + ref + ",ci95_lo,ci95_hi,d_ce,ce_ci95_lo,ce_ci95_hi"]
    for v in sorted(D):
        if fn == "layers_evalzero.csv" and not (v.startswith("lz_") or v in ("full", "zero")): continue
        us = sorted(set(D[v]) & set(D[ref]))
        x = np.array([D[v][u] for u in us], float); f = np.array([D[ref][u] for u in us], float)
        b = paired_bootstrap(x[:, 1], f[:, 1]); c = paired_bootstrap(x[:, 2], f[:, 2])
        out.append(f"{v},{len(us)},{x[:,0].mean():.4f},{x[:,1].mean():.4f},{x[:,2].mean():.4f},{b['diff']:.4f},{b['ci95'][0]:.4f},{b['ci95'][1]:.4f},"
                   f"{c['diff']:.4f},{c['ci95'][0]:.4f},{c['ci95'][1]:.4f}")
    open(f"{R}/s4_{fn}", "w").write("\n".join(out) + "\n"); print("\n".join(out))

# GAP: code re-opt test (users 0-99, LOO basis) paired vs the archived full mode (evalzero.db 'full') and mean vs orig
T = {}
for v, u, a2 in q("runs/GAP/s4/reopt_test.db", "select variant,user_id,overall_acc_v2 from runs"): T.setdefault(v, {})[u] = a2
F = {u: a2 for v, u, a2 in q("runs/GAP/s4/evalzero.db", "select variant,user_id,overall_acc_v2 from runs where variant='full'")}
out = ["variant,n_users,v2,full_v2,d_vs_full,ci95_lo,ci95_hi"]
for v in sorted(T):
    us = sorted(set(T[v]) & set(F)); b = paired_bootstrap([T[v][u] for u in us], [F[u] for u in us])
    out.append(f"{v},{len(us)},{b['mean_a']:.4f},{b['mean_b']:.4f},{b['diff']:.4f},{b['ci95'][0]:.4f},{b['ci95'][1]:.4f}")
for m, o in (("mean_k64_lr1_s60", "orig_k64_lr1_s240"), ("mean_k64_lr1_s60", "orig_k64_lr1_s60")):
    if m in T and o in T:
        us = sorted(set(T[m]) & set(T[o])); b = paired_bootstrap([T[m][u] for u in us], [T[o][u] for u in us])
        out.append(f"{m}_minus_{o},{len(us)},{b['mean_a']:.4f},{b['mean_b']:.4f},{b['diff']:.4f},{b['ci95'][0]:.4f},{b['ci95'][1]:.4f}")
if T:
    open(f"{R}/s4_code_reopt_test_vs_full.csv", "w").write("\n".join(out) + "\n"); print("\n".join(out))
