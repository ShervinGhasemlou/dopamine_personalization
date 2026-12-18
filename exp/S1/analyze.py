"""S1 analysis: reads the pulled S1 result DBs (runs/S1/...) and writes results/S1/*.csv + a JSON of
all statistics behind the S1 tables.  Run:  python -m exp.S1.analyze [--runs runs/S1] [--out results/S1]

Every comparison is paired on (user, seed); CIs = exp.common.stats.paired_bootstrap (10,000 resamples of users,
stratified by seed). Primary metric v2 overall style accuracy; v1 reported for continuity.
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

from exp.common import scorer_v2
from exp.common.stats import paired_bootstrap, tost

SCORED = ["verbosity", "tone", "format", "casing", "signoff"]


def rows(db, where="1=1", params=()):
    if not os.path.exists(db):
        return []
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    return [dict(r) for r in c.execute(f"select * from runs where {where}", params)]


def key_of(r):
    hp = json.loads(r["hp_json"])
    m = r["method"]
    if m == "lora_ttl":
        m = f"lora_r{hp.get('lora_r')}"
    return m


def agreement(r):
    mj = json.loads(r["metrics_json"] or "{}")
    for k in ("argmax_agreement", "argmax_agree", "top1_agreement"):
        if k in mj:
            return mj[k]
    return None


def mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else None


def write_csv(path, header, data):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for d in data:
            w.writerow([("%.4f" % v) if isinstance(v, float) else v for v in d])


def cmp(a_map, b_map, metric, delta=None):
    keys = sorted(k for k in a_map if k in b_map and a_map[k].get(metric) is not None and b_map[k].get(metric) is not None)
    if not keys:
        return None
    a = [a_map[k][metric] for k in keys]
    b = [b_map[k][metric] for k in keys]
    st = [k[1] for k in keys]
    return tost(a, b, delta, st) if delta is not None else paired_bootstrap(a, b, st)


def fmt_ci(r):
    if r is None:
        return "n/a"
    return f"{r['diff']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (n={r['n']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/S1")
    ap.add_argument("--out", default="results/S1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = {}

    # ---------- per-(method,user,seed) table for synthetic format task ----------
    cell = defaultdict(dict)  # method -> (user, seed) -> metrics
    for r in rows(f"{a.runs}/matched/results.db", "variant='matched' and task='format'"):
        if r["user_id"] >= 100:
            continue
        cell[key_of(r)][(r["user_id"], r["seed"])] = {
            "v1": r["overall_acc"], "v2": r["overall_acc_v2"], "ce": r["eval_ce"], "agree": agreement(r),
            "or1": r["oracle_acc_v1"], "or2": r["oracle_acc_v2"], "reach1": r["oracle_reach_v1"],
            "reach2": r["oracle_reach_v2"], "params": r["trainable_params"]}
    for r in rows(f"{a.runs}/controls/results.db", "variant in ('prompt_only','icl')"):
        cell[r["method"]][(r["user_id"], r["seed"])] = {"v1": r["overall_acc"], "v2": r["overall_acc_v2"],
                                                       "ce": r["eval_ce"], "params": 0}
    for r in rows(f"{a.runs}/pooled/results.db", "variant like 'pooled_lr%'"):
        cell[r["method"]][(r["user_id"], r["seed"])] = {"v1": r["overall_acc"], "v2": r["overall_acc_v2"],
                                                       "ce": r["eval_ce"]}
    order = ["base", "prompt_only", "icl_k4", "icl_k8", "steer_ttl", "lora_r1", "lora_r2", "lora_r4", "lora_r8",
             "pooled_steer_ttl", "pooled_lora_ttl"]
    seeds_all = sorted({k[1] for m in cell for k in cell[m]})
    tab = []
    for m in order:
        if m not in cell:
            continue
        for sd in seeds_all + ["all"]:
            ks = [k for k in cell[m] if sd == "all" or k[1] == sd]
            if not ks:
                continue
            g = lambda f: mean([cell[m][k].get(f) for k in ks])  # noqa: E731
            tab.append([m, sd, len(ks), g("v1"), g("v2"), g("ce"), g("agree"), g("or1"), g("or2"), g("reach1"),
                        g("reach2"), g("params")])
    write_csv(f"{a.out}/matched_cells.csv", ["method", "seed", "n_users", "acc_v1", "acc_v2", "eval_ce",
                                             "argmax_agree", "oracle_v1", "oracle_v2", "reach_v1", "reach_v2",
                                             "trainable_params"], tab)
    S["matched_cells"] = tab

    # ---------- P1 parity + Dopamine vs every comparator, paired ----------
    pairs = []
    P1 = {}
    for other in ["lora_r8", "lora_r4", "lora_r2", "lora_r1", "base", "prompt_only", "icl_k4", "icl_k8"]:
        if other not in cell or "steer_ttl" not in cell:
            continue
        for metric in ("v2", "v1", "ce"):
            for sd in seeds_all + ["all"]:
                A = {k: v for k, v in cell["steer_ttl"].items() if sd == "all" or k[1] == sd}
                r = cmp(A, cell[other], metric, 0.02 if metric != "ce" else None)
                if r is None:
                    continue
                pairs.append(["steer_ttl", other, metric, sd, r["n"], r["mean_a"], r["mean_b"], r["diff"],
                              r["ci95"][0], r["ci95"][1], r["ci90"][0], r["ci90"][1], r.get("equivalent", "")])
                if metric == "v2" and sd == "all" and other.startswith("lora"):
                    P1[other] = r
    write_csv(f"{a.out}/paired_dopamine_vs.csv", ["a", "b", "metric", "seed", "n", "mean_a", "mean_b", "diff_a_minus_b",
                                                 "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi", "tost_equiv_0.02"], pairs)
    S["P1"] = P1

    # ---------- archive comparison (seed-0 v1 per user) ----------
    arch = {}
    adb = "archive/steer.db"
    if os.path.exists(adb):
        c = sqlite3.connect(f"file:{adb}?immutable=1", uri=True)
        for m, u, s, hp, mj in c.execute("select method,user_id,seed,hp_json,metrics_json from runs where model='smollm2-360m'"
                                         " and json_extract(hp_json,'$.task')='format'"):
            hpd = json.loads(hp)
            if m not in ("base", "steer_ttl", "lora_ttl"):
                continue
            k = m if m != "lora_ttl" else f"lora_r{hpd.get('lora_r')}"
            arch.setdefault(k, {})[(u, s)] = {"v1": json.loads(mj)["overall_acc"]}
        ac = []
        for m in ["base", "steer_ttl", "lora_r1", "lora_r2", "lora_r4", "lora_r8"]:
            if m in arch and m in cell:
                ks = sorted(k for k in arch[m] if k in cell[m])
                if ks:
                    d = [cell[m][k]["v1"] - arch[m][k]["v1"] for k in ks]
                    ac.append([m, len(ks), mean([arch[m][k]["v1"] for k in ks]), mean([cell[m][k]["v1"] for k in ks]),
                               float(np.mean(np.abs(d))), sum(abs(x) < 1e-9 for x in d)])
        write_csv(f"{a.out}/archive_vs_rerun_v1.csv", ["method", "n_user_seed", "archive_v1", "rerun_v1", "mean_abs_diff",
                                                       "n_exact"], ac)
        S["archive_vs_rerun"] = ac

    # ---------- P2: own vs deranged vs pooled; dose-response; source-style following ----------
    der = defaultdict(dict)
    dose = defaultdict(list)
    follow = defaultdict(list)
    for r in rows(f"{a.runs}/controls/results.db", "variant='deranged'"):
        mj = json.loads(r["metrics_json"])
        hp = json.loads(r["hp_json"])
        if hp["src_user"] == r["user_id"]:
            continue
        m = r["method"] if r["method"] == "steer_ttl" else "lora_r8"
        der[m][(r["user_id"], r["seed"])] = {"v1": r["overall_acc"], "v2": r["overall_acc_v2"], "ce": r["eval_ce"]}
        dose[(m, mj["n_axes_agree"])].append(r["overall_acc_v2"])
        if r.get("gens_json"):
            src_acc = scorer_v2.score_texts(json.loads(r["gens_json"]), mj["src_axes"], SCORED)["v2"]["overall_acc"]
        else:  # rows restored from records/, which carry this score (src_axes_acc_v2) instead of the texts
            src_acc = mj["src_axes_acc_v2"]
        follow[m].append((src_acc, r["overall_acc_v2"]))
    p2 = []
    S["P2"] = {}
    for m, pooled in (("steer_ttl", "pooled_steer_ttl"), ("lora_r8", "pooled_lora_ttl")):
        for ctl_name, ctl in (("deranged", der.get(m, {})), ("pooled", cell.get(pooled, {}))):
            for metric in ("v2", "v1", "ce"):
                for sd in seeds_all + ["all"]:
                    A = {k: v for k, v in cell.get(m, {}).items() if sd == "all" or k[1] == sd}
                    r = cmp(A, ctl, metric)
                    if r is None:
                        continue
                    p2.append([m, ctl_name, metric, sd, r["n"], r["mean_a"], r["mean_b"], r["diff"], r["ci95"][0],
                               r["ci95"][1]])
                    if metric == "v2" and sd == "all":
                        S["P2"][f"{m}_vs_{ctl_name}"] = r
    write_csv(f"{a.out}/p2_specificity.csv", ["method", "control", "metric", "seed", "n", "own_mean", "control_mean",
                                              "own_minus_control", "ci95_lo", "ci95_hi"], p2)
    write_csv(f"{a.out}/deranged_dose_response.csv", ["method", "n_axes_agree_with_source", "n_cells", "acc_v2_own_axes"],
              [[m, k, len(v), mean(v)] for (m, k), v in sorted(dose.items())])
    write_csv(f"{a.out}/deranged_source_following.csv", ["method", "n_cells", "acc_v2_vs_source_user_axes",
                                                         "acc_v2_vs_eval_user_axes"],
              [[m, len(v), mean([x[0] for x in v]), mean([x[1] for x in v])] for m, v in follow.items()])

    # ---------- transfer matrix ----------
    tm = []
    for m in ("steer_ttl", "lora_ttl"):
        rs = rows(f"{a.runs}/controls/results.db", "variant='transfer' and method=?", (m,))
        if not rs:
            continue
        M = np.full((30, 30), np.nan)
        agree = np.full((30, 30), -1)
        for r in rs:
            hp = json.loads(r["hp_json"])
            M[r["user_id"], hp["src_user"]] = r["overall_acc_v2"]
            agree[r["user_id"], hp["src_user"]] = json.loads(r["metrics_json"])["n_axes_agree"]
        np.savetxt(f"{a.out}/transfer_matrix_{m}_v2.csv", M, delimiter=",", fmt="%.4f",
                   header="rows = evaluated user 0-29, cols = user whose state is applied (seed 0), v2 overall acc")
        diag = np.nanmean(np.diag(M))
        off = M[~np.eye(30, dtype=bool)]
        best_is_own = int(np.sum(np.nanargmax(M, axis=1) == np.arange(30)))
        for k in range(6):
            sel = (agree == k) & ~np.eye(30, dtype=bool)
            if sel.any():
                tm.append([m, "offdiag_agree", k, int(sel.sum()), float(np.nanmean(M[sel]))])
        tm.append([m, "diag", "", 30, float(diag)])
        tm.append([m, "offdiag", "", int(np.sum(~np.isnan(off))), float(np.nanmean(off))])
        tm.append([m, "rows_where_own_state_is_argmax", "", 30, best_is_own])
    write_csv(f"{a.out}/transfer_summary.csv", ["method", "stat", "n_axes_agree", "n_cells", "value"], tm)
    S["transfer"] = tm

    # ---------- n_train sweep ----------
    nt = defaultdict(dict)
    for r in rows(f"{a.runs}/ntrain/results.db", "variant='ntrain'"):
        hp = json.loads(r["hp_json"])
        nt[(r["method"], hp["n_train"])][(r["user_id"], r["seed"])] = {"v1": r["overall_acc"], "v2": r["overall_acc_v2"],
                                                                     "ce": r["eval_ce"]}
    ntab = []
    for k in sorted({k for _, k in nt}):
        A, B = nt.get(("steer_ttl", k), {}), nt.get(("lora_ttl", k), {})
        r = cmp(A, B, "v2")
        ntab.append([k, len(A), mean([v["v2"] for v in A.values()]), mean([v["v1"] for v in A.values()]),
                     mean([v["ce"] for v in A.values()]), len(B), mean([v["v2"] for v in B.values()]),
                     mean([v["v1"] for v in B.values()]), mean([v["ce"] for v in B.values()]),
                     r["diff"] if r else None, r["ci95"][0] if r else None, r["ci95"][1] if r else None])
    write_csv(f"{a.out}/ntrain_sweep.csv", ["n_train", "n_dop", "dop_v2", "dop_v1", "dop_ce", "n_lora", "lora_v2",
                                            "lora_v1", "lora_ce", "dop_minus_lora_v2", "ci95_lo", "ci95_hi"], ntab)

    # ---------- lexical ----------
    lx = defaultdict(dict)
    for r in rows(f"{a.runs}/lexical/results.db", "task='lexical'"):
        lx[key_of(r)][(r["user_id"], r["seed"])] = {"v1": r["overall_acc"], "v2": r["overall_acc_v2"], "ce": r["eval_ce"],
                                                    "or1": r["oracle_acc_v1"]}
    ltab = []
    for m in ("base", "steer_ttl", "lora_r8"):
        if m in lx:
            ltab.append([m, len(lx[m]), mean([v["v1"] for v in lx[m].values()]),
                         mean([v["v2"] for v in lx[m].values()]), mean([v["ce"] for v in lx[m].values()]),
                         mean([v["or1"] for v in lx[m].values()])])
    for o in ("lora_r8", "base"):
        if "steer_ttl" in lx and o in lx:
            for metric in ("v1", "ce"):
                r = cmp(lx["steer_ttl"], lx[o], metric)
                ltab.append([f"steer_ttl-{o} {metric}", r["n"], r["diff"], r["ci95"][0], r["ci95"][1], ""])
    write_csv(f"{a.out}/lexical.csv", ["method_or_diff", "n", "acc_v1_or_diff", "acc_v2_or_ci_lo", "ce_or_ci_hi",
                                       "oracle_v1"], ltab)

    # ---------- pooled validation ----------
    pv = defaultdict(list)
    for r in rows(f"{a.runs}/pooled/results.db", "variant like 'pooledval%'"):
        pv[(r["method"], r["variant"])].append(r["overall_acc_v2"])
    write_csv(f"{a.out}/pooled_validation.csv", ["method", "variant", "n_val_users", "acc_v2"],
              [[m, v, len(x), mean(x)] for (m, v), x in sorted(pv.items())])

    json.dump(S, open(f"{a.out}/stats.json", "w"), indent=1, default=str)
    for k, v in S.get("P1", {}).items():
        print("P1 steer - ", k, fmt_ci(v), "equiv" if v["equivalent"] else "NOT equiv", "ci90", v["ci90"])
    for k, v in S.get("P2", {}).items():
        print("P2", k, fmt_ci(v))


if __name__ == "__main__":
    main()
