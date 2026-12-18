"""Score S6 predictions: ROUGE-1 / ROUGE-L (F1, rouge_score with stemming) and METEOR (nltk, whitespace tokens), per user.
python -m exp.S6.score --model M --task T  -> runs/S6/<M>/<T>/scores.csv (per user x method) and summary.csv (means + paired
bootstrap CIs vs frozen and vs dopamine, 10,000 resamples over users, exp.common.stats)."""
from __future__ import annotations
import argparse, csv, glob, json, os
import nltk
nltk.data.path.insert(0, "data/S6/nltk_data")
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from exp.common.stats import paired_bootstrap
from exp.S6 import data as D

SC = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)


def score(pred, ref):
    r = SC.score(ref, pred)
    return {"rouge1": r["rouge1"].fmeasure, "rougeL": r["rougeL"].fmeasure,
            "meteor": meteor_score([ref.split()], pred.split()), "len_words": len(pred.split())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--task", default="product_review")
    ap.add_argument("--users", default="test"); ap.add_argument("--drop-dups", action="store_true"); ap.add_argument("--root", default="runs/S6")
    a = ap.parse_args()
    test, val = D.split(a.task)
    us = {"test": test, "val": val}[a.users]
    ref = {u["uid"]: u["target"] for u in us}
    sfx = a.users
    if a.drop_dups:  # sensitivity: drop users whose target near-duplicates a profile item (exp/S6/leak.py, max ROUGE-L >= 0.5)
        import csv as _c
        dup = {r["uid"] for r in _c.DictReader(open(f"{a.root}/leak_{a.task}.csv")) if float(r["max_rougeL_target_vs_profile"]) >= 0.5}
        ref = {k: v for k, v in ref.items() if k not in dup}; sfx += "_nodup"
    base = f"{a.root}/{a.model}/{a.task}"
    res = {}
    for d in sorted(glob.glob(f"{base}/*/")):
        m = os.path.basename(d.rstrip("/"))
        preds = {}
        for fn in glob.glob(f"{d}/{a.users}_shard*.jsonl"):
            for l in open(fn):
                r = json.loads(l)
                if r.get("pred") is not None and r["uid"] in ref:
                    preds[r["uid"]] = r["pred"]
        if all(u in preds for u in ref):
            res[m] = {u: score(preds[u], ref[u]) for u in ref}
        elif preds:
            print(f"skip {m}: {len(preds)}/{len(ref)} users")
    uids = sorted(ref)
    with open(f"{base}/scores_{sfx}.csv", "w") as f:
        w = csv.writer(f); w.writerow(["method", "uid", "rouge1", "rougeL", "meteor", "len_words"])
        for m, s in res.items():
            for u in uids:
                w.writerow([m, u] + [round(s[u][k], 5) for k in ("rouge1", "rougeL", "meteor", "len_words")])
    rows = []
    for m, s in res.items():
        row = {"model": a.model, "task": a.task, "users": sfx, "method": m, "n": len(uids)}
        for k in ("rouge1", "rougeL", "meteor", "len_words"):
            row[k] = sum(s[u][k] for u in uids) / len(uids)
        for refm in ("frozen", "dopamine_r", "lora8"):
            if refm in res and refm != m:
                for k in ("rouge1", "rougeL", "meteor"):
                    b = paired_bootstrap([s[u][k] for u in uids], [res[refm][u][k] for u in uids])
                    row[f"{k}_minus_{refm}"] = b["diff"]; row[f"{k}_minus_{refm}_ci95"] = "[%.4f, %.4f]" % tuple(b["ci95"])
        rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "task", "users", "method", "n"), k))
    with open(f"{base}/summary_{sfx}.csv", "w") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    for r in sorted(rows, key=lambda r: -r["rougeL"]):
        print(f"{r['method']:28s} n={r['n']} R1 {r['rouge1']:.4f} RL {r['rougeL']:.4f} MET {r['meteor']:.4f} len {r['len_words']:.0f}  "
              f"dRL_vs_frozen {r.get('rougeL_minus_frozen', 0):+.4f} {r.get('rougeL_minus_frozen_ci95', '')}")


if __name__ == "__main__":
    main()
