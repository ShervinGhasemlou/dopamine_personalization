"""Near-duplicate check: for each test user, max ROUGE-L between the test target and any profile item text (full item, not cut).
python -m exp.S6.leak --task topic_writing -> prints share of users with max >= 0.5 / 0.8, and per-user values to runs/S6/leak_<task>.csv"""
import argparse, csv
import pandas as pd
from rouge_score import rouge_scorer
from exp.S6 import data as D
ap = argparse.ArgumentParser(); ap.add_argument("--task", default="product_review"); a = ap.parse_args()
sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
test, _ = D.split(a.task)
rows = []
for u in test:
    t = " ".join(u["target"].split()[:400])
    m = max(sc.score(t, " ".join(it["y"].split()[:400]))["rougeL"].fmeasure for it in u["profile"])
    rows.append((u["uid"], m))
with open(f"runs/S6/leak_{a.task}.csv", "w") as f:
    csv.writer(f).writerows([("uid", "max_rougeL_target_vs_profile")] + rows)
v = [m for _, m in rows]
print(a.task, "n", len(v), "share>=0.5", sum(x >= 0.5 for x in v) / len(v), "share>=0.8", sum(x >= 0.8 for x in v) / len(v))
