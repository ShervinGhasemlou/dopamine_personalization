"""P3 (a) global-majority and (b) per-user history-majority baselines (CPU, no model). Rows in the s3.py format.
  python -m exp.S3.majority --users 0-299 --out runs/S3/smol    (writes <out>/major_global/rows_0.jsonl, major_user/...)
Global majority label = mode of the 16 history ratings of the 1,000 pooled-train users (500-1499).
"""

import argparse
import json
import os
from collections import Counter

from exp.S3.s3 import hist_majority, parse_users, score
from steer.data.real_profiles import load_amazon_users, make_amazon_user


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0"
    recs = load_amazon_users(os.environ["AMAZON_USERS"])
    pool = Counter()
    for u in range(500, 1500):
        pool.update(int(t) for _, t in make_amazon_user(recs[u], "amazon_rating", 16, 8).train_pairs)
    g = pool.most_common(1)[0][0]
    json.dump({"pool_label_counts": dict(pool), "global_majority": g}, open(os.path.join(args.out, "pool_labels.json"), "w"))
    for name in ("major_global", "major_user"):
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        with open(os.path.join(args.out, name, "rows_0.jsonl"), "w") as f:
            for u in parse_users(args.users):
                ud = make_amazon_user(recs[u], "amazon_rating", 16, 8)
                hist = [int(t) for _, t in ud.train_pairs]
                maj = hist_majority(hist)
                lab = str(g if name == "major_global" else maj)
                preds = [lab] * len(ud.eval_gold)
                row = {"user": u, "method": name, "step": 0, "preds": preds, "gold": ud.eval_gold, "hist": hist,
                       "hist_major": maj, "eval_ce": None}
                row.update(score(preds, ud.eval_gold, maj))
                f.write(json.dumps(row) + "\n")
    print("global majority", g, dict(pool))


if __name__ == "__main__":
    main()
