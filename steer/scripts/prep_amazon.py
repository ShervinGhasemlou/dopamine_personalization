"""Preprocess Amazon-Reviews-2023 (Books) into a compact per-user subset for the
real-data personalization benchmark. Pure stdlib; run once (CPU).

Streams the (huge) reviews jsonl, groups by user_id, keeps users with enough
reviews, and writes one compact line per user to
data_real/amazon_books_users.jsonl: {user_id, reviews:[{rating,title,text}]}.
"""

import argparse
import json
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger: logging.Logger = logging.getLogger("prep_amazon")

SRC = (
    "./runs/data_real/dataset/"
    "McAuley-Lab__Amazon-Reviews-2023/raw/review_categories/Books.jsonl"
)
OUT = "./runs/data_real/amazon_books_users.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--min-reviews", type=int, default=24)
    ap.add_argument("--cap-reviews", type=int, default=40)
    ap.add_argument("--target-users", type=int, default=2000)
    ap.add_argument("--max-lines", type=int, default=8_000_000)
    ap.add_argument("--text-cap", type=int, default=600)
    args = ap.parse_args()

    users: dict = {}
    selected: dict = {}
    n = 0
    with open(args.src, "r") as f:
        for line in f:
            n += 1
            if n % 1_000_000 == 0:
                logger.info(
                    f"read {n:,} lines; tracked={len(users):,} selected={len(selected)}"
                )
            if n > args.max_lines or len(selected) >= args.target_users:
                break
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            uid = d.get("user_id")
            txt = (d.get("text") or "").strip()
            if not uid or not txt:
                continue
            if uid in selected:
                continue
            lst = users.setdefault(uid, [])
            if len(lst) >= args.cap_reviews:
                continue
            lst.append(
                {
                    "rating": d.get("rating"),
                    "title": (d.get("title") or "").strip()[:120],
                    "text": txt[: args.text_cap],
                }
            )
            if len(lst) >= args.min_reviews:
                selected[uid] = lst
                del users[uid]

    logger.info(f"selected {len(selected)} users after {n:,} lines")
    with open(args.out, "w") as g:
        for uid, revs in selected.items():
            g.write(json.dumps({"user_id": uid, "reviews": revs}) + "\n")
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()
