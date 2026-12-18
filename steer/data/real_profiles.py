"""Real-data personalization profiles from Amazon Reviews (and, when available,
LaMP). Each user has a history of real reviews; we adapt on part of it and
evaluate on held-out items.

Two tasks:
  * amazon_lm     : model the user's review *style* (held-out review-text CE).
  * amazon_rating : predict the user's star rating (1-5) from review text
                    (personalized; exact-match accuracy + MAE).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

AMAZON_PATH = "./runs/data_real/amazon_books_users.jsonl"


@dataclass
class RealUserData:
    user_id: str
    axes: Dict[str, str]
    train_pairs: List[Tuple[str, str]]
    eval_pairs: List[Tuple[str, str]]
    generic_pairs: List[Tuple[str, str]]
    eval_gold: List[str] = field(default_factory=list)  # rating task: gold labels


def load_amazon_users(path: str = AMAZON_PATH) -> List[dict]:
    return [json.loads(l) for l in open(path)]


def _lm_pair(rev: dict) -> Tuple[str, str]:
    title = rev.get("title", "")
    text = rev.get("text", "")
    return (f'Write a book review titled "{title}".\nReview:', " " + text)


def _rating_pair(rev: dict) -> Tuple[str, str]:
    text = rev.get("text", "")[:400]
    r = int(round(float(rev.get("rating", 3))))
    return (f"Review: {text}\nStar rating (1-5):", f" {r}")


def make_amazon_user(
    record: dict,
    task: str,
    n_train: int = 16,
    n_eval: int = 8,
    generic_pool: List[dict] | None = None,
) -> RealUserData:
    revs = list(record["reviews"])
    rng = random.Random(hash(record["user_id"]) & 0xFFFFFFFF)
    rng.shuffle(revs)
    train = revs[:n_train]
    ev = revs[n_train : n_train + n_eval]
    pair = _lm_pair if task == "amazon_lm" else _rating_pair
    train_pairs = [pair(r) for r in train]
    eval_pairs = [pair(r) for r in ev]
    eval_gold = [str(int(round(float(r.get("rating", 3))))) for r in ev]
    # generic = other users' reviews (drift on non-personalized traffic)
    generic_pairs: List[Tuple[str, str]] = []
    if generic_pool:
        gp = generic_pool[:n_eval]
        generic_pairs = [pair(r) for r in gp]
    return RealUserData(
        record["user_id"], {}, train_pairs, eval_pairs, generic_pairs, eval_gold
    )


def parse_rating(text: str) -> str:
    for ch in text:
        if ch in "12345":
            return ch
    return ""


def rating_accuracy(preds: List[str], gold: List[str]) -> Tuple[float, float]:
    """Exact-match accuracy and mean absolute error over 1-5 stars."""
    n = min(len(preds), len(gold))
    if n == 0:
        return 0.0, 0.0
    acc = sum(1.0 for i in range(n) if preds[i] == gold[i]) / n
    mae = 0.0
    cnt = 0
    for i in range(n):
        if preds[i] and gold[i]:
            mae += abs(int(preds[i]) - int(gold[i]))
            cnt += 1
    return acc, (mae / cnt if cnt else 0.0)
