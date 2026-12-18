"""LongLaMP data for S6 (user split, test file). Users = rows of the test parquet; each has one query (input -> output)
and a profile. Test users: the 100 with the longest profiles (OPPU-style); validation users: profile-length ranks 101-130
(disjoint, used only for StyleVector layer/alpha selection). Ties broken by user id."""
from __future__ import annotations
import os, random
import pandas as pd

DATA = os.environ.get("S6_DATA", "data/S6/longlamp")
DESC_WORDS, REV_WORDS, CTX_REV_WORDS = 150, 600, 200


def _w(s, n):
    s = (s or "").split()
    return " ".join(s[:n])


def review_prompt(overall, description, summary):
    # Exact LongLaMP product_review template (from the test inputs), with the description cut to DESC_WORDS words.
    return (f'Generate the review text written by a reviewer who has a given an overall rating of "{overall}" for a product '
            f'with description "{_w(description, DESC_WORDS)}". The summary of the review text is "{summary}".')


def topic_prompt(summary):
    return f"Generate the content for a reddit post {summary}"


def load(task="product_review"):
    d = pd.read_parquet(f"{DATA}/{task}_user.test.parquet")
    idc = "reviewerId" if task == "product_review" else "author"
    rows = []
    for _, r in d.iterrows():
        prof = []
        for p in r["profile"]:
            if task == "product_review":
                x = review_prompt(p["overall"], p["description"], p["summary"]); y = _w(p["reviewText"], REV_WORDS)
                ctx = f'Rating {p["overall"]}, summary "{p["summary"]}": {_w(p["reviewText"], CTX_REV_WORDS)}'
            else:
                x = topic_prompt(p["summary"]); y = _w(p["content"], REV_WORDS)
                ctx = f'Post "{p["summary"]}": {_w(p["content"], CTX_REV_WORDS)}'
            if y.strip():
                prof.append({"x": x, "y": y, "ctx": ctx})
        q = r["input"]
        if task == "product_review":  # re-cut the description in the query the same way
            import re
            m = re.match(r'(.*product with description ")(.*)(". The summary of the review text is ".*"\.)$', q, re.S)
            if m:
                q = m.group(1) + _w(m.group(2), DESC_WORDS) + m.group(3)
        rows.append({"uid": str(r[idc]), "query": q, "target": r["output"], "profile": prof})
    rows.sort(key=lambda u: (-len(u["profile"]), u["uid"]))
    return rows


def split(task="product_review", n_test=100, n_val=30):
    rows = load(task)
    return rows[:n_test], rows[n_test:n_test + n_val]


def train_stream(profile, steps=60, bs=4, seed=0, uid=""):
    rng = random.Random(f"{seed}-{uid}")
    idx = list(range(len(profile)))
    order = []
    while len(order) < steps * bs:
        rng.shuffle(idx); order += idx
    return [[profile[i] for i in order[s * bs:(s + 1) * bs]] for s in range(steps)]
