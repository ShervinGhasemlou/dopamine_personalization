"""S7 contextual / conflicting-preference synthetic users (VRZs W3). Written before any result.

Design (pre-registered; Appendix B.5 of the paper):
- 4 subject categories taken from steer.data.synthetic_users.SUBJECTS (subjects outside them are not used for
  personalization): animals (13), weather (13), instruments (15), places/technology (36).
- Per user: tone, casing, sign-off fixed (sampled as in the original generator's axis space).
  format: a random PERMUTATION of the 4 formats over the 4 categories (every category gets a different format).
  verbosity: two distinct values va != vb from {terse, normal, verbose}; two random categories get va, the other two vb.
  So no single global style can satisfy more than 1/4 of format or 1/2 of verbosity targets.
- Data: per category, the user's subjects are shuffled; 5 subjects -> adaptation (one random template each, 20 total),
  4 disjoint subjects -> generation test prompts (one random template each, 16 total, interleaved by category),
  CE pairs = the 16 test pairs followed by all other templates of the test subjects (16 x 3 = 48 pairs; subjects are
  never shared with adaptation).
- Targets: steer.data.synthetic_users.render_target with the category-specific axes.
- Scoring: exp.common.scorer_v2 per prompt against that prompt's category-specific axes (v1, v2, v2f), plus oracles.
- RNG: random.Random(hash of ('S7ctx', seed, user_id)) via a fixed integer mix (no Python hash salt).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from steer.common.config import AXES
from steer.data.synthetic_users import PROMPT_TEMPLATES, SUBJECTS, neutral_facts, render_target

CATEGORIES = ["animals", "weather", "instruments", "places_tech"]
CAT_SUBJECTS: Dict[str, List[str]] = {
    "animals": ["honeybees", "spiders", "penguins", "ants", "octopuses", "dolphins", "whales", "sharks", "owls",
                "turtles", "foxes", "eagles", "wolves"],
    "weather": ["thunderstorms", "lightning", "auroras", "wind", "rainbows", "clouds", "fog", "snow", "hail", "frost",
                "mist", "sleet", "dew"],
    "instruments": ["the violin", "the piano", "the guitar", "the saxophone", "the cello", "the flute", "the trumpet",
                    "the harp", "the drum", "the organ", "the banjo", "the tuba", "the oboe", "the lute", "the sitar"],
    "places_tech": ["the ocean", "volcanoes", "glaciers", "coral reefs", "rainforests", "the desert", "deserts",
                    "the tundra", "mountains", "caves", "forests", "lakes", "canyons", "wetlands", "prairies",
                    "valleys", "reefs", "swamps", "rivers", "the printing press", "the internet", "the steam engine",
                    "the telescope", "solar panels", "the compass", "the camera", "the microscope", "the clock",
                    "the engine", "the battery", "the radio", "the laser", "the satellite", "the antenna",
                    "the transistor", "wind energy"],
}
SUBJ2CAT = {s: c for c, ss in CAT_SUBJECTS.items() for s in ss}
assert all(s in SUBJECTS for s in SUBJ2CAT), "category subjects must come from the original list"
assert len(SUBJ2CAT) == sum(len(v) for v in CAT_SUBJECTS.values())

N_TRAIN_PER_CAT = 5
N_TEST_PER_CAT = 4
SCORED = ["verbosity", "tone", "format", "casing", "signoff"]
FORMATS = list(AXES["format"])
VERBS = list(AXES["verbosity"])


def _rng(user_id: int, seed: int, salt: int) -> random.Random:
    return random.Random(((seed + 1) * 1_000_003 + (user_id + 1) * 2_654_435_761 + salt * 97_531) % (2 ** 61 - 1))


def sample_user(user_id: int, seed: int) -> Dict:
    r = _rng(user_id, seed, 1)
    fixed = {a: r.choice(AXES[a]) for a in ("tone", "casing", "signoff")}
    fmts = FORMATS[:]
    r.shuffle(fmts)
    va, vb = r.sample(VERBS, 2)
    cats = CATEGORIES[:]
    r.shuffle(cats)
    verb = {c: (va if c in cats[:2] else vb) for c in CATEGORIES}
    per_cat = {c: dict(fixed, format=fmts[i], verbosity=verb[c]) for i, c in enumerate(CATEGORIES)}
    return {"fixed": fixed, "per_cat": per_cat}


@dataclass
class CtxUser:
    user_id: int
    seed: int
    spec: Dict
    train_pairs: List[Tuple[str, str]]
    eval_pairs: List[Tuple[str, str]]     # first 16 = generation prompts; all = CE pairs
    eval_axes: List[Dict[str, str]]       # axes per eval pair
    eval_cats: List[str]
    train_cats: List[str]


def make_ctx_user(user_id: int, seed: int) -> CtxUser:
    spec = sample_user(user_id, seed)
    r = _rng(user_id, seed, 2)
    train, test, extra = [], [], []
    for c in CATEGORIES:
        subs = CAT_SUBJECTS[c][:]
        r.shuffle(subs)
        tr = subs[:N_TRAIN_PER_CAT]
        te = subs[N_TRAIN_PER_CAT:N_TRAIN_PER_CAT + N_TEST_PER_CAT]
        ax = spec["per_cat"][c]
        for s in tr:
            train.append((c, r.choice(PROMPT_TEMPLATES).format(s=s), s, ax))
        for s in te:
            t0 = r.randrange(len(PROMPT_TEMPLATES))
            test.append((c, PROMPT_TEMPLATES[t0].format(s=s), s, ax))
            for j, tpl in enumerate(PROMPT_TEMPLATES):
                if j != t0:
                    extra.append((c, tpl.format(s=s), s, ax))
    r.shuffle(train)
    # interleave test prompts by category: a0 w0 i0 p0 a1 ...
    by_cat = {c: [x for x in test if x[0] == c] for c in CATEGORIES}
    test = [by_cat[c][k] for k in range(N_TEST_PER_CAT) for c in CATEGORIES]
    ev = test + extra
    return CtxUser(
        user_id, seed, spec,
        [(p, render_target(neutral_facts(s), ax)) for _, p, s, ax in train],
        [(p, render_target(neutral_facts(s), ax)) for _, p, s, ax in ev],
        [ax for *_, ax in ev], [c for c, *_ in ev], [c for c, *_ in train],
    )


def icl_prefix(u: CtxUser, k: int = 8) -> str:
    """Pre-registered in-context baseline: k/4 adaptation examples per category, in adaptation order,
    formatted as '<prompt> <target>\\n\\n' (targets never contain a blank line)."""
    per = k // len(CATEGORIES)
    cnt = {c: 0 for c in CATEGORIES}
    out = []
    for (p, t), c in zip(u.train_pairs, u.train_cats):
        if cnt[c] < per:
            out.append(f"{p} {t}\n\n")
            cnt[c] += 1
    return "".join(out)


def score_ctx(texts: Sequence[str], u: CtxUser) -> Dict:
    """Per-prompt scoring against category-specific axes. Returns {"v1","v2","v2f"} aggregates (same keys as
    scorer_v2.aggregate) plus per-category overall for v2."""
    from exp.common import scorer_v2 as sv

    out = {}
    fns = {"v1": sv.score_axes_v1, "v2": sv.score_axes_v2, "v2f": sv.score_axes_v2f}
    for name, fn in fns.items():
        per = [fn(t, u.eval_axes[i], SCORED) for i, t in enumerate(texts)]
        agg = sv.aggregate(per, SCORED)
        cats = {}
        for c in CATEGORIES:
            idx = [i for i in range(len(texts)) if u.eval_cats[i] == c]
            cats[c] = sum(sum(per[i].values()) / len(SCORED) for i in idx) / max(1, len(idx))
        agg["per_cat_overall"] = cats
        out[name] = agg
    return out
