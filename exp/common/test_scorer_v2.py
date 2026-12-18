"""Acceptance test for exp/common/scorer_v2.py (pre-registered; the casing amendment is described in
Appendix A.2 of the paper).

  1. Every reference target (train + eval pairs) of synthetic users 0-129, seeds 0, 1, 2, scores 1.0 on every axis
     under v2. Under v2f (format fix only, the literal pre-registered text) the format axis is perfect on every target and
     the only failures are casing on users whose casing is not identifiable from the target.
  2. v1 and v2f agree on every non-format axis; v1 and v2 agree on every axis except format and, for non-identifiable
     users only, casing (checked on the targets and on perturbed variants).
  3. v2 does not accept wrong outputs: other-format renderings of the user's facts score 0 on format; wrong casing
     (upper for a normal user; lower for a normal user whose target has capitals) scores 0 on casing.

Run:  python -m pytest -q -p no:cacheprovider exp/common/test_scorer_v2.py   or   python -m exp.common.test_scorer_v2
"""

from __future__ import annotations

import json
import sys

from steer.common.config import AXES, DataHP, SCORED_AXES
from steer.data.synthetic_users import make_user_data, neutral_facts, render_target
from exp.common.scorer_v2 import _casing_identifiable, score_axes_v1, score_axes_v2, score_axes_v2f, strip_markers

USERS = range(130)
SEEDS = (0, 1, 2)


def _ident(axes):
    return _casing_identifiable(axes["tone"], axes["signoff"], axes["format"], axes["verbosity"])


def _users():
    for seed in SEEDS:
        hp = DataHP(n_users=130, seed=seed)
        for u in USERS:
            yield seed, u, make_user_data(u, hp, task="format")


def _variants(t):
    return [t, t.lower(), t.upper(), t + "\nCheers,", "Hey! " + t, t.replace("\n", " "), t[: len(t) // 2]]


def _summary():
    n = 0
    fail = {k: {a: 0 for a in SCORED_AXES} for k in ("v1", "v2f", "v2")}
    nonident_users = 0
    v1_oracle16, v2_oracle16 = [], []
    bad_nonformat_v2f = bad_v2 = 0
    for seed, u, ud in _users():
        ident = _ident(ud.axes)
        nonident_users += int(ud.axes["casing"] == "normal" and not ident)
        for _, t in ud.train_pairs + ud.eval_pairs:
            n += 1
            for k, f in (("v1", score_axes_v1), ("v2f", score_axes_v2f), ("v2", score_axes_v2)):
                s = f(t, ud.axes)
                for a in SCORED_AXES:
                    fail[k][a] += int(s[a] < 1.0)
            for v in _variants(t):
                s1, s2f, s2 = score_axes_v1(v, ud.axes), score_axes_v2f(v, ud.axes), score_axes_v2(v, ud.axes)
                bad_nonformat_v2f += sum(s1[a] != s2f[a] for a in SCORED_AXES if a != "format")
                allowed = {"format"} | ({"casing"} if (ud.axes["casing"] == "normal" and not ident) else set())
                bad_v2 += sum(s1[a] != s2[a] for a in SCORED_AXES if a not in allowed)
        per1 = [score_axes_v1(t, ud.axes) for _, t in ud.eval_pairs[:16]]
        per2 = [score_axes_v2(t, ud.axes) for _, t in ud.eval_pairs[:16]]
        v1_oracle16.append(sum(sum(s.values()) / 5 for s in per1) / 16)
        v2_oracle16.append(sum(sum(s.values()) / 5 for s in per2) / 16)
    return {
        "n_targets": n, "n_user_seeds": len(v1_oracle16),
        "target_failures_by_axis": fail,
        "user_seeds_with_nonidentifiable_casing": nonident_users,
        "oracle_overall_first16_mean": {"v1": sum(v1_oracle16) / len(v1_oracle16), "v2": sum(v2_oracle16) / len(v2_oracle16)},
        "v1_vs_v2f_nonformat_disagreements": bad_nonformat_v2f,
        "v1_vs_v2_disagreements_outside_allowed": bad_v2,
    }


def test_v2_reference_targets_perfect():
    bad = [(seed, u, t) for seed, u, ud in _users() for _, t in ud.train_pairs + ud.eval_pairs
           if min(score_axes_v2(t, ud.axes).values()) < 1.0]
    assert not bad, f"{len(bad)} reference targets not perfect under v2, e.g. {bad[:3]}"


def test_v2f_format_perfect_and_casing_failures_only_nonidentifiable():
    for seed, u, ud in _users():
        for _, t in ud.train_pairs + ud.eval_pairs:
            s = score_axes_v2f(t, ud.axes)
            assert s["format"] == 1.0, (seed, u, t)
            for a in SCORED_AXES:
                if s[a] < 1.0:
                    assert a == "casing" and ud.axes["casing"] == "normal" and not _ident(ud.axes), (seed, u, a, t)


def test_v1_v2_agreement():
    for seed, u, ud in _users():
        ident = _ident(ud.axes)
        allowed = {"format"} | ({"casing"} if (ud.axes["casing"] == "normal" and not ident) else set())
        for _, t in ud.train_pairs[:5] + ud.eval_pairs[:16]:
            for v in _variants(t):
                s1, s2f, s2 = score_axes_v1(v, ud.axes), score_axes_v2f(v, ud.axes), score_axes_v2(v, ud.axes)
                for a in SCORED_AXES:
                    if a != "format":
                        assert s1[a] == s2f[a], (seed, u, a, v)
                    if a not in allowed:
                        assert s1[a] == s2[a], (seed, u, a, v)


def test_v2_rejects_wrong_outputs():
    facts = neutral_facts("the ocean")
    for seed, u, ud in _users():
        for fmt in AXES["format"]:
            if fmt != ud.axes["format"]:
                wrong = render_target(facts, dict(ud.axes, format=fmt))
                assert score_axes_v2(wrong, ud.axes)["format"] == 0.0, (seed, u, fmt, wrong)
        right = render_target(facts, ud.axes)
        for cas in AXES["casing"]:
            if cas == ud.axes["casing"]:
                continue
            wrong = render_target(facts, dict(ud.axes, casing=cas))
            if wrong == right:  # tone neutral + no sign-off: 'normal' and 'lower' renderings are the same string
                continue
            expect_zero = not (ud.axes["casing"] == "normal" and cas == "lower" and not _ident(ud.axes))
            if expect_zero:
                assert score_axes_v2(wrong, ud.axes)["casing"] == 0.0, (seed, u, cas, wrong)


def test_strip_markers_examples():
    assert strip_markers("Dear reader, - a\n- b\nCheers,") == "- a\n- b"
    assert strip_markers('HEY! {"FACTS": ["X"]}\nBEST,') == '{"FACTS": ["X"]}'
    assert strip_markers("hey there") == "hey there"  # only the exact markers are stripped
    assert strip_markers("1. a\nBest, regards") == "1. a\nBest, regards"  # sign-off must be the whole last line


if __name__ == "__main__":
    out = _summary()
    print(json.dumps(out, indent=1))
    ok = (all(v == 0 for v in out["target_failures_by_axis"]["v2"].values())
          and out["target_failures_by_axis"]["v2f"]["format"] == 0
          and out["v1_vs_v2f_nonformat_disagreements"] == 0 and out["v1_vs_v2_disagreements_outside_allowed"] == 0)
    print("ACCEPTANCE", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
