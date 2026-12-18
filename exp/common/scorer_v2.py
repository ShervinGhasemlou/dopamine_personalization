"""Scorer v2 for the synthetic style task (pre-registered; Appendix A.2 of the paper).

v1 = steer/eval/personalization_eval.py as archived (paper-comparable). Its detect_format() needs the text to start with
"{" for json and needs >= half of the non-empty lines to start with "- " / "N." for lists, so a tone prefix
("Dear reader, " / "Hey! ") glued to the first line, or a sign-off line, makes correct outputs (and the reference
targets themselves) score as "plain".

v2f = the pre-registered fix, verbatim: identical detectors except format; before running the v1 format detector, strip
ONE leading tone marker ("dear reader," or "hey!", case-insensitive, plus following whitespace) and ONE trailing
sign-off line ("cheers," or "best,", case-insensitive, on its own last line); list lines are then counted on the
stripped text.

v2 = v2f + one casing amendment (Appendix A.2 of the paper; found by this scorer's own acceptance test before any
model output was scored): for a user whose casing axis is "normal" but whose normal-cased reference target contains no
uppercase letter (tone neutral and no sign-off: the facts themselves are all lower case), v1's detect_casing() calls the
reference target "lower" and marks it wrong. For exactly those users ("casing not identifiable from the target"), v2
accepts a "lower" detection as correct. For every other user the casing detector is v1's. With v2f the pre-registered
acceptance test (every reference target of users 0-129 scores 1.0 on every axis) fails on casing for ~3.7% of users;
with v2 it passes. Both are computed everywhere so either can be reported.

API
  score_axes_v1(text, axes, scored_axes) / score_axes_v2(...) / score_axes_v2f(...)  -> {axis: 0/1}
  score_texts(texts, axes, scored_axes)  -> {"v1": agg, "v2": agg, "v2f": agg}, same keys as evaluate_generation()
  oracle_scores(eval_pairs, axes, gen_n, scored_axes) -> scores of the reference targets under v1, v2 and v2f
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

from steer.common.config import SCORED_AXES
from steer.data.synthetic_users import neutral_facts, render_target
from steer.eval import personalization_eval as v1

_TONE_PREFIX = re.compile(r"^\s*(dear reader,|hey!)[ \t]*", re.IGNORECASE)
_SIGNOFF_LAST_LINE = re.compile(r"\n[ \t]*(cheers,|best,)[ \t]*\Z", re.IGNORECASE)


def strip_markers(text: str) -> str:
    """Remove one leading tone marker and one trailing sign-off line (v2 pre-processing for format detection)."""
    t = text.strip()
    t = _TONE_PREFIX.sub("", t, count=1)
    t = _SIGNOFF_LAST_LINE.sub("", t, count=1)
    return t.strip()


def detect_format_v2(text: str) -> str:
    return v1.detect_format(strip_markers(text))


DETECTORS_V1 = dict(v1._DETECTORS)
DETECTORS_V2F = dict(v1._DETECTORS)
DETECTORS_V2F["format"] = detect_format_v2


@lru_cache(maxsize=None)
def _casing_identifiable(tone: str, signoff: str, fmt: str, verbosity: str) -> bool:
    """True iff the user's normal-cased reference target contains an uppercase letter (so 'normal' != 'lower')."""
    t = render_target(neutral_facts("the ocean"),
                      {"tone": tone, "signoff": signoff, "format": fmt, "verbosity": verbosity, "casing": "normal"})
    return any(c.isupper() for c in t)


def _score(text: str, axes: Dict[str, str], scored_axes: Optional[Sequence[str]], det) -> Dict[str, float]:
    scored_axes = list(scored_axes or SCORED_AXES)
    return {a: float(det[a](text) == axes.get(a)) for a in scored_axes}


def score_axes_v1(text: str, axes: Dict[str, str], scored_axes: Optional[Sequence[str]] = None) -> Dict[str, float]:
    return _score(text, axes, scored_axes, DETECTORS_V1)


def score_axes_v2f(text: str, axes: Dict[str, str], scored_axes: Optional[Sequence[str]] = None) -> Dict[str, float]:
    return _score(text, axes, scored_axes, DETECTORS_V2F)


def score_axes_v2(text: str, axes: Dict[str, str], scored_axes: Optional[Sequence[str]] = None) -> Dict[str, float]:
    s = _score(text, axes, scored_axes, DETECTORS_V2F)
    if "casing" in s and s["casing"] == 0.0 and axes.get("casing") == "normal":
        ident = _casing_identifiable(axes.get("tone", "neutral"), axes.get("signoff", "none"),
                                     axes.get("format", "plain"), axes.get("verbosity", "normal"))
        if not ident and v1.detect_casing(text) == "lower":
            s["casing"] = 1.0
    return s


def aggregate(per_text: List[Dict[str, float]], scored_axes: Sequence[str]) -> Dict:
    """Same aggregation as steer.eval.personalization_eval.evaluate_generation."""
    n = len(per_text)
    agg = {a: (sum(s[a] for s in per_text) / n if n else 0.0) for a in scored_axes}
    style_parts = [agg[a] for a in ("tone", "casing", "signoff") if a in agg]
    return {
        "axis_acc": agg,
        "overall_acc": sum(agg.values()) / len(scored_axes) if scored_axes else 0.0,
        "per_prompt_overall": [sum(s.values()) / len(scored_axes) for s in per_text],
        "format_acc": agg.get("format"),
        "verbosity_match": agg.get("verbosity"),
        "register_match": agg.get("register"),
        "style_match": sum(style_parts) / len(style_parts) if style_parts else None,
    }


def score_texts(texts: Sequence[str], axes: Dict[str, str], scored_axes: Optional[Sequence[str]] = None) -> Dict[str, Dict]:
    scored_axes = list(scored_axes or SCORED_AXES)
    return {
        "v1": aggregate([score_axes_v1(t, axes, scored_axes) for t in texts], scored_axes),
        "v2": aggregate([score_axes_v2(t, axes, scored_axes) for t in texts], scored_axes),
        "v2f": aggregate([score_axes_v2f(t, axes, scored_axes) for t in texts], scored_axes),
    }


def oracle_scores(eval_pairs: Sequence[Tuple[str, str]], axes: Dict[str, str], gen_n: int = 16,
                  scored_axes: Optional[Sequence[str]] = None) -> Dict[str, Dict]:
    """Score the reference targets of the first gen_n eval prompts (the prompts used for generation)."""
    return score_texts([t for _, t in list(eval_pairs)[:gen_n]], axes, scored_axes)


def reachable_targets(eval_pairs: Sequence[Tuple[str, str]], tok, gen_n: int = 16, max_new_tokens: int = 64) -> List[str]:
    """What a perfect model can emit under the protocol: the target tokenized exactly as in training
    (steer/common/textbatch.build_lm_batch: tok(target, add_special_tokens=False) + [eos]) cut to max_new_tokens and
    decoded with skip_special_tokens=True, as the generation path decodes. Long targets (upper case, verbose, numbered,
    with a sign-off) exceed 64 tokens, so their sign-off is cut off even for a perfect model."""
    out = []
    for _, t in list(eval_pairs)[:gen_n]:
        ids = tok(t, add_special_tokens=False).input_ids
        if tok.eos_token_id is not None:
            ids = ids + [tok.eos_token_id]
        out.append(tok.decode(ids[:max_new_tokens], skip_special_tokens=True))
    return out


def oracle_scores_reachable(eval_pairs: Sequence[Tuple[str, str]], axes: Dict[str, str], tok, gen_n: int = 16,
                            max_new_tokens: int = 64, scored_axes: Optional[Sequence[str]] = None) -> Dict[str, Dict]:
    """Reachable ceiling under the generation protocol (targets truncated to max_new_tokens tokens of this tokenizer)."""
    return score_texts(reachable_targets(eval_pairs, tok, gen_n, max_new_tokens), axes, scored_axes)
