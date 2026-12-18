"""Personalization eval: generate text and score style axes with rule-based detectors.

The synthetic targets use cleanly detectable style markers, so these detectors are
exact for well-formed outputs and degrade gracefully otherwise.
"""

import re
from typing import Dict, List, Optional, Tuple

import torch
from steer.common.config import SCORED_AXES
from steer.data.synthetic_users import REGISTER_SIGNATURES


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    tok,
    prompt: str,
    device: str,
    prefix: str = "",
    max_new_tokens: int = 64,
) -> str:
    full = prefix + prompt
    enc = tok(full, return_tensors="pt").to(device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        pad_token_id=tok.pad_token_id,
    )
    new_tokens = out[0, enc["input_ids"].shape[1] :]
    return tok.decode(new_tokens, skip_special_tokens=True)


def detect_format(text: str) -> str:
    t = text.strip()
    if t.startswith("{") and "facts" in t.lower():
        return "json"
    lines = [ln for ln in t.splitlines() if ln.strip()]
    if lines and sum(ln.strip().startswith("- ") for ln in lines) >= max(
        1, len(lines) // 2
    ):
        return "bullets"
    if lines and sum(bool(re.match(r"^\s*\d+\.", ln)) for ln in lines) >= max(
        1, len(lines) // 2
    ):
        return "numbered"
    return "plain"


def detect_casing(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "normal"
    if all(c.islower() for c in letters):
        return "lower"
    if all(c.isupper() for c in letters):
        return "upper"
    return "normal"


def detect_tone(text: str) -> str:
    low = text.strip().lower()
    if low.startswith("dear reader"):
        return "formal"
    if low.startswith("hey!") or low.startswith("hey "):
        return "casual"
    return "neutral"


def detect_signoff(text: str) -> str:
    low = text.lower()
    if "cheers," in low:
        return "cheers"
    if "best," in low:
        return "best"
    return "none"


def detect_verbosity(text: str) -> str:
    n = len(text.split())
    if n < 18:
        return "terse"
    if n > 38:
        return "verbose"
    return "normal"


def detect_register(text: str) -> str:
    """Argmax over registers by count of their unique signature words; 'neutral'
    when none appear (so a non-personalized output scores 0 on any register).
    Matches whole words to avoid cross-register substring collisions."""
    words = re.findall(r"[a-z]+", text.lower())
    counts = {w: words.count(w) for w in set(words)}
    best, best_count = "neutral", 0
    for reg, sigs in REGISTER_SIGNATURES.items():
        c = sum(counts.get(w, 0) for w in sigs)
        if c > best_count:
            best, best_count = reg, c
    return best


_DETECTORS = {
    "verbosity": detect_verbosity,
    "tone": detect_tone,
    "format": detect_format,
    "casing": detect_casing,
    "signoff": detect_signoff,
    "register": detect_register,
}


def score_axes(
    text: str, axes: Dict[str, str], scored_axes: Optional[List[str]] = None
) -> Dict[str, float]:
    """Per-axis 1.0/0.0 correctness of the generated text vs the user's axes."""
    scored_axes = scored_axes or SCORED_AXES
    out: Dict[str, float] = {}
    for axis in scored_axes:
        pred = _DETECTORS[axis](text)
        out[axis] = float(pred == axes.get(axis))
    return out


def evaluate_generation(
    model: torch.nn.Module,
    tok,
    eval_pairs: List[Tuple[str, str]],
    axes: Dict[str, str],
    device: str,
    prefix: str = "",
    gen_n: int = 20,
    max_new_tokens: int = 64,
    scored_axes: Optional[List[str]] = None,
) -> Dict:
    """Generate on the first gen_n eval prompts, score each scored axis.

    Returns aggregate axis accuracies plus a per-prompt overall score list (used
    by the driver to compute rule-based judge win-rates between methods). Some
    convenience keys (format_acc / style_match / register_match) are present only
    when the corresponding axes are scored for the active task.
    """
    scored_axes = scored_axes or SCORED_AXES
    per_axis_sum: Dict[str, float] = {a: 0.0 for a in scored_axes}
    overall_scores: List[float] = []
    n = min(gen_n, len(eval_pairs))
    for prompt, _ in eval_pairs[:n]:
        gen = generate(
            model, tok, prompt, device, prefix=prefix, max_new_tokens=max_new_tokens
        )
        s = score_axes(gen, axes, scored_axes)
        for a in scored_axes:
            per_axis_sum[a] += s[a]
        overall_scores.append(sum(s.values()) / len(scored_axes))
    agg = {a: (per_axis_sum[a] / n if n else 0.0) for a in scored_axes}
    style_parts = [agg[a] for a in ("tone", "casing", "signoff") if a in agg]
    out: Dict = {
        "axis_acc": agg,
        "overall_acc": sum(agg.values()) / len(scored_axes) if scored_axes else 0.0,
        "per_prompt_overall": overall_scores,
    }
    out["format_acc"] = agg.get("format")
    out["verbosity_match"] = agg.get("verbosity")
    out["register_match"] = agg.get("register")
    out["style_match"] = sum(style_parts) / len(style_parts) if style_parts else None
    return out


def win_rate(method_scores: List[float], other_scores: List[float]) -> float:
    """Fraction of prompts where method beats other (tie counts 0.5)."""
    n = min(len(method_scores), len(other_scores))
    if n == 0:
        return 0.0
    wins = 0.0
    for a, b in zip(method_scores[:n], other_scores[:n]):
        wins += 1.0 if a > b else (0.5 if a == b else 0.0)
    return wins / n
