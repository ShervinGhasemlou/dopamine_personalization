"""Prompt-only baseline: prepend a natural-language preference profile.

This is the baseline most likely to be strong; we must not handicap it. The
profile is a clear, well-formed instruction built from the user's axis values.
"""

from typing import Dict

NAME = "prompt_only"

_AXIS_PHRASES = {
    "verbosity": {
        "terse": "Keep answers very short and to the point.",
        "normal": "Use a normal level of detail.",
        "verbose": "Give thorough, detailed answers.",
    },
    "tone": {
        "formal": "Use a formal tone.",
        "neutral": "Use a neutral tone.",
        "casual": "Use a casual, friendly tone.",
    },
    "format": {
        "plain": "Answer in plain prose.",
        "bullets": "Format the answer as a bulleted list using '- '.",
        "numbered": "Format the answer as a numbered list (1., 2., ...).",
        "json": "Format the answer as a JSON object.",
    },
    "casing": {
        "normal": "Use normal capitalization.",
        "lower": "Write everything in lowercase.",
        "upper": "WRITE EVERYTHING IN UPPERCASE.",
    },
    "signoff": {
        "none": "Do not add a sign-off.",
        "cheers": "End the message with 'Cheers,'.",
        "best": "End the message with 'Best,'.",
    },
    "register": {
        "nautical": "Use nautical, seafaring vocabulary.",
        "culinary": "Use culinary, cooking vocabulary.",
        "legal": "Use formal legal vocabulary.",
        "gaming": "Use video-gaming vocabulary.",
        "medical": "Use clinical, medical vocabulary.",
        "neutral": "Use plain, neutral vocabulary.",
    },
}


def build_profile_text(axes: Dict[str, str]) -> str:
    lines = []
    for axis, val in axes.items():
        phrase = _AXIS_PHRASES.get(axis, {}).get(val)
        if phrase:
            lines.append(phrase)
    rules = " ".join(lines)
    return (
        "You are a helpful assistant. Follow these style preferences exactly: "
        + rules
        + "\n\n"
    )
