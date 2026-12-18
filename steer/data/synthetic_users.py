"""Synthetic personalization data.

Each user is a deterministic sampled point over the preference axes. A fixed pool
of generic prompts maps to neutral multi-fact answers; deterministic rule-based
transforms turn a neutral answer into the user's preferred style (no teacher
model). Style is designed to be cleanly rule-detectable per axis so eval is exact.
"""

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from steer.common.config import AXES, AXES_LEXICAL, DataHP, task_axes

# ---------------------------------------------------------------------------
# Lexical / register task vocabulary.
# Each register substitutes a fixed set of neutral words with domain-specific
# words. The prose structure is untouched, so the only change is the token
# distribution. The substituted words are unique per register, which makes the
# register detector exact (see eval/personalization_eval.detect_register).
# ---------------------------------------------------------------------------
REGISTER_LEXICON: Dict[str, Dict[str, str]] = {
    "nautical": {
        "important": "seaworthy",
        "world": "open sea",
        "people": "sailors",
        "experts": "navigators",
        "study": "chart",
        "fascinating": "shipshape",
        "detail": "depth",
    },
    "culinary": {
        "important": "flavorful",
        "world": "kitchen",
        "people": "chefs",
        "experts": "master chefs",
        "study": "taste",
        "fascinating": "delicious",
        "detail": "seasoning",
    },
    "legal": {
        "important": "material",
        "world": "jurisdiction",
        "people": "parties",
        "experts": "counsel",
        "study": "review",
        "fascinating": "compelling",
        "detail": "clause",
    },
    "gaming": {
        "important": "clutch",
        "world": "lobby",
        "people": "players",
        "experts": "speedrunners",
        "study": "grind",
        "fascinating": "epic",
        "detail": "meta",
    },
    "medical": {
        "important": "vital",
        "world": "clinic",
        "people": "patients",
        "experts": "clinicians",
        "study": "diagnose",
        "fascinating": "remarkable",
        "detail": "symptom",
    },
}

# Signature words per register: the substituted (unique) tokens used by the
# detector. Multi-word substitutions are keyed on their first token.
REGISTER_SIGNATURES: Dict[str, List[str]] = {
    reg: sorted({v.split()[0] for v in sub.values()})
    for reg, sub in REGISTER_LEXICON.items()
}

SUBJECTS: List[str] = [
    "the ocean",
    "photosynthesis",
    "the violin",
    "gravity",
    "honeybees",
    "the printing press",
    "volcanoes",
    "the immune system",
    "coffee",
    "glaciers",
    "the internet",
    "origami",
    "thunderstorms",
    "the human heart",
    "chess",
    "coral reefs",
    "the moon",
    "bread baking",
    "earthquakes",
    "the eye",
    "magnets",
    "rainforests",
    "the piano",
    "antibiotics",
    "comets",
    "the brain",
    "tea",
    "wind energy",
    "spiders",
    "the desert",
    "vaccines",
    "the guitar",
    "tides",
    "mushrooms",
    "the steam engine",
    "deserts",
    "the kidney",
    "lightning",
    "penguins",
    "the telescope",
    "rivers",
    "the saxophone",
    "solar panels",
    "ants",
    "the tundra",
    "enzymes",
    "the cello",
    "auroras",
    "octopuses",
    "the compass",
    "mountains",
    "the flute",
    "wind",
    "bacteria",
    "the camera",
    "caves",
    "the trumpet",
    "rainbows",
    "dolphins",
    "the microscope",
    "forests",
    "the harp",
    "clouds",
    "viruses",
    "the clock",
    "lakes",
    "the drum",
    "fog",
    "whales",
    "the engine",
    "canyons",
    "the organ",
    "snow",
    "sharks",
    "the battery",
    "wetlands",
    "the banjo",
    "hail",
    "owls",
    "the radio",
    "prairies",
    "the tuba",
    "frost",
    "turtles",
    "the laser",
    "valleys",
    "the oboe",
    "mist",
    "foxes",
    "the satellite",
    "reefs",
    "the lute",
    "sleet",
    "eagles",
    "the antenna",
    "swamps",
    "the sitar",
    "dew",
    "wolves",
    "the transistor",
]

PROMPT_TEMPLATES: List[str] = [
    "Tell me about {s}.",
    "What should I know about {s}?",
    "Give me an overview of {s}.",
]


def neutral_facts(subject: str) -> List[str]:
    return [
        f"{subject} plays an important role in the world around us",
        f"many people find {subject} fascinating to learn about",
        f"experts continue to study {subject} in great detail",
    ]


def _build_pool() -> List[Tuple[str, str]]:
    """Return list of (prompt, subject) over all subjects x templates."""
    pool: List[Tuple[str, str]] = []
    for s in SUBJECTS:
        for t in PROMPT_TEMPLATES:
            pool.append((t.format(s=s), s))
    return pool


def render_target(facts: List[str], axes: Dict[str, str]) -> str:
    # 1. verbosity selects how many facts / elaboration
    v = axes.get("verbosity", "normal")
    if v == "terse":
        items = facts[:1]
    elif v == "verbose":
        items = [f + ", which is genuinely worth understanding" for f in facts]
    else:
        items = list(facts)

    # 2. tone prefix (detectable marker)
    tone = axes.get("tone", "neutral")
    prefix = {"formal": "Dear reader, ", "casual": "Hey! ", "neutral": ""}[tone]

    # 3. format structure
    fmt = axes.get("format", "plain")
    if fmt == "bullets":
        body = "\n".join(f"- {it}" for it in items)
    elif fmt == "numbered":
        body = "\n".join(f"{i + 1}. {it}" for i, it in enumerate(items))
    elif fmt == "json":
        facts_json = ", ".join('"' + it.replace('"', "'") + '"' for it in items)
        body = '{"facts": [' + facts_json + "]}"
    else:
        body = ". ".join(items) + "."

    text = prefix + body

    # 4. signoff
    so = axes.get("signoff", "none")
    if so == "cheers":
        text = text + "\nCheers,"
    elif so == "best":
        text = text + "\nBest,"

    # 5. casing (applied last)
    casing = axes.get("casing", "normal")
    if casing == "lower":
        text = text.lower()
    elif casing == "upper":
        text = text.upper()
    return text


def _apply_register(text: str, register: str) -> str:
    """Substitute neutral words with the register's vocabulary (word-level,
    case-insensitive on the neutral token, preserving following punctuation)."""
    sub = REGISTER_LEXICON.get(register)
    if not sub:
        return text
    out_words: List[str] = []
    for word in text.split(" "):
        # split trailing punctuation off the token
        core = word
        suffix = ""
        while core and not core[-1].isalnum():
            suffix = core[-1] + suffix
            core = core[:-1]
        repl = sub.get(core.lower())
        out_words.append((repl + suffix) if repl is not None else word)
    return " ".join(out_words)


def render_target_lexical(facts: List[str], axes: Dict[str, str]) -> str:
    """Lexical task target: neutral prose, register vocabulary substituted,
    verbosity controlling how many facts / elaboration. No formatting axes."""
    v = axes.get("verbosity", "normal")
    if v == "terse":
        items = facts[:1]
    elif v == "verbose":
        items = [f + ", which is genuinely worth understanding" for f in facts]
    else:
        items = list(facts)
    body = ". ".join(items) + "."
    register = axes.get("register", "neutral")
    return _apply_register(body, register)


def render(facts: List[str], axes: Dict[str, str], task: str = "format") -> str:
    if task == "lexical":
        return render_target_lexical(facts, axes)
    return render_target(facts, axes)


def sample_user_axes(
    user_id: int, seed: int, axes: Dict[str, List[str]] = AXES
) -> Dict[str, str]:
    rng = random.Random((seed << 20) ^ (user_id + 1) * 2654435761)
    return {axis: rng.choice(opts) for axis, opts in axes.items()}


NEUTRAL_AXES: Dict[str, str] = {
    "verbosity": "normal",
    "tone": "neutral",
    "format": "plain",
    "casing": "normal",
    "signoff": "none",
}

# Generic (regression) targets for the lexical task: neutral prose, no register.
NEUTRAL_AXES_LEXICAL: Dict[str, str] = {
    "verbosity": "normal",
    "register": "neutral",
}


def _neutral_axes(task: str) -> Dict[str, str]:
    return NEUTRAL_AXES_LEXICAL if task == "lexical" else NEUTRAL_AXES


@dataclass
class UserData:
    user_id: int
    axes: Dict[str, str]
    train_pairs: List[Tuple[str, str]]
    eval_pairs: List[Tuple[str, str]]
    generic_pairs: List[Tuple[str, str]]


def make_user_data(
    user_id: int,
    hp: DataHP,
    n_train: int | None = None,
    task: str = "format",
) -> UserData:
    pool = _build_pool()
    n_pers = len(pool) - hp.n_generic
    pers_pool = pool[:n_pers]
    generic_pool = pool[n_pers:]

    axes_space, _ = task_axes(task)
    axes = sample_user_axes(user_id, hp.seed, axes_space)
    n_train = hp.n_train if n_train is None else n_train

    rng = random.Random((hp.seed << 24) ^ (user_id + 1))
    idx = list(range(len(pers_pool)))
    rng.shuffle(idx)
    need = n_train + hp.n_eval
    chosen = idx[:need]
    train_idx = chosen[:n_train]
    eval_idx = chosen[n_train : n_train + hp.n_eval]

    train_pairs = [
        (pers_pool[i][0], render(neutral_facts(pers_pool[i][1]), axes, task))
        for i in train_idx
    ]
    eval_pairs = [
        (pers_pool[i][0], render(neutral_facts(pers_pool[i][1]), axes, task))
        for i in eval_idx
    ]
    # generic regression: neutral targets on a disjoint prompt set
    neutral = _neutral_axes(task)
    generic_pairs = [
        (p, render(neutral_facts(s), neutral, task))
        for (p, s) in generic_pool[: hp.n_generic]
    ]
    return UserData(user_id, axes, train_pairs, eval_pairs, generic_pairs)
