"""Central configuration: model paths, preference axes, hyperparameters, grid."""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HF_HUB = os.path.expanduser("~/.cache/huggingface/hub")
RESULTS_ROOT = os.environ.get("STEER_HOME", os.path.abspath("./runs"))
DB_PATH = os.path.join(RESULTS_ROOT, "state.db")
RESULTS_DIR = os.path.join(RESULTS_ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_ROOT, "figures")
LOGS_DIR = os.path.join(RESULTS_ROOT, "logs")


def _snapshot(repo_dirname: str) -> str:
    """Resolve a local HF snapshot dir to an absolute path (offline)."""
    base = os.path.join(HF_HUB, repo_dirname, "snapshots")
    if not os.path.isdir(base):
        # Fall back to the hub id; transformers may still resolve it offline.
        return repo_dirname.replace("models--", "").replace("--", "/")
    snaps = sorted(os.listdir(base))
    return os.path.join(base, snaps[-1])


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_dirname: str
    hidden_size: int
    intermediate_size: int
    num_layers: int
    dtype: str = "float32"  # float32 for small (clean no-op); bfloat16 for large
    attn: str = "eager"  # "sdpa" for large models (faster/less memory)
    family: str = "qwen2.5"

    @property
    def path(self) -> str:
        return _snapshot(self.repo_dirname)


MODELS: Dict[str, ModelSpec] = {
    "smollm2-360m": ModelSpec(
        name="smollm2-360m",
        repo_dirname="models--HuggingFaceTB--SmolLM2-360M",
        hidden_size=960,
        intermediate_size=2560,
        num_layers=32,
        family="smollm2",
    ),
    # ---- Qwen2.5 scale ladder (same SwiGLU architecture) ----
    "qwen2.5-0.5b": ModelSpec(
        name="qwen2.5-0.5b",
        repo_dirname="models--Qwen--Qwen2.5-0.5B",
        hidden_size=896,
        intermediate_size=4864,
        num_layers=24,
    ),
    "qwen2.5-1.5b": ModelSpec(
        name="qwen2.5-1.5b",
        repo_dirname="models--Qwen--Qwen2.5-1.5B-Instruct",
        hidden_size=1536,
        intermediate_size=8960,
        num_layers=28,
        dtype="bfloat16",
        attn="sdpa",
    ),
    "qwen2.5-3b": ModelSpec(
        name="qwen2.5-3b",
        repo_dirname="models--Qwen--Qwen2.5-3B-Instruct",
        hidden_size=2048,
        intermediate_size=11008,
        num_layers=36,
        dtype="bfloat16",
        attn="sdpa",
    ),
    "qwen2.5-7b": ModelSpec(
        name="qwen2.5-7b",
        repo_dirname="models--Qwen--Qwen2.5-7B",
        hidden_size=3584,
        intermediate_size=18944,
        num_layers=28,
        dtype="bfloat16",
        attn="sdpa",
    ),
    "qwen2.5-14b": ModelSpec(
        name="qwen2.5-14b",
        repo_dirname="models--Qwen--Qwen2.5-14B-Instruct",
        hidden_size=5120,
        intermediate_size=13824,
        num_layers=48,
        dtype="bfloat16",
        attn="sdpa",
    ),
    "qwen2.5-32b": ModelSpec(
        name="qwen2.5-32b",
        repo_dirname="models--Qwen--Qwen2.5-32B-Instruct",
        hidden_size=5120,
        intermediate_size=27648,
        num_layers=64,
        dtype="bfloat16",
        attn="sdpa",
    ),
    # ---- Llama-3.x cross-family check (also SwiGLU) ----
    "llama3.2-1b": ModelSpec(
        name="llama3.2-1b",
        repo_dirname="models--meta-llama--Llama-3.2-1B",
        hidden_size=2048,
        intermediate_size=8192,
        num_layers=16,
        dtype="bfloat16",
        attn="sdpa",
        family="llama3",
    ),
    "llama3.2-3b": ModelSpec(
        name="llama3.2-3b",
        repo_dirname="models--meta-llama--Llama-3.2-3B",
        hidden_size=3072,
        intermediate_size=8192,
        num_layers=28,
        dtype="bfloat16",
        attn="sdpa",
        family="llama3",
    ),
    "llama3.1-8b": ModelSpec(
        name="llama3.1-8b",
        repo_dirname="models--meta-llama--Llama-3.1-8B-Instruct",
        hidden_size=4096,
        intermediate_size=14336,
        num_layers=32,
        dtype="bfloat16",
        attn="sdpa",
        family="llama3",
    ),
}

# Scale ladder (same family) for the scaling study.
SCALE_LADDER: List[str] = [
    "qwen2.5-0.5b",
    "qwen2.5-1.5b",
    "qwen2.5-3b",
    "qwen2.5-7b",
    "qwen2.5-14b",
    "qwen2.5-32b",
]
# Approx non-embedding parameter counts (billions) for plotting the x-axis.
MODEL_PARAMS_B: Dict[str, float] = {
    "smollm2-360m": 0.36,
    "qwen2.5-0.5b": 0.5,
    "qwen2.5-1.5b": 1.5,
    "qwen2.5-3b": 3.1,
    "qwen2.5-7b": 7.6,
    "qwen2.5-14b": 14.8,
    "qwen2.5-32b": 32.5,
    "llama3.2-1b": 1.2,
    "llama3.2-3b": 3.2,
    "llama3.1-8b": 8.0,
}

PRIMARY_MODEL = "smollm2-360m"

# ---------------------------------------------------------------------------
# Preference axes for synthetic personalization
# Each axis maps to a set of mutually-exclusive option values. A "user" is a
# sampled assignment over axes. Targets are produced by deterministic rule-based
# transforms (see data/synthetic_users.py).
# ---------------------------------------------------------------------------
AXES: Dict[str, List[str]] = {
    "verbosity": ["terse", "normal", "verbose"],
    "tone": ["formal", "neutral", "casual"],
    "format": ["plain", "bullets", "numbered", "json"],
    "casing": ["normal", "lower", "upper"],
    "signoff": ["none", "cheers", "best"],
}

# Which axes are *active* for personalization scoring (kept small + decisive).
SCORED_AXES: List[str] = ["verbosity", "tone", "format", "casing", "signoff"]

# ---------------------------------------------------------------------------
# Lexical / register task (fairer to magnitude-gated activation modes).
# A user's "register" is a domain vocabulary realized by deterministic
# word/phrase substitution into the neutral prose. The prose structure is
# unchanged, so this is a pure token-distribution shift (not formatting).
# ---------------------------------------------------------------------------
REGISTERS: List[str] = ["nautical", "culinary", "legal", "gaming", "medical"]

AXES_LEXICAL: Dict[str, List[str]] = {
    "register": REGISTERS,
    "verbosity": ["terse", "normal", "verbose"],
}

# Active axes for the lexical task scoring.
SCORED_AXES_LEXICAL: List[str] = ["register", "verbosity"]

# Map a task name to (axes, scored_axes) so the rest of the pipeline can switch
# uniformly. The default "format" task uses the original AXES/SCORED_AXES.
TASKS: List[str] = ["format", "lexical"]


def task_axes(task: str) -> Tuple[Dict[str, List[str]], List[str]]:
    if task == "format":
        return AXES, SCORED_AXES
    if task == "lexical":
        return AXES_LEXICAL, SCORED_AXES_LEXICAL
    raise ValueError(f"unknown task {task}")


# ---------------------------------------------------------------------------
# Method / experiment hyperparameters
# ---------------------------------------------------------------------------
@dataclass
class TauGateHP:
    insertion: str = "mlp_intermediate"  # forward_pre_hook on mlp.down_proj
    layer_subset: str = "last25"  # {all, last25, middle50}
    variant: str = "threshold_gain"  # {gain_only, threshold_only, threshold_gain}
    sharpness_s: float = 3.0  # {1,3,10}
    alpha: float = 0.1  # {0.03,0.1,0.3}
    gamma_init_std: float = 1e-4
    tau_percentile: float = 50.0  # per-channel init percentile of |h|
    calib_batches: int = 4


@dataclass
class ModeCodeHP(TauGateHP):
    code_dim: int = 64  # {16,32,64,128,256}
    proj_seed: int = 1234
    basis: str = "random"  # {random, pca}
    basis_path: str = ""  # npz with B_tau/B_gamma when basis == "pca"


@dataclass
class TrainHP:
    lr: float = 1e-2
    steps: int = 60
    batch_size: int = 4
    max_len: int = 256
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    # LoRA / IA3 use their own (smaller) LR; set below.
    lora_lr: float = 5e-4
    lora_r: int = 8
    lora_alpha: int = 16


@dataclass
class DataHP:
    n_users: int = 100
    n_train: int = 20
    n_eval: int = 100
    n_generic: int = 100  # generic regression held-out prompts
    example_count_sweep: Tuple[int, ...] = (1, 5, 10, 20, 50)
    seed: int = 0


METHODS: List[str] = [
    "base",
    "prompt_only",
    "lora_ttl",
    "ia3_ttl",
    "taugate_ttl",
    "modecode_ttl",
]

# Methods that re-train activation modes only (used by sweeps with --only-methods
# so we avoid re-paying the expensive LoRA/IA3 baselines on every config).
MODE_METHODS: List[str] = ["taugate_ttl", "modecode_ttl"]
BASELINE_METHODS: List[str] = ["base", "prompt_only", "lora_ttl", "ia3_ttl"]

# ---------------------------------------------------------------------------
# Storage dtype sizes (bytes) for per-user delta / transmission accounting.
# ---------------------------------------------------------------------------
DTYPE_BYTES: Dict[str, int] = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1}

# ---------------------------------------------------------------------------
# Large ablation grid (OFAT around a default). Consumed by scripts/launch_grid.py.
# ---------------------------------------------------------------------------
GRID_DEFAULT: Dict[str, object] = {
    "model": "smollm2-360m",
    "task": "format",
    "alpha": 0.1,
    "layers": "last25",
    "sharpness": 3.0,
    "variant": "threshold_gain",
    "code_dim": 64,
    "modecode_basis": "random",
    "n_train": 20,
}

GRID_SWEEPS: Dict[str, List] = {
    "alpha": [0.03, 0.1, 0.3],
    "layers": ["last25", "middle50", "all"],
    "sharpness": [1.0, 3.0, 10.0],
    "variant": ["gain_only", "threshold_only", "threshold_gain"],
    "code_dim": [16, 32, 64, 128, 256],
    "n_train": [1, 5, 10, 20, 50],
    "task": ["format", "lexical"],
    "model": ["smollm2-360m", "qwen2.5-0.5b"],
}


def layer_indices(num_layers: int, subset: str) -> List[int]:
    if subset == "all":
        return list(range(num_layers))
    if subset == "last25":
        k = max(1, num_layers // 4)
        return list(range(num_layers - k, num_layers))
    if subset == "middle50":
        lo = num_layers // 4
        hi = lo + num_layers // 2
        return list(range(lo, hi))
    raise ValueError(f"unknown subset {subset}")


def ensure_dirs() -> None:
    for d in (RESULTS_ROOT, RESULTS_DIR, FIGURES_DIR, LOGS_DIR):
        os.makedirs(d, exist_ok=True)
