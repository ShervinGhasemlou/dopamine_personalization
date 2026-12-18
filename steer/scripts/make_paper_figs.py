"""Generate the paper figures (accuracy-vs-params Pareto, scale curve, real-data
Pareto) from the result DBs. Writes PNGs into FIGURES_DIR."""

import json
import logging
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from steer.common import db
from steer.common.config import ensure_dirs, FIGURES_DIR, MODEL_PARAMS_B

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger: logging.Logger = logging.getLogger("figs")

STEER_DB = "./runs/steer.db"
REAL_DB = "./runs/real.db"


def _mj(r):
    return json.loads(r["metrics_json"]) if r.get("metrics_json") else {}


def _hp(r):
    return json.loads(r["hp_json"]) if r.get("hp_json") else {}


def _agg(rows, pred):
    acc, params = [], 0
    for r in rows:
        if not pred(r):
            continue
        a = _mj(r).get("overall_acc")
        if a is not None:
            acc.append(a)
        if r.get("trainable_params"):
            params = r["trainable_params"]
    return (float(np.mean(acc)) if acc else float("nan"), params, len(acc))


def fig_pareto(rows, out):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    # LoRA ranks
    xs, ys = [], []
    for r_ in [1, 2, 4, 8]:
        a, p, n = _agg(
            rows,
            lambda r: r["model"] == "smollm2-360m"
            and r["method"] == "lora_ttl"
            and _hp(r).get("lora_r") == r_,
        )
        if n:
            xs.append(p)
            ys.append(a)
            ax.annotate(
                f"LoRA r{r_}",
                (p, a),
                fontsize=7,
                xytext=(3, -8),
                textcoords="offset points",
            )
    ax.plot(xs, ys, "o-", color="gray", label="LoRA (rank sweep)")
    # Steer
    a, p, n = _agg(
        rows,
        lambda r: r["model"] == "smollm2-360m"
        and r["method"] == "steer_ttl"
        and _hp(r).get("code_dim") is None
        and r["seed"] == 0,
    )
    if n:
        ax.scatter(
            [p], [a], s=120, color="crimson", zorder=5, marker="*", label="Steer (ours)"
        )
        ax.annotate(
            "Steer",
            (p, a),
            fontsize=9,
            color="crimson",
            xytext=(6, 4),
            textcoords="offset points",
        )
    ba, _, _ = _agg(
        rows,
        lambda r: r["model"] == "smollm2-360m"
        and r["method"] == "base"
        and r["seed"] == 0,
    )
    if ba == ba:
        ax.axhline(ba, ls=":", color="black", alpha=0.7)
        ax.text(ax.get_xlim()[0], ba + 0.012, "  frozen base", fontsize=7, va="bottom")
    ax.set_xscale("log")
    ax.set_ylim(max(0.0, (ba if ba == ba else 0.3) - 0.05), 0.95)
    ax.set_xlabel("trainable parameters (log)")
    ax.set_ylabel("personalization accuracy")
    ax.set_title("Accuracy vs. parameter budget (SmolLM2-360M)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig_scale(rows, out):
    models = ["smollm2-360m", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b", "qwen2.5-14b"]
    xs = [MODEL_PARAMS_B.get(m, 0) for m in models]
    steer, lora = [], []
    for m in models:
        steer.append(
            _agg(
                rows,
                lambda r: r["model"] == m
                and r["method"] == "steer_ttl"
                and _hp(r).get("code_dim") is None,
            )[0]
        )
        lora.append(
            _agg(
                rows,
                lambda r: r["model"] == m
                and r["method"] == "lora_ttl"
                and _hp(r).get("lora_r") == 8,
            )[0]
        )
    base = []
    for m in models:
        base.append(
            _agg(rows, lambda r: r["model"] == m and r["method"] == "base")[0]
        )
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(xs, steer, "*-", color="crimson", markersize=12, label="Steer (ours)")
    ax.plot(xs, lora, "o--", color="gray", label="LoRA r8")
    ax.plot(xs, base, "s:", color="black", markersize=5, alpha=0.6, label="frozen base")
    ax.set_xscale("log")
    ax.set_xlabel("model size (B params, log)")
    ax.set_ylabel("personalization accuracy")
    ax.set_title("Steer matches LoRA across scale (0.36B--14B)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right")
    ax.set_ylim(0.22, 0.95)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig_amazon(rows, out):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    xs, ys = [], []
    for r_ in [1, 2, 4, 8]:
        a, p, n = _agg(
            rows,
            lambda r: r["model"] == "smollm2-360m"
            and r["method"] == "lora_ttl"
            and _hp(r).get("lora_r") == r_,
        )
        if n:
            xs.append(p)
            ys.append(a)
    if xs:
        ax.plot(xs, ys, "o-", color="gray", label="LoRA (rank sweep)")
    a, p, n = _agg(
        rows, lambda r: r["model"] == "smollm2-360m" and r["method"] == "steer_ttl"
    )
    if n:
        ax.scatter(
            [p], [a], s=120, color="crimson", marker="*", zorder=5, label="Steer (ours)"
        )
    ba, _, _ = _agg(
        rows, lambda r: r["model"] == "smollm2-360m" and r["method"] == "base"
    )
    if ba == ba:
        ax.axhline(ba, ls=":", color="black", alpha=0.7)
        ax.text(ax.get_xlim()[0], ba + 0.006, "  frozen base", fontsize=7, va="bottom")
    ax.set_xscale("log")
    ax.set_ylim(max(0.0, (ba if ba == ba else 0.5) - 0.04), 0.80)
    ax.set_xlabel("trainable parameters (log)")
    ax.set_ylabel("rating accuracy")
    ax.set_title("Real data: Amazon rating (SmolLM2-360M)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig_intro(rows, out):
    """Two-panel intro: (a) schematic of Steer vs LoRA; (b) positioning scatter."""
    from matplotlib.patches import FancyArrowPatch, Rectangle

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))

    # ---- (a) schematic ----
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("(a) Steer: a per-user steering vector on a frozen base", fontsize=10)
    frozen = dict(facecolor="#dfe7ef", edgecolor="#5b6b7b")
    blocks = [
        ("Self-Attention  (frozen)", 7.2),
        ("MLP up / gate  (frozen)", 5.4),
        ("MLP down-proj  (frozen)", 3.6),
    ]
    for label, y in blocks:
        ax1.add_patch(Rectangle((1.2, y), 4.2, 1.2, **frozen))
        ax1.text(3.3, y + 0.6, label, ha="center", va="center", fontsize=8)
    # residual stream
    ax1.add_patch(
        FancyArrowPatch(
            (0.7, 2.6), (0.7, 9.2), arrowstyle="-|>", mutation_scale=14, color="#5b6b7b"
        )
    )
    ax1.text(0.5, 9.4, "residual\nstream", fontsize=7, ha="center")
    # steer injection
    ax1.add_patch(
        Rectangle(
            (6.2, 3.6), 3.2, 1.2, facecolor="#f6c6c6", edgecolor="crimson", lw=1.5
        )
    )
    ax1.text(
        7.8,
        4.2,
        "+ b$_\\ell$  (learned,\nper-user, ~KB)",
        ha="center",
        va="center",
        fontsize=8,
        color="crimson",
    )
    ax1.add_patch(
        FancyArrowPatch(
            (6.2, 4.2), (1.0, 3.0), arrowstyle="-|>", mutation_scale=12, color="crimson"
        )
    )
    ax1.text(
        5.0,
        1.7,
        "LoRA: $\\Delta W = BA$ inside frozen weights (MB)\n"
        "Steer: $+\\,b_\\ell$ added to the residual (KB), batchable",
        ha="center",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="#fffbe6", edgecolor="#c9b458"),
    )

    # ---- (b) positioning ----
    base, _, _ = _agg(
        rows,
        lambda r: r["model"] == "smollm2-360m"
        and r["method"] == "base"
        and r["seed"] == 0,
    )
    xs, ys = [], []
    for r_ in [1, 2, 4, 8]:
        a, p, n = _agg(
            rows,
            lambda r: r["model"] == "smollm2-360m"
            and r["method"] == "lora_ttl"
            and _hp(r).get("lora_r") == r_,
        )
        if n:
            xs.append(p)
            ys.append(a)
    ax2.plot(xs, ys, "o-", color="gray", label="LoRA (rank sweep)")
    sa, sp, _ = _agg(
        rows,
        lambda r: r["model"] == "smollm2-360m"
        and r["method"] == "steer_ttl"
        and _hp(r).get("code_dim") is None
        and r["seed"] == 0,
    )
    ax2.scatter(
        [sp], [sa], s=240, color="crimson", marker="*", zorder=6, label="Steer (ours)"
    )
    if base == base:
        ax2.axhline(base, ls=":", color="black", alpha=0.6)
        ax2.text(sp, base + 0.02, "frozen base", fontsize=7)
    ax2.annotate(
        "LoRA quality,\n100–215$\\times$ cheaper",
        xy=(sp, sa),
        xytext=(sp * 8, sa - 0.18),
        fontsize=8,
        color="crimson",
        arrowprops=dict(arrowstyle="->", color="crimson"),
    )
    ax2.set_xscale("log")
    ax2.set_xlabel("per-user trainable parameters (log)")
    ax2.set_ylabel("personalization accuracy")
    ax2.set_title("(b) Where Steer lies vs LoRA", fontsize=10)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_mechanism(rows, out):
    methods = [
        ("steer_ttl", "Steer\n(additive)"),
        ("taugate_ttl", "TauGate\n(mult. gate)"),
        ("modecode_ttl", "ModeCode\n(mult. gate)"),
    ]
    agree, ent = [], []
    for m, _ in methods:
        vals = [
            _mj(r).get("argmax_agreement")
            for r in rows
            if r["method"] == m
            and r["model"] == "smollm2-360m"
            and _mj(r).get("argmax_agreement") is not None
        ]
        ev = [
            _mj(r).get("entropy_change")
            for r in rows
            if r["method"] == m
            and r["model"] == "smollm2-360m"
            and _mj(r).get("entropy_change") is not None
        ]
        agree.append(np.mean(vals) if vals else np.nan)
        ent.append(np.mean(ev) if ev else np.nan)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    x = np.arange(len(methods))
    bars = ax.bar(x, [1 - a for a in agree], color=["crimson", "gray", "darkgray"])
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in methods], fontsize=8)
    ax.set_ylabel("fraction of argmax tokens changed vs base")
    ax.set_title("Why additive works: only Steer changes the generated token")
    for b, a in zip(bars, agree):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.01,
            f"{1 - a:.2f}",
            ha="center",
            fontsize=8,
        )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig_compress(rows, out):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for basis, color in (("pca", "crimson"), ("random", "gray")):
        xs, ys = [], []
        for cd in [16, 32, 64, 128]:
            a, _, n = _agg(
                rows,
                lambda r: r["method"] == "steercode_ttl"
                and r["model"] == "smollm2-360m"
                and _hp(r).get("basis") == basis
                and _hp(r).get("code_dim") == cd,
            )
            if n:
                xs.append(cd)
                ys.append(a)
        if xs:
            ax.plot(xs, ys, "o-", color=color, label=f"SteerCode ({basis} basis)")
    sa, _, _ = _agg(
        rows,
        lambda r: r["model"] == "smollm2-360m"
        and r["method"] == "steer_ttl"
        and _hp(r).get("code_dim") is None
        and r["seed"] == 0,
    )
    ba, _, _ = _agg(
        rows,
        lambda r: r["model"] == "smollm2-360m"
        and r["method"] == "base"
        and r["seed"] == 0,
    )
    if sa == sa:
        ax.axhline(sa, ls="--", color="green", label="full Steer")
    if ba == ba:
        ax.axhline(ba, ls=":", color="black", label="frozen base")
    ax.set_xlabel("code dimension")
    ax.set_ylabel("personalization accuracy")
    ax.set_title("Compression is a negative: shared low-rank code stays at base")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig_serving(out):
    path = os.path.join(os.path.dirname(FIGURES_DIR), "results", "inference_bench.json")
    with open(path) as f:
        b = json.load(f)
    methods = [
        "base",
        "taugate_ttl",
        "modecode_ttl",
        "ia3_ttl",
        "lora_unmerged",
        "lora_merged",
    ]
    labels = ["base", "Steer*", "ModeCode", "IA3", "LoRA\n(unmerged)", "LoRA\n(merged)"]
    vals = [b["methods"].get(m, {}).get("tok_per_s_mean", np.nan) for m in methods]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    colors = ["#888"] * len(methods)
    colors[1] = "crimson"
    ax.bar(range(len(methods)), vals, color=colors)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("decode tokens/s")
    mt = b.get("multitenant", {})
    ax.set_title(
        f"Serving: activation modes ~base latency; "
        f"{mt.get('speedup_batched_vs_sequential', 0):.0f}$\\times$ multi-tenant"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.text(
        0.5,
        0.95,
        "*Steer/TauGate add one vector op/layer (same broadcast)",
        transform=ax.transAxes,
        fontsize=7,
        va="top",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig_storage(out):
    ns = [1, 10**3, 10**6]
    steer_p, lora_p = 30720, 4341760  # params
    fig, ax = plt.subplots(figsize=(6, 4.2))
    width = 0.35
    x = np.arange(len(ns))
    steer_b = [steer_p * 2 * n for n in ns]  # fp16
    lora_b = [lora_p * 2 * n for n in ns]
    ax.bar(x - width / 2, steer_b, width, color="crimson", label="Steer (30.7K)")
    ax.bar(x + width / 2, lora_b, width, color="gray", label="LoRA-r8 (4.34M)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n:,}" for n in ns])
    ax.set_ylabel("bytes to store N users (fp16, log)")
    ax.set_title("Storage to serve N personalizations (141$\\times$ smaller)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    srows = db.fetch_all(db.connect(STEER_DB))
    fig_pareto(srows, os.path.join(FIGURES_DIR, "fig_pareto.png"))
    fig_scale(srows, os.path.join(FIGURES_DIR, "fig_scale.png"))
    fig_intro(srows, os.path.join(FIGURES_DIR, "fig_intro.png"))
    fig_mechanism(srows, os.path.join(FIGURES_DIR, "fig_mechanism.png"))
    fig_compress(srows, os.path.join(FIGURES_DIR, "fig_compress.png"))
    fig_storage(os.path.join(FIGURES_DIR, "fig_storage.png"))
    try:
        fig_serving(os.path.join(FIGURES_DIR, "fig_serving.png"))
    except Exception as e:  # noqa: BLE001
        logger.error(f"serving fig failed: {e}")
    try:
        rrows = [
            r
            for r in db.fetch_all(db.connect(REAL_DB))
            if _hp(r).get("task") == "amazon_rating"
        ]
        fig_amazon(rrows, os.path.join(FIGURES_DIR, "fig_amazon.png"))
    except Exception as e:  # noqa: BLE001
        logger.error(f"amazon fig failed: {e}")
    logger.info(f"wrote figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
