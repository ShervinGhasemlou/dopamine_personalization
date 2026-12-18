"""Aggregate SQLite results into comparison tables + figures.

Two layers:
  * the original per-method summary table + bars (back-compat), and
  * the efficiency reframing: a per-cost leaderboard, Pareto fronts (quality vs
    each cost axis), serve-N storage, per-axis accuracy, and ablation curves.

Everything quality-per-cost is computed through `eval.efficiency` so the report
and the figures never disagree.
"""

import argparse
import json
import logging
import os
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from steer.common import db
from steer.common.config import (
    DB_PATH,
    ensure_dirs,
    FIGURES_DIR,
    GRID_DEFAULT,
    METHODS,
    MODELS,
    PRIMARY_MODEL,
    RESULTS_DIR,
    TrainHP,
)
from steer.eval import efficiency as eff

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger: logging.Logger = logging.getLogger("plot")

METRICS = [
    "eval_ce",
    "overall_acc",
    "mask_sparsity",
    "gain_abs_max",
    "format_acc",
    "verbosity_match",
    "style_match",
    "register_match",
    "win_vs_base",
    "win_vs_prompt",
    "kl_drift",
    "generic_ce_delta",
    "trainable_params",
    "optimizer_bytes",
    "peak_mem_bytes",
    "adapt_seconds",
]

# hp fields we read back to group / filter ablations.
_HP_FIELDS = ["task", "n_train", "variant", "subset", "alpha", "s", "code_dim"]


def _mean(xs: List[float]) -> float:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


# ---------------------------------------------------------------------------
# Loading / grouping
# ---------------------------------------------------------------------------
def merge_row(r: Dict) -> Dict:
    """Flatten metrics_json + hp_json onto the row (promoted cols win)."""
    merged = dict(r)
    mj = r.get("metrics_json")
    if mj:
        try:
            for k, v in json.loads(mj).items():
                if merged.get(k) is None:
                    merged[k] = v
        except (ValueError, TypeError):
            pass
    hp: Dict = {}
    hj = r.get("hp_json")
    if hj:
        try:
            hp = json.loads(hj)
        except (ValueError, TypeError):
            hp = {}
    merged["_hp"] = hp
    merged.setdefault("task", hp.get("task", "format"))
    return merged


def _hp_get(row: Dict, field: str, default=None):
    return row.get("_hp", {}).get(field, default)


def aggregate(rows: List[Dict]) -> Dict[str, Dict[str, float]]:
    """Per-method means (collapsing every other key) — the back-compat table."""
    by_method: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rows:
        merged = merge_row(r)
        for m in METRICS:
            v = merged.get(m)
            if isinstance(v, (int, float)):
                by_method[r["method"]][m].append(v)
    agg: Dict[str, Dict[str, float]] = {}
    for method, md in by_method.items():
        agg[method] = {m: _mean(v) for m, v in md.items()}
        agg[method]["n"] = float(len(md.get("eval_ce", [])))
    return agg


def aggregate_by(
    rows: List[Dict], keyfn: Callable[[Dict], Tuple]
) -> Dict[Tuple, Dict[str, float]]:
    """Group merged rows by an arbitrary key, returning mean metrics per group."""
    buckets: Dict[Tuple, Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rows:
        merged = merge_row(r)
        key = keyfn(merged)
        for m in METRICS:
            v = merged.get(m)
            if isinstance(v, (int, float)):
                buckets[key][m].append(v)
    out: Dict[Tuple, Dict[str, float]] = {}
    for key, md in buckets.items():
        out[key] = {m: _mean(v) for m, v in md.items()}
        out[key]["n"] = float(len(md.get("eval_ce", [])))
    return out


def _matches_default_config(row: Dict) -> bool:
    """True if a mode-method row uses the grid default hp (so the leaderboard
    compares like-for-like). Baselines have no such fields and always pass."""
    for field, gkey in (
        ("variant", "variant"),
        ("subset", "layers"),
        ("alpha", "alpha"),
        ("s", "sharpness"),
        ("code_dim", "code_dim"),
    ):
        v = _hp_get(row, field)
        if v is None:
            continue
        if v != GRID_DEFAULT[gkey]:
            return False
    return True


# ---------------------------------------------------------------------------
# Efficiency leaderboard
# ---------------------------------------------------------------------------
def efficiency_rows(
    rows: List[Dict],
    model: str,
    task: str,
    n_train: int,
    steps: int,
    tokens_per_step: int,
) -> List[eff.EfficiencyRow]:
    spec = MODELS[model]
    cell = [
        r
        for r in (merge_row(x) for x in rows)
        if r.get("model") == model
        and r.get("task", "format") == task
        and int(_hp_get(r, "n_train", n_train) or n_train) == n_train
        and _matches_default_config(r)
    ]
    if not cell:
        return []
    by_method: Dict[str, List[Dict]] = defaultdict(list)
    for r in cell:
        by_method[r["method"]].append(r)

    def agg_method(rs: List[Dict]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for m in METRICS:
            vals = [x.get(m) for x in rs if isinstance(x.get(m), (int, float))]
            if vals:
                out[m] = float(np.mean(vals))
        out["n"] = float(len(rs))
        return out

    if "base" not in by_method:
        return []
    base_metrics = agg_method(by_method["base"])
    out: List[eff.EfficiencyRow] = []
    for method in METHODS:
        if method == "base" or method not in by_method:
            continue
        rs = by_method[method]
        hp = rs[0].get("_hp", {})
        row = eff.compute_row(
            method,
            agg_method(rs),
            base_metrics,
            spec,
            hp,
            steps=steps,
            tokens_per_step=tokens_per_step,
        )
        out.append(row)
    return out


_LEADERBOARD_COLS = [
    ("dnll", "Δnll"),
    ("dacc", "Δacc"),
    ("dnll_per_param", "Δnll/param"),
    ("dnll_per_optbyte", "Δnll/optB"),
    ("dnll_per_adaptflop", "Δnll/aFLOP"),
    ("dnll_per_storedbyte_fp16", "Δnll/B(fp16)"),
    ("dnll_per_kl", "Δnll/KL"),
]


def leaderboard_table(eff_rows: List[eff.EfficiencyRow]) -> str:
    header = f"{'method':<14}" + "".join(f"{lbl:>14}" for _, lbl in _LEADERBOARD_COLS)
    lines = [header, "-" * len(header)]
    flats = [r.flat() for r in eff_rows]
    for f in flats:
        row = f"{f['method']:<14}"
        for key, _ in _LEADERBOARD_COLS:
            v = f.get(key, float("nan"))
            row += f"{v:>14.3e}" if abs(v) < 1e-2 or abs(v) >= 1e4 else f"{v:>14.4f}"
        lines.append(row)
    # ranking footnote: best method per cost-ratio column
    lines.append("-" * len(header))
    for key, lbl in _LEADERBOARD_COLS:
        ranked = sorted(
            (f for f in flats if f.get(key) == f.get(key)),
            key=lambda f: f[key],
            reverse=True,
        )
        if ranked:
            lines.append(f"best {lbl:<12}: {ranked[0]['method']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tables / figures
# ---------------------------------------------------------------------------
def print_table(agg: Dict[str, Dict[str, float]]) -> str:
    cols = [
        "n",
        "eval_ce",
        "overall_acc",
        "win_vs_prompt",
        "generic_ce_delta",
        "trainable_params",
        "adapt_seconds",
    ]
    header = f"{'method':<14}" + "".join(f"{c:>16}" for c in cols)
    lines = [header, "-" * len(header)]
    for method in METHODS:
        if method not in agg:
            continue
        a = agg[method]
        row = f"{method:<14}"
        for c in cols:
            v = a.get(c, float("nan"))
            if c == "trainable_params":
                row += f"{int(v):>16,}" if v == v else f"{'-':>16}"
            elif c == "n":
                row += f"{int(v):>16}"
            else:
                row += f"{v:>16.4f}"
        lines.append(row)
    return "\n".join(lines)


def _bar(ax, agg, metric, title, methods):
    vals = [agg.get(m, {}).get(metric, float("nan")) for m in methods]
    ax.bar(range(len(methods)), vals, color="steelblue")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.3)


def make_summary_figures(agg: Dict[str, Dict[str, float]]) -> List[str]:
    methods = [m for m in METHODS if m in agg]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    _bar(axes[0, 0], agg, "overall_acc", "Personalization accuracy (overall)", methods)
    _bar(axes[0, 1], agg, "win_vs_prompt", "Win-rate vs prompt-only", methods)
    _bar(axes[1, 0], agg, "generic_ce_delta", "Generic CE regression (↓)", methods)
    _bar(axes[1, 1], agg, "eval_ce", "Held-out CE on user targets (↓)", methods)
    fig.tight_layout()
    p1 = os.path.join(FIGURES_DIR, "summary_bars.png")
    fig.savefig(p1, dpi=130)
    plt.close(fig)

    # per-axis accuracy breakdown
    axis_metrics = [
        ("format_acc", "format"),
        ("verbosity_match", "verbosity"),
        ("style_match", "style(tone/case/signoff)"),
        ("register_match", "register"),
    ]
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.8 / max(1, len(methods))
    x = np.arange(len(axis_metrics))
    for i, m in enumerate(methods):
        vals = [agg.get(m, {}).get(k, float("nan")) for k, _ in axis_metrics]
        ax.bar(x + i * width, vals, width=width, label=m)
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels([lbl for _, lbl in axis_metrics], fontsize=9)
    ax.set_ylabel("per-axis accuracy")
    ax.set_title("Per-axis personalization accuracy by method")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p2 = os.path.join(FIGURES_DIR, "per_axis_accuracy.png")
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    return [p1, p2]


def _pareto_front(xs: List[float], ys: List[float]) -> List[int]:
    """Indices on the front minimizing x (cost) while maximizing y (quality)."""
    idx = [i for i in range(len(xs)) if np.isfinite(xs[i]) and np.isfinite(ys[i])]
    idx.sort(key=lambda i: (xs[i], -ys[i]))
    front: List[int] = []
    best_y = -float("inf")
    for i in idx:
        if ys[i] > best_y:
            front.append(i)
            best_y = ys[i]
    return front


def make_pareto_figures(eff_rows: List[eff.EfficiencyRow], tag: str) -> List[str]:
    if not eff_rows:
        return []
    flats = [r.flat() for r in eff_rows]
    cost_axes = [
        ("cost.trainable_params", "trainable params"),
        ("cost.optimizer_bytes", "optimizer-state bytes"),
        ("cost.adapt_flops", "adaptation FLOPs"),
        ("cost.delta_bytes_fp16", "per-user delta bytes (fp16)"),
        ("cost.inference_flops_per_token", "added inference FLOPs/token"),
    ]
    for num_key, num_lbl in (("dnll", "Δnll"), ("dacc", "Δacc")):
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        axes = axes.flatten()
        for ax_i, (ck, clbl) in enumerate(cost_axes):
            ax = axes[ax_i]
            xs = [f.get(ck, float("nan")) for f in flats]
            ys = [f.get(num_key, float("nan")) for f in flats]
            for i, f in enumerate(flats):
                if not (np.isfinite(xs[i]) and np.isfinite(ys[i]) and xs[i] > 0):
                    continue
                ax.scatter(xs[i], ys[i], s=70)
                ax.annotate(
                    f["method"],
                    (xs[i], ys[i]),
                    fontsize=7,
                    xytext=(4, 4),
                    textcoords="offset points",
                )
            front = _pareto_front([x if x and x > 0 else float("nan") for x in xs], ys)
            if len(front) >= 2:
                fx = [xs[i] for i in front]
                fy = [ys[i] for i in front]
                ax.plot(fx, fy, "--", color="crimson", alpha=0.6, label="Pareto front")
                ax.legend(fontsize=7)
            ax.set_xscale("log")
            ax.set_xlabel(clbl + " (log)")
            ax.set_ylabel(num_lbl)
            ax.grid(alpha=0.3)
        axes[-1].axis("off")
        fig.suptitle(f"Pareto: {num_lbl} vs cost  [{tag}]", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        p = os.path.join(FIGURES_DIR, f"pareto_{num_key}_{tag}.png")
        fig.savefig(p, dpi=120)
        plt.close(fig)
    return [
        os.path.join(FIGURES_DIR, f"pareto_dnll_{tag}.png"),
        os.path.join(FIGURES_DIR, f"pareto_dacc_{tag}.png"),
    ]


def make_storage_figure(eff_rows: List[eff.EfficiencyRow], tag: str) -> Optional[str]:
    if not eff_rows:
        return None
    ns = [1, 1_000, 1_000_000]
    methods = [r.method for r in eff_rows]
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.8 / len(ns)
    x = np.arange(len(methods))
    for j, n in enumerate(ns):
        vals = [eff.serve_n_storage(r.cost.stored_params, n, "fp16") for r in eff_rows]
        ax.bar(x + j * width, vals, width=width, label=f"N={n:,}")
    ax.set_yscale("log")
    ax.set_xticks(x + width * (len(ns) - 1) / 2)
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("bytes to serve N users (fp16, log)")
    ax.set_title(f"Storage to serve N personalizations [{tag}]")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(FIGURES_DIR, f"serve_n_storage_{tag}.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def make_ablation_figures(rows: List[Dict], model: str, task: str) -> List[str]:
    """For each swept hp, plot Δnll-proxy (eval_ce) and overall_acc vs the swept
    value for the mode methods, holding the others at default."""
    sweeps = [
        ("alpha", "alpha"),
        ("subset", "layers"),
        ("s", "sharpness"),
        ("code_dim", "code_dim"),
        ("n_train", "n_train"),
    ]
    written: List[str] = []
    merged = [merge_row(r) for r in rows]
    for field, gkey in sweeps:
        for method in ("taugate_ttl", "modecode_ttl"):
            if method == "taugate_ttl" and field == "code_dim":
                continue
            pts: Dict = defaultdict(lambda: defaultdict(list))
            for r in merged:
                if r["method"] != method or r.get("model") != model:
                    continue
                if r.get("task", "format") != task:
                    continue
                # hold non-swept fields at default
                ok = True
                for of, ogk in sweeps:
                    if of == field:
                        continue
                    v = _hp_get(r, of)
                    if v is not None and v != GRID_DEFAULT[ogk]:
                        ok = False
                        break
                if not ok:
                    continue
                val = _hp_get(r, field)
                if val is None:
                    continue
                for m in ("eval_ce", "overall_acc"):
                    if isinstance(r.get(m), (int, float)):
                        pts[val][m].append(r[m])
            if len(pts) < 2:
                continue
            xs = sorted(pts.keys(), key=lambda v: (str(type(v)), v))
            fig, ax1 = plt.subplots(figsize=(7, 5))
            ce = [_mean(pts[x]["eval_ce"]) for x in xs]
            acc = [_mean(pts[x]["overall_acc"]) for x in xs]
            xpos = range(len(xs))
            ax1.plot(xpos, ce, "o-", color="navy", label="eval_ce (↓)")
            ax1.set_ylabel("held-out CE", color="navy")
            ax1.set_xticks(list(xpos))
            ax1.set_xticklabels([str(x) for x in xs])
            ax2 = ax1.twinx()
            ax2.plot(xpos, acc, "s--", color="green", label="overall_acc (↑)")
            ax2.set_ylabel("overall acc", color="green")
            ax1.set_xlabel(field)
            ax1.set_title(f"{method} vs {field}  [{model}/{task}]")
            ax1.grid(alpha=0.3)
            fig.tight_layout()
            p = os.path.join(
                FIGURES_DIR, f"ablation_{method}_{field}_{model}_{task}.png"
            )
            fig.savefig(p, dpi=120)
            plt.close(fig)
            written.append(p)
    return written


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DB_PATH)
    ap.add_argument("--model", default=PRIMARY_MODEL)
    ap.add_argument("--task", default="format")
    ap.add_argument("--n-train", type=int, default=20)
    ap.add_argument("--steps", type=int, default=60)
    args = ap.parse_args()
    ensure_dirs()
    conn = db.connect(args.db)
    rows = db.fetch_all(conn)
    logger.info(f"loaded {len(rows)} rows")
    if not rows:
        logger.error("no rows in db")
        return

    th = TrainHP()
    tokens_per_step = th.batch_size * th.max_len

    agg = aggregate(rows)
    table = print_table(agg)
    print("\n" + table + "\n")

    eff_rows = efficiency_rows(
        rows, args.model, args.task, args.n_train, args.steps, tokens_per_step
    )
    tag = f"{args.model}_{args.task}_n{args.n_train}"
    lb = leaderboard_table(eff_rows) if eff_rows else "(no rows for leaderboard cell)"
    print("EFFICIENCY LEADERBOARD [" + tag + "]\n" + lb + "\n")

    with open(os.path.join(RESULTS_DIR, "summary.txt"), "w") as f:
        f.write(table + "\n\nEFFICIENCY LEADERBOARD [" + tag + "]\n" + lb + "\n")
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as f:
        json.dump(agg, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "efficiency.json"), "w") as f:
        json.dump([r.flat() for r in eff_rows], f, indent=2)

    written = make_summary_figures(agg)
    written += make_pareto_figures(eff_rows, tag)
    sp = make_storage_figure(eff_rows, tag)
    if sp:
        written.append(sp)
    written += make_ablation_figures(rows, args.model, args.task)
    logger.info("wrote figures:\n" + "\n".join(written))
    logger.info(f"wrote {RESULTS_DIR}/summary.txt, summary.json, efficiency.json")


if __name__ == "__main__":
    main()
