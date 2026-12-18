"""Steer experiment driver (DB-backed, plot_results-compatible).

Runs the additive-steering method family and baselines per user and logs to the
shared SQLite store. Supports:
  * methods: base, steer_ttl, steercode_ttl (random or PCA basis), lora_ttl (any
    rank, for matched-parameter comparisons), taugate_ttl, modecode_ttl
  * mechanism metrics (argmax agreement etc.)
  * optional saving of learned full-steer vectors for PCA-basis fitting
Shardable across GPUs via --shard-id/--num-shards.
"""

import argparse
import logging
import os
import sqlite3
from typing import Dict, List

import numpy as np
import torch
from steer.baselines._peft_common import adapt_peft
from steer.baselines.lora_ttl import make_lora_model
from steer.common import db
from steer.common.config import (
    DataHP,
    DB_PATH,
    ensure_dirs,
    layer_indices,
    ModeCodeHP,
    MODELS,
    PRIMARY_MODEL,
    RESULTS_DIR,
    task_axes,
    TauGateHP,
    TrainHP,
)
from steer.common.modeling import load_frozen_model
from steer.common.textbatch import build_lm_batch, iterate_minibatches
from steer.data.synthetic_users import make_user_data
from steer.eval import edge_metrics as em
from steer.eval.edge_metrics import optimizer_state_bytes
from steer.eval.mechanism import mechanism_metrics
from steer.eval.personalization_eval import evaluate_generation, win_rate
from steer.eval.regression_eval import (
    make_batches,
    mean_kl_drift,
    teacher_forced_ce,
)
from steer.methods.supervised_ttl import adapt_controller
from steer.models.hooks import TauGateController
from steer.models.steer import SteerController

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger: logging.Logger = logging.getLogger("run_steer")


def _adapt_steer(model, tok, ctrl, train_pairs, train: TrainHP, device, seed) -> Dict:
    ctrl.attach()
    params = ctrl.trainable_parameters()
    opt = torch.optim.Adam(params, lr=train.lr, weight_decay=train.weight_decay)
    step = 0
    done = False
    while not done:
        for mb in iterate_minibatches(train_pairs, train.batch_size, seed + step):
            batch = build_lm_batch(tok, mb, train.max_len, device)
            opt.zero_grad(set_to_none=True)
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            out.loss.backward()
            if train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, train.grad_clip)
            opt.step()
            step += 1
            if step >= train.steps:
                done = True
                break
    return {"optimizer_bytes": optimizer_state_bytes(opt)}


def _ctrl_logit_fns(model, ctrl):
    def adapt_lf(b):
        return model(
            input_ids=b["input_ids"], attention_mask=b["attention_mask"]
        ).logits

    def base_lf(b):
        with ctrl.disabled():
            return model(
                input_ids=b["input_ids"], attention_mask=b["attention_mask"]
            ).logits

    return base_lf, adapt_lf


def run_user(
    base,
    tok,
    model_name,
    ud,
    train,
    data,
    device,
    conn,
    seed,
    gen_n,
    args,
    scored_axes,
    methods,
) -> torch.nn.Module:
    eval_batches = make_batches(
        tok, ud.eval_pairs, train.max_len, device, train.batch_size
    )
    generic_batches = make_batches(
        tok, ud.generic_pairs, train.max_len, device, train.batch_size
    )
    kl_batches = make_batches(
        tok, ud.eval_pairs[:gen_n], train.max_len, device, train.batch_size
    )
    base_generic_ce = teacher_forced_ce(base, generic_batches)
    L = len(base.model.layers)
    H = base.config.hidden_size

    def hp_of(method: str) -> Dict:
        rec = {
            "method": method,
            "task": args.task,
            "n_train": data.n_train,
            "steps": train.steps,
            "steer_layers": args.steer_layers,
        }
        if method == "steercode_ttl":
            rec.update({"code_dim": args.steer_code_dim, "basis": args.steer_basis})
        if method == "lora_ttl":
            rec["lora_r"] = args.lora_r
        if method in ("taugate_ttl", "modecode_ttl"):
            rec.update(
                {
                    "variant": "threshold_gain",
                    "subset": "last25",
                    "alpha": 0.1,
                    "s": 3.0,
                }
            )
            if method == "modecode_ttl":
                rec["code_dim"] = args.steer_code_dim
        return rec

    def store(method, metrics):
        db.upsert_run(
            conn, method, model_name, ud.user_id, seed, hp_of(method), metrics
        )

    # ---- base ----
    em.reset_peak_mem(device)
    base_ce = teacher_forced_ce(base, eval_batches)
    gen = evaluate_generation(
        base,
        tok,
        ud.eval_pairs,
        ud.axes,
        device,
        prefix="",
        gen_n=gen_n,
        scored_axes=scored_axes,
    )
    base_overall = gen["per_prompt_overall"]
    if "base" in methods:
        store(
            "base",
            {
                "eval_ce": base_ce,
                "overall_acc": gen["overall_acc"],
                "format_acc": gen["format_acc"],
                "verbosity_match": gen["verbosity_match"],
                "style_match": gen["style_match"],
                "register_match": gen["register_match"],
                "win_vs_base": 0.5,
                "kl_drift": 0.0,
                "generic_ce": base_generic_ce,
                "generic_ce_delta": 0.0,
                "trainable_params": 0,
                "optimizer_bytes": 0,
                "peak_mem_bytes": em.peak_mem_bytes(device),
                "adapt_seconds": 0.0,
            },
        )

    # ---- steer / steercode ----
    for method in ("steer_ttl", "steercode_ttl"):
        if method not in methods:
            continue
        cd = args.steer_code_dim if method == "steercode_ttl" else 0
        idxs = layer_indices(L, args.steer_layers)
        em.reset_peak_mem(device)
        ctrl = SteerController(
            base,
            idxs,
            H,
            device=device,
            code_dim=cd,
            basis=args.steer_basis if method == "steercode_ttl" else "random",
            basis_path=args.basis_path,
        )
        with em.Stopwatch() as sw:
            stats = _adapt_steer(base, tok, ctrl, ud.train_pairs, train, device, seed)
        ce = teacher_forced_ce(base, eval_batches)
        gen = evaluate_generation(
            base,
            tok,
            ud.eval_pairs,
            ud.axes,
            device,
            prefix="",
            gen_n=gen_n,
            scored_axes=scored_axes,
        )
        generic_ce = teacher_forced_ce(base, generic_batches)
        blf, alf = _ctrl_logit_fns(base, ctrl)
        kl = mean_kl_drift(blf, alf, kl_batches)
        mech = mechanism_metrics(blf, alf, kl_batches)
        if args.save_modes and method == "steer_ttl":
            d = os.path.join(RESULTS_DIR, "steer_modes", f"{args.task}_{model_name}")
            os.makedirs(d, exist_ok=True)
            np.savez(
                os.path.join(d, f"user_{ud.user_id}.npz"), steer=ctrl.export_modes()
            )
        m = {
            "eval_ce": ce,
            "overall_acc": gen["overall_acc"],
            "format_acc": gen["format_acc"],
            "verbosity_match": gen["verbosity_match"],
            "style_match": gen["style_match"],
            "register_match": gen["register_match"],
            "win_vs_base": win_rate(gen["per_prompt_overall"], base_overall),
            "kl_drift": kl,
            "generic_ce": generic_ce,
            "generic_ce_delta": generic_ce - base_generic_ce,
            "trainable_params": ctrl.num_trainable(),
            "optimizer_bytes": stats["optimizer_bytes"],
            "peak_mem_bytes": em.peak_mem_bytes(device),
            "adapt_seconds": sw.seconds,
        }
        m.update(mech)
        store(method, m)
        ctrl.remove()

    # ---- taugate / modecode (the negative-result ablation) ----
    for method, mode, hp in (
        ("taugate_ttl", "taugate", TauGateHP()),
        ("modecode_ttl", "modecode", ModeCodeHP(code_dim=args.steer_code_dim)),
    ):
        if method not in methods:
            continue
        em.reset_peak_mem(device)
        ctrl = TauGateController(base, hp, mode=mode, device=device)
        with em.Stopwatch() as sw:
            stats = adapt_controller(
                base, tok, ctrl, ud.train_pairs, train, device=device, seed=seed
            )
        ce = teacher_forced_ce(base, eval_batches)
        gen = evaluate_generation(
            base,
            tok,
            ud.eval_pairs,
            ud.axes,
            device,
            prefix="",
            gen_n=gen_n,
            scored_axes=scored_axes,
        )
        generic_ce = teacher_forced_ce(base, generic_batches)
        blf, alf = _ctrl_logit_fns(base, ctrl)
        kl = mean_kl_drift(blf, alf, kl_batches)
        mech = mechanism_metrics(blf, alf, kl_batches)
        m = {
            "eval_ce": ce,
            "overall_acc": gen["overall_acc"],
            "format_acc": gen["format_acc"],
            "verbosity_match": gen["verbosity_match"],
            "style_match": gen["style_match"],
            "register_match": gen["register_match"],
            "win_vs_base": win_rate(gen["per_prompt_overall"], base_overall),
            "kl_drift": kl,
            "generic_ce": generic_ce,
            "generic_ce_delta": generic_ce - base_generic_ce,
            "trainable_params": ctrl.num_trainable(),
            "optimizer_bytes": stats["optimizer_bytes"],
            "peak_mem_bytes": em.peak_mem_bytes(device),
            "adapt_seconds": sw.seconds,
        }
        m.update(mech)
        store(method, m)
        ctrl.remove()

    # ---- extra PEFT baselines: bitfit / prompt / prefix (reviewer-requested) ----
    if "bitfit_ttl" in methods:
        from steer.baselines.extra import BitFitController

        em.reset_peak_mem(device)
        ctrl = BitFitController(base)
        with em.Stopwatch() as sw:
            stats = _adapt_steer(base, tok, ctrl, ud.train_pairs, train, device, seed)
        ce = teacher_forced_ce(base, eval_batches)
        gen = evaluate_generation(
            base,
            tok,
            ud.eval_pairs,
            ud.axes,
            device,
            prefix="",
            gen_n=gen_n,
            scored_axes=scored_axes,
        )
        store(
            "bitfit_ttl",
            {
                "eval_ce": ce,
                "overall_acc": gen["overall_acc"],
                "format_acc": gen["format_acc"],
                "verbosity_match": gen["verbosity_match"],
                "style_match": gen["style_match"],
                "register_match": gen["register_match"],
                "win_vs_base": win_rate(gen["per_prompt_overall"], base_overall),
                "trainable_params": ctrl.num_trainable(),
                "optimizer_bytes": stats["optimizer_bytes"],
                "peak_mem_bytes": em.peak_mem_bytes(device),
                "adapt_seconds": sw.seconds,
            },
        )
        ctrl.remove()

    for method, maker in (("prompt_ttl", "prompt"), ("prefix_ttl", "prefix")):
        if method not in methods:
            continue
        from steer.baselines.extra import make_prefix_model, make_prompt_model

        em.reset_peak_mem(device)
        peft = make_prompt_model(base) if maker == "prompt" else make_prefix_model(base)
        with em.Stopwatch() as sw:
            stats = adapt_peft(
                peft, tok, ud.train_pairs, train, device=device, seed=seed
            )
        eb = make_batches(tok, ud.eval_pairs, train.max_len, device, train.batch_size)
        ce = teacher_forced_ce(peft, eb)
        gen = evaluate_generation(
            peft,
            tok,
            ud.eval_pairs,
            ud.axes,
            device,
            prefix="",
            gen_n=gen_n,
            scored_axes=scored_axes,
        )
        store(
            method,
            {
                "eval_ce": ce,
                "overall_acc": gen["overall_acc"],
                "format_acc": gen["format_acc"],
                "verbosity_match": gen["verbosity_match"],
                "style_match": gen["style_match"],
                "register_match": gen["register_match"],
                "win_vs_base": win_rate(gen["per_prompt_overall"], base_overall),
                "trainable_params": em.count_trainable(
                    [p for p in peft.parameters() if p.requires_grad]
                ),
                "optimizer_bytes": stats["optimizer_bytes"],
                "peak_mem_bytes": em.peak_mem_bytes(device),
                "adapt_seconds": sw.seconds,
            },
        )
        base = peft.unload()

    # ---- lora (any rank) ----
    if "lora_ttl" in methods:
        em.reset_peak_mem(device)
        train_l = TrainHP(
            steps=train.steps, lora_r=args.lora_r, lora_alpha=2 * args.lora_r
        )
        peft = make_lora_model(base, train_l)
        with em.Stopwatch() as sw:
            stats = adapt_peft(
                peft, tok, ud.train_pairs, train_l, device=device, seed=seed
            )
        eb = make_batches(tok, ud.eval_pairs, train.max_len, device, train.batch_size)
        gb = make_batches(
            tok, ud.generic_pairs, train.max_len, device, train.batch_size
        )
        klb = make_batches(
            tok, ud.eval_pairs[:gen_n], train.max_len, device, train.batch_size
        )
        ce = teacher_forced_ce(peft, eb)
        gen = evaluate_generation(
            peft,
            tok,
            ud.eval_pairs,
            ud.axes,
            device,
            prefix="",
            gen_n=gen_n,
            scored_axes=scored_axes,
        )
        generic_ce = teacher_forced_ce(peft, gb)

        def alf(b):
            return peft(
                input_ids=b["input_ids"], attention_mask=b["attention_mask"]
            ).logits

        def blf(b):
            with peft.disable_adapter():
                return peft(
                    input_ids=b["input_ids"], attention_mask=b["attention_mask"]
                ).logits

        kl = mean_kl_drift(blf, alf, klb)
        mech = mechanism_metrics(blf, alf, klb)
        npar = em.count_trainable([p for p in peft.parameters() if p.requires_grad])
        m = {
            "eval_ce": ce,
            "overall_acc": gen["overall_acc"],
            "format_acc": gen["format_acc"],
            "verbosity_match": gen["verbosity_match"],
            "style_match": gen["style_match"],
            "register_match": gen["register_match"],
            "win_vs_base": win_rate(gen["per_prompt_overall"], base_overall),
            "kl_drift": kl,
            "generic_ce": generic_ce,
            "generic_ce_delta": generic_ce - base_generic_ce,
            "trainable_params": npar,
            "optimizer_bytes": stats["optimizer_bytes"],
            "peak_mem_bytes": em.peak_mem_bytes(device),
            "adapt_seconds": sw.seconds,
        }
        m.update(mech)
        store("lora_ttl", m)
        base = peft.unload()

    return base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=PRIMARY_MODEL)
    ap.add_argument("--task", default="format", choices=["format", "lexical"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-users", type=int, default=30)
    ap.add_argument("--n-train", type=int, default=20)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--gen-n", type=int, default=16)
    ap.add_argument("--methods", default="base,steer_ttl,lora_ttl")
    ap.add_argument(
        "--steer-layers", default="all", choices=["all", "last25", "middle50"]
    )
    ap.add_argument("--steer-code-dim", type=int, default=64)
    ap.add_argument("--steer-basis", default="random", choices=["random", "pca"])
    ap.add_argument("--basis-path", default="")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--save-modes", action="store_true")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--db", default=DB_PATH)
    args = ap.parse_args()

    ensure_dirs()
    methods = {m.strip() for m in args.methods.split(",") if m.strip()}
    methods.add("base")
    data = DataHP(n_users=args.n_users, n_train=args.n_train, seed=args.seed)
    train = TrainHP(steps=args.steps)
    _, scored_axes = task_axes(args.task)
    spec = MODELS[args.model]
    base, tok = load_frozen_model(spec, device=args.device)
    conn = db.connect(args.db)
    users = [u for u in range(args.n_users) if u % args.num_shards == args.shard_id]
    logger.info(
        f"{args.model}/{args.task} methods={sorted(methods)} users={len(users)}"
    )
    for i, uid in enumerate(users):
        ud = make_user_data(uid, data, n_train=args.n_train, task=args.task)
        base = run_user(
            base,
            tok,
            args.model,
            ud,
            train,
            data,
            args.device,
            conn,
            args.seed,
            args.gen_n,
            args,
            scored_axes,
            methods,
        )
        logger.info(f"[{i + 1}/{len(users)}] user {uid} done")
    logger.info(f"shard {args.shard_id} complete; rows={db.count_runs(conn)}")


if __name__ == "__main__":
    main()
