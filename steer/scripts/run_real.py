"""Real-data personalization driver (Amazon Reviews; LaMP-ready).

Adapts base / steer / steercode / lora per real user and logs held-out CE (both
tasks) plus rating-prediction accuracy + MAE (amazon_rating) to the shared DB.
"""

import argparse
import logging
import sqlite3
from typing import Dict, List

import torch
from steer.baselines._peft_common import adapt_peft
from steer.baselines.lora_ttl import make_lora_model
from steer.common import db
from steer.common.config import (
    DB_PATH,
    ensure_dirs,
    layer_indices,
    ModeCodeHP,
    MODELS,
    PRIMARY_MODEL,
    TauGateHP,
    TrainHP,
)
from steer.common.modeling import load_frozen_model
from steer.data.real_profiles import (
    AMAZON_PATH,
    load_amazon_users,
    make_amazon_user,
    parse_rating,
    rating_accuracy,
)
from steer.eval import edge_metrics as em
from steer.eval.mechanism import mechanism_metrics
from steer.eval.personalization_eval import generate
from steer.eval.regression_eval import (
    make_batches,
    mean_kl_drift,
    teacher_forced_ce,
)
from steer.methods.supervised_ttl import adapt_controller
from steer.models.hooks import TauGateController
from steer.models.steer import SteerController
from steer.scripts.run_steer import _adapt_steer, _ctrl_logit_fns

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger: logging.Logger = logging.getLogger("run_real")


def _rating_eval(model, tok, eval_pairs, gold, device) -> Dict[str, float]:
    preds = []
    for prompt, _ in eval_pairs:
        out = generate(model, tok, prompt, device, prefix="", max_new_tokens=4)
        preds.append(parse_rating(out))
    acc, mae = rating_accuracy(preds, gold)
    return {"overall_acc": acc, "rating_mae": mae}


def run_user(
    base, tok, model_name, ud, train, device, conn, seed, task, methods, args
) -> torch.nn.Module:
    eb = make_batches(tok, ud.eval_pairs, train.max_len, device, train.batch_size)
    gb = (
        make_batches(tok, ud.generic_pairs, train.max_len, device, train.batch_size)
        if ud.generic_pairs
        else []
    )
    klb = eb[: max(1, len(eb))]
    L = len(base.model.layers)
    H = base.config.hidden_size
    base_generic_ce = teacher_forced_ce(base, gb) if gb else 0.0

    def hp_of(method):
        rec = {
            "method": method,
            "task": task,
            "n_train": len(ud.train_pairs),
            "steps": train.steps,
            "steer_layers": args.steer_layers,
        }
        if method == "steercode_ttl":
            rec.update({"code_dim": args.steer_code_dim, "basis": args.steer_basis})
        if method == "lora_ttl":
            rec["lora_r"] = args.lora_r
        return rec

    def store(method, metrics):
        db.upsert_run(
            conn, method, model_name, ud.user_id_int, seed, hp_of(method), metrics
        )

    def eval_quality(model, is_peft=False):
        ce = teacher_forced_ce(model, eb)
        m = {"eval_ce": ce}
        if task == "amazon_rating":
            m.update(_rating_eval(model, tok, ud.eval_pairs, ud.eval_gold, device))
        return m

    # base
    if "base" in methods:
        em.reset_peak_mem(device)
        m = eval_quality(base)
        m.update(
            {
                "kl_drift": 0.0,
                "generic_ce": base_generic_ce,
                "generic_ce_delta": 0.0,
                "trainable_params": 0,
                "optimizer_bytes": 0,
                "peak_mem_bytes": em.peak_mem_bytes(device),
                "adapt_seconds": 0.0,
            }
        )
        store("base", m)

    # steer / steercode / taugate / modecode (controller-based)
    ctrl_specs = []
    if "steer_ttl" in methods:
        ctrl_specs.append(("steer_ttl", "steer", 0))
    if "steercode_ttl" in methods:
        ctrl_specs.append(("steercode_ttl", "steercode", args.steer_code_dim))
    for method, kind, cd in ctrl_specs:
        em.reset_peak_mem(device)
        idxs = layer_indices(L, args.steer_layers)
        ctrl = SteerController(
            base,
            idxs,
            H,
            device=device,
            code_dim=cd,
            basis=args.steer_basis if cd else "random",
            basis_path=args.basis_path,
        )
        with em.Stopwatch() as sw:
            stats = _adapt_steer(base, tok, ctrl, ud.train_pairs, train, device, seed)
        m = eval_quality(base)
        if gb:
            m["generic_ce"] = teacher_forced_ce(base, gb)
            m["generic_ce_delta"] = m["generic_ce"] - base_generic_ce
        blf, alf = _ctrl_logit_fns(base, ctrl)
        m["kl_drift"] = mean_kl_drift(blf, alf, klb)
        m.update(mechanism_metrics(blf, alf, klb))
        m.update(
            {
                "trainable_params": ctrl.num_trainable(),
                "optimizer_bytes": stats["optimizer_bytes"],
                "peak_mem_bytes": em.peak_mem_bytes(device),
                "adapt_seconds": sw.seconds,
            }
        )
        store(method, m)
        ctrl.remove()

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
        m = eval_quality(base)
        if gb:
            m["generic_ce"] = teacher_forced_ce(base, gb)
            m["generic_ce_delta"] = m["generic_ce"] - base_generic_ce
        blf, alf = _ctrl_logit_fns(base, ctrl)
        m["kl_drift"] = mean_kl_drift(blf, alf, klb)
        m.update(
            {
                "trainable_params": ctrl.num_trainable(),
                "optimizer_bytes": stats["optimizer_bytes"],
                "peak_mem_bytes": em.peak_mem_bytes(device),
                "adapt_seconds": sw.seconds,
            }
        )
        store(method, m)
        ctrl.remove()

    # lora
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
        m = eval_quality(peft, is_peft=True)
        if gb:
            gb2 = make_batches(
                tok, ud.generic_pairs, train.max_len, device, train.batch_size
            )
            m["generic_ce"] = teacher_forced_ce(peft, gb2)
            m["generic_ce_delta"] = m["generic_ce"] - base_generic_ce

        def alf(b):
            return peft(
                input_ids=b["input_ids"], attention_mask=b["attention_mask"]
            ).logits

        def blf(b):
            with peft.disable_adapter():
                return peft(
                    input_ids=b["input_ids"], attention_mask=b["attention_mask"]
                ).logits

        m["kl_drift"] = mean_kl_drift(blf, alf, klb)
        m.update(
            {
                "trainable_params": em.count_trainable(
                    [p for p in peft.parameters() if p.requires_grad]
                ),
                "optimizer_bytes": stats["optimizer_bytes"],
                "peak_mem_bytes": em.peak_mem_bytes(device),
                "adapt_seconds": sw.seconds,
            }
        )
        store("lora_ttl", m)
        base = peft.unload()

    return base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=PRIMARY_MODEL)
    ap.add_argument(
        "--task", default="amazon_rating", choices=["amazon_lm", "amazon_rating"]
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-users", type=int, default=300)
    ap.add_argument("--n-train", type=int, default=16)
    ap.add_argument("--n-eval", type=int, default=8)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--methods", default="base,steer_ttl,lora_ttl")
    ap.add_argument("--steer-layers", default="all")
    ap.add_argument("--steer-code-dim", type=int, default=64)
    ap.add_argument("--steer-basis", default="random", choices=["random", "pca"])
    ap.add_argument("--basis-path", default="")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--db", default=DB_PATH)
    ap.add_argument("--amazon-path", default=AMAZON_PATH)
    args = ap.parse_args()

    ensure_dirs()
    methods = {m.strip() for m in args.methods.split(",") if m.strip()}
    methods.add("base")
    train = TrainHP(steps=args.steps)
    spec = MODELS[args.model]
    base, tok = load_frozen_model(spec, device=args.device)
    conn = db.connect(args.db)
    records = load_amazon_users(args.amazon_path)[: args.n_users]
    generic_pool = [r for rec in records[-20:] for r in rec["reviews"]]
    sel = [i for i in range(len(records)) if i % args.num_shards == args.shard_id]
    logger.info(f"{args.model}/{args.task} methods={sorted(methods)} users={len(sel)}")
    for i, idx in enumerate(sel):
        ud = make_amazon_user(
            records[idx],
            args.task,
            n_train=args.n_train,
            n_eval=args.n_eval,
            generic_pool=generic_pool,
        )
        ud.user_id_int = idx  # stable int key for the DB
        base = run_user(
            base,
            tok,
            args.model,
            ud,
            train,
            args.device,
            conn,
            args.seed,
            args.task,
            methods,
            args,
        )
        if (i + 1) % 10 == 0:
            logger.info(f"[{i + 1}/{len(sel)}] done")
    logger.info(f"shard {args.shard_id} complete; rows={db.count_runs(conn)}")


if __name__ == "__main__":
    main()
