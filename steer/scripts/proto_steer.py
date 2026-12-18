"""Fast prototype: does learned additive residual steering move generation
accuracy (Delta acc), where the multiplicative TauGate gate does not?

Compares, on a handful of users, base vs TauGate / ModeCode / Steer / SteerCode /
LoRA on Delta-nll (CE reduction) and Delta-acc (generation accuracy gain) and KL.
Prints a small table; writes nothing to the main DB.
"""

import argparse
import logging
from typing import Dict, List

import torch
from steer.baselines._peft_common import adapt_peft
from steer.baselines.lora_ttl import make_lora_model
from steer.common.config import (
    DataHP,
    layer_indices,
    ModeCodeHP,
    MODELS,
    PRIMARY_MODEL,
    task_axes,
    TauGateHP,
    TrainHP,
)
from steer.common.modeling import load_frozen_model
from steer.common.textbatch import build_lm_batch, iterate_minibatches
from steer.data.synthetic_users import make_user_data
from steer.eval.personalization_eval import evaluate_generation
from steer.eval.regression_eval import (
    make_batches,
    mean_kl_drift,
    teacher_forced_ce,
)
from steer.models.hooks import TauGateController
from steer.models.steer import SteerController

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger: logging.Logger = logging.getLogger("proto_steer")


def train_controller(model, tok, ctrl, train_pairs, train: TrainHP, device, seed):
    ctrl.attach()
    calib = []
    for mb in iterate_minibatches(train_pairs, train.batch_size, seed):
        calib.append(build_lm_batch(tok, mb, train.max_len, device)["input_ids"])
    ctrl.calibrate(calib)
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


def eval_controller(
    model, tok, ctrl, ud, scored_axes, device, gen_n, eval_batches, kl_batches
):
    ce = teacher_forced_ce(model, eval_batches)
    gen = evaluate_generation(
        model,
        tok,
        ud.eval_pairs,
        ud.axes,
        device,
        prefix="",
        gen_n=gen_n,
        scored_axes=scored_axes,
    )

    def adapt_lf(b):
        return model(
            input_ids=b["input_ids"], attention_mask=b["attention_mask"]
        ).logits

    def base_lf(b):
        with ctrl.disabled():
            return model(
                input_ids=b["input_ids"], attention_mask=b["attention_mask"]
            ).logits

    kl = mean_kl_drift(base_lf, adapt_lf, kl_batches)
    return ce, gen["overall_acc"], kl, ctrl.num_trainable()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=PRIMARY_MODEL)
    ap.add_argument("--task", default="format", choices=["format", "lexical"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-users", type=int, default=10)
    ap.add_argument("--n-train", type=int, default=20)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--gen-n", type=int, default=20)
    ap.add_argument("--steer-layers", default="all")
    ap.add_argument("--steer-lr", type=float, default=1e-2)
    ap.add_argument("--code-dim", type=int, default=64)
    args = ap.parse_args()

    spec = MODELS[args.model]
    base, tok = load_frozen_model(spec, device=args.device)
    data = DataHP(n_users=args.n_users, n_train=args.n_train)
    train = TrainHP(steps=args.steps)
    steer_train = TrainHP(steps=args.steps, lr=args.steer_lr)
    _, scored_axes = task_axes(args.task)
    L = len(base.model.layers)
    H = base.config.hidden_size

    acc: Dict[str, List] = {
        m: [] for m in ["taugate", "modecode", "steer", "steercode", "lora"]
    }
    dnll: Dict[str, List] = {m: [] for m in acc}
    kl: Dict[str, List] = {m: [] for m in acc}
    nparams: Dict[str, int] = {}

    for uid in range(args.n_users):
        ud = make_user_data(uid, data, n_train=args.n_train, task=args.task)
        eb = make_batches(
            tok, ud.eval_pairs, train.max_len, args.device, train.batch_size
        )
        klb = make_batches(
            tok,
            ud.eval_pairs[: args.gen_n],
            train.max_len,
            args.device,
            train.batch_size,
        )
        base_ce = teacher_forced_ce(base, eb)
        base_gen = evaluate_generation(
            base,
            tok,
            ud.eval_pairs,
            ud.axes,
            args.device,
            prefix="",
            gen_n=args.gen_n,
            scored_axes=scored_axes,
        )
        base_acc = base_gen["overall_acc"]

        # TauGate / ModeCode (multiplicative)
        for name, mode, hp in (
            ("taugate", "taugate", TauGateHP()),
            ("modecode", "modecode", ModeCodeHP(code_dim=args.code_dim)),
        ):
            ctrl = TauGateController(base, hp, mode=mode, device=args.device)
            train_controller(base, tok, ctrl, ud.train_pairs, train, args.device, 0)
            ce, a, k, npar = eval_controller(
                base, tok, ctrl, ud, scored_axes, args.device, args.gen_n, eb, klb
            )
            dnll[name].append(base_ce - ce)
            acc[name].append(a - base_acc)
            kl[name].append(k)
            nparams[name] = npar
            ctrl.remove()

        # Steer / SteerCode (additive)
        for name, cd in (("steer", 0), ("steercode", args.code_dim)):
            idxs = layer_indices(L, args.steer_layers)
            ctrl = SteerController(base, idxs, H, device=args.device, code_dim=cd)
            train_controller(
                base, tok, ctrl, ud.train_pairs, steer_train, args.device, 0
            )
            ce, a, k, npar = eval_controller(
                base, tok, ctrl, ud, scored_axes, args.device, args.gen_n, eb, klb
            )
            dnll[name].append(base_ce - ce)
            acc[name].append(a - base_acc)
            kl[name].append(k)
            nparams[name] = npar
            ctrl.remove()

        # LoRA ceiling
        peft = make_lora_model(base, train)
        adapt_peft(peft, tok, ud.train_pairs, train, device=args.device, seed=0)
        eb2 = make_batches(
            tok, ud.eval_pairs, train.max_len, args.device, train.batch_size
        )
        klb2 = make_batches(
            tok,
            ud.eval_pairs[: args.gen_n],
            train.max_len,
            args.device,
            train.batch_size,
        )
        ce = teacher_forced_ce(peft, eb2)
        g = evaluate_generation(
            peft,
            tok,
            ud.eval_pairs,
            ud.axes,
            args.device,
            prefix="",
            gen_n=args.gen_n,
            scored_axes=scored_axes,
        )

        def alf(b):
            return peft(
                input_ids=b["input_ids"], attention_mask=b["attention_mask"]
            ).logits

        def blf(b):
            with peft.disable_adapter():
                return peft(
                    input_ids=b["input_ids"], attention_mask=b["attention_mask"]
                ).logits

        k = mean_kl_drift(blf, alf, klb2)
        npar = sum(p.numel() for p in peft.parameters() if p.requires_grad)
        dnll["lora"].append(base_ce - ce)
        acc["lora"].append(g["overall_acc"] - base_acc)
        kl["lora"].append(k)
        nparams["lora"] = npar
        base = peft.unload()
        logger.info(f"user {uid} done")

    def mean(x):
        return sum(x) / len(x) if x else float("nan")

    print(
        f"\n=== {args.model} / {args.task} / n_train={args.n_train} / {args.n_users} users ==="
    )
    print(f"{'method':12s}{'Δnll':>10}{'Δacc':>10}{'KL':>10}{'params':>12}")
    for m in ["taugate", "modecode", "steer", "steercode", "lora"]:
        print(
            f"{m:12s}{mean(dnll[m]):>10.3f}{mean(acc[m]):>10.3f}{mean(kl[m]):>10.3f}{nparams.get(m, 0):>12,}"
        )


if __name__ == "__main__":
    main()
