"""S3 Amazon driver: per-user Dopamine (steer_ttl) / LoRA / frozen / in-context cells with raw predictions recorded.

Mirrors steer/scripts/run_real.py exactly for the default config (same make_amazon_user split, same build_lm_batch,
same iterate_minibatches(seed + step) order, Adam, grad clip 1.0, lr 1e-2 / 5e-4, alpha 2r, LORA_TARGETS, greedy
generate(max_new_tokens=4), parse_rating, teacher_forced_ce) and adds:
  --ckpts 30,60,120,240   evaluate at several step counts inside one run (Adam, no schedule => identical to separate runs)
  --init PATH             start from a pooled state (Dopamine vector .pt or LoRA adapter state dict .pt)
  --train-from derange    train user u on user pi(u)'s history (fixed derangement of the --users list, --derange-seed)
  --method icl            frozen model with the first k history reviews as in-context demonstrations
  --eval-history          also predict the user's 16 history ratings (for atypicality strata)
Rows: one JSON line per (user, ckpt) in OUT/rows_<shard>.jsonl; restart-safe (skips done users).

MAE rule (spec s.4 S3): parse_rating (first char in 1-5); unparseable = wrong for accuracy and scored with the per-user
history-majority rating for MAE (ties -> rating closest to the history mean, then the lower). mae_orig = archived rule
(parseable predictions only).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from collections import Counter

import numpy as np
import torch

from steer.baselines.lora_ttl import make_lora_model
from steer.common.config import MODELS, TrainHP, layer_indices
from steer.common.modeling import load_frozen_model
from steer.common.textbatch import build_lm_batch, iterate_minibatches
from steer.data.real_profiles import load_amazon_users, make_amazon_user, parse_rating, rating_accuracy
from steer.eval.personalization_eval import generate
from steer.eval.regression_eval import make_batches, teacher_forced_ce
from steer.models.steer import SteerController

log = logging.getLogger("s3")


def parse_users(s: str):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def derangement(n: int, seed: int):
    rng = random.Random(seed)
    while True:
        p = list(range(n))
        rng.shuffle(p)
        if all(p[i] != i for i in range(n)):
            return p


def hist_majority(hist):
    c = Counter(hist)
    top = max(c.values())
    cands = [r for r in c if c[r] == top]
    mu = sum(hist) / len(hist)
    return sorted(cands, key=lambda r: (abs(r - mu), r))[0]


def score(preds, gold, maj):
    acc, mae_orig = rating_accuracy(preds, gold)
    errs = [abs((int(p) if p else maj) - int(g)) for p, g in zip(preds, gold)]
    return {"acc": acc, "mae_orig": mae_orig, "mae": float(np.mean(errs)),
            "unparse": float(np.mean([0.0 if p else 1.0 for p in preds]))}


def train_loop(model, tok, params, pairs, lr, ckpts, bs, max_len, device, seed, on_ckpt):
    """Same semantics as steer _adapt_steer / adapt_peft; calls on_ckpt(step) at each checkpoint (incl. 0)."""
    ckpts = sorted(set(ckpts))
    if 0 in ckpts:
        on_ckpt(0)
    if max(ckpts) == 0:
        return
    opt = torch.optim.Adam(params, lr=lr, weight_decay=0.0)
    step = 0
    while True:
        for mb in iterate_minibatches(pairs, bs, seed + step):
            batch = build_lm_batch(tok, mb, max_len, device)
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            if step in ckpts:
                on_ckpt(step)
            if step >= max(ckpts):
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="smollm2-360m")
    ap.add_argument("--task", default="amazon_rating", choices=["amazon_rating", "amazon_lm"])
    ap.add_argument("--users", required=True)
    ap.add_argument("--n-pool", type=int, default=300, help="records[:n_pool][-20:] is the generic pool (as archived)")
    ap.add_argument("--method", required=True, choices=["base", "dop", "lora", "icl"])
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ckpts", default="60")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--init", default="")
    ap.add_argument("--train-from", default="own", choices=["own", "derange"])
    ap.add_argument("--derange-seed", type=int, default=0)
    ap.add_argument("--icl-k", type=int, default=8)
    ap.add_argument("--eval-history", action="store_true")
    ap.add_argument("--save-state", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--amazon-path", default=os.environ.get("AMAZON_USERS"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0", "source env.sh (PYTHONHASHSEED=0)"
    si, sn = map(int, args.shard.split("/"))
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"rows_{si}.jsonl")
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            done.add(json.loads(l)["user"])
    cfg = vars(args).copy()
    json.dump(cfg, open(os.path.join(args.out, f"cfg_{si}.json"), "w"), indent=1)

    hp = TrainHP()
    ckpts = [int(x) for x in args.ckpts.split(",")]
    lr = args.lr if args.lr is not None else (hp.lr if args.method == "dop" else hp.lora_lr)
    records = load_amazon_users(args.amazon_path)
    generic_pool = [r for rec in records[: args.n_pool][-20:] for r in rec["reviews"]]
    users = parse_users(args.users)
    src = {u: u for u in users}
    if args.train_from == "derange":
        p = derangement(len(users), args.derange_seed)
        src = {users[i]: users[p[i]] for i in range(len(users))}
    mine = [u for i, u in enumerate(users) if i % sn == si and u not in done]
    spec = MODELS[args.model]
    base, tok = load_frozen_model(spec, device=args.device)
    dev = args.device
    L, H = len(base.model.layers), base.config.hidden_size
    init_state = torch.load(args.init, map_location=dev) if args.init else None
    log.info(f"{args.method} lr={lr} ckpts={ckpts} users={len(mine)} (done {len(done)}) out={args.out}")
    fo = open(out_path, "a")

    for k, u in enumerate(mine):
        ud = make_amazon_user(records[u], args.task, n_train=16, n_eval=8, generic_pool=generic_pool)
        ud_src = ud if src[u] == u else make_amazon_user(records[src[u]], args.task, 16, 8, generic_pool)
        hist = [int(t.strip()) for _, t in ud.train_pairs] if args.task == "amazon_rating" else []
        maj = hist_majority(hist) if hist else None
        prefix = ""
        if args.method == "icl":
            prefix = "".join(f"{p}{t}\n\n" for p, t in ud.train_pairs[: args.icl_k])
        eb = make_batches(tok, ud.eval_pairs, hp.max_len if not prefix else 2048, dev, hp.batch_size, prefix=prefix)
        gb = make_batches(tok, ud.generic_pairs, hp.max_len, dev, hp.batch_size) if args.task == "amazon_lm" else []
        t0 = time.time()

        def evaluate(model, step, extra):
            row = {"user": u, "src_user": src[u], "method": args.method, "model": args.model, "task": args.task,
                   "lr": lr, "step": step, "init": bool(args.init), "train_from": args.train_from,
                   "lora_r": args.lora_r if args.method == "lora" else None,
                   "eval_ce": teacher_forced_ce(model, eb), "adapt_seconds": time.time() - t0}
            row.update(extra)
            if gb:
                row["generic_ce"] = teacher_forced_ce(model, gb)
            if args.task == "amazon_rating":
                outs = [generate(model, tok, p, dev, prefix=prefix, max_new_tokens=4) for p, _ in ud.eval_pairs]
                preds = [parse_rating(o) for o in outs]
                row.update({"outs": outs, "preds": preds, "gold": ud.eval_gold, "hist": hist, "hist_major": maj})
                row.update(score(preds, ud.eval_gold, maj))
                if args.eval_history:
                    hp_ = [parse_rating(generate(model, tok, p, dev, max_new_tokens=4)) for p, _ in ud.train_pairs]
                    hs = score(hp_, [str(h) for h in hist], maj)
                    row.update({"hist_preds": hp_, "hist_acc": hs["acc"], "hist_mae": hs["mae"]})
            fo.write(json.dumps(row) + "\n")
            fo.flush()

        if args.method in ("base", "icl"):
            with torch.no_grad():
                evaluate(base, 0, {"trainable_params": 0})
        elif args.method == "dop":
            ctrl = SteerController(base, layer_indices(L, "all"), H, device=dev)
            if init_state is not None:
                ctrl.params.b.data.copy_(init_state["b"].to(dev))
            ctrl.attach()
            params = ctrl.trainable_parameters()

            def on_ckpt(step):
                with torch.no_grad():
                    evaluate(base, step, {"trainable_params": ctrl.num_trainable()})
                if args.save_state and step == max(ckpts):
                    torch.save({"b": ctrl.params.b.detach().cpu()}, os.path.join(args.out, f"state_u{u}.pt"))

            train_loop(base, tok, params, ud_src.train_pairs, lr, ckpts, hp.batch_size, hp.max_len, dev,
                       args.seed, on_ckpt)
            ctrl.remove()
        else:
            torch.manual_seed(args.seed * 100003 + u)
            peft = make_lora_model(base, TrainHP(lora_r=args.lora_r, lora_alpha=2 * args.lora_r))
            if init_state is not None:
                from peft import set_peft_model_state_dict
                set_peft_model_state_dict(peft, init_state)
            params = [p for p in peft.parameters() if p.requires_grad]
            ntr = sum(p.numel() for p in params)

            def on_ckpt(step):
                with torch.no_grad():
                    evaluate(peft, step, {"trainable_params": ntr})

            train_loop(peft, tok, params, ud_src.train_pairs, lr, ckpts, hp.batch_size, hp.max_len, dev,
                       args.seed, on_ckpt)
            base = peft.unload()
        if (k + 1) % 10 == 0:
            log.info(f"[{k + 1}/{len(mine)}] user {u}")
    log.info("DONE")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
