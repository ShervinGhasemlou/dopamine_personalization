"""S7 driver: contextual/conflicting-preference synthetic task (exp/S7/contextual.py) across models.

Methods (training code and HPs = the original steer code; see Section 5.3 of the paper):
  base       frozen model
  steer_ttl  Dopamine: steer.models.steer.SteerController, all layers, zero init, 60 Adam steps, bs 4, lr 1e-2
  lora_ttl   LoRA r8, alpha 16, original target modules, lr 5e-4, 60 steps, bs 4
  prompt32   peft prompt tuning, 32 virtual tokens, 60 steps, bs 4, lr = --pt-lr (selected on validation users 100-111)
  icl8       frozen model + 8 adaptation examples in context (2 per category; exp/S7/contextual.icl_prefix);
             scored on the output truncated at the first blank line (pre-registered; raw score kept in metrics_json)
Generation: archived per-prompt greedy path, 64 new tokens, 16 prompts. CE: teacher-forced on the 48 held-out pairs.
Global torch RNG reseeded per (seed, user) before each method (LoRA init independent of sharding/process).
Resumable: (variant, method, model, user, seed, hp) rows already in the DB are skipped.
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import time

import torch

from exp.S7.contextual import SCORED, icl_prefix, make_ctx_user, score_ctx
from exp.common import scorer_v2
from exp.common.gen import generate_original
from exp.common.writer import ResultWriter, hp_hash
from steer.baselines._peft_common import adapt_peft
from steer.baselines.lora_ttl import make_lora_model
from steer.common.config import MODELS, TrainHP, layer_indices
from steer.common.modeling import load_frozen_model
from steer.common.textbatch import build_lm_batch, iterate_minibatches
from steer.eval import edge_metrics as em
from steer.eval.regression_eval import make_batches, teacher_forced_ce
from steer.models.steer import SteerController

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("S7.run_ctx")


def reseed(seed, uid, salt):
    s = 1_000_003 * (seed + 1) + uid * 7 + salt
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    return s


def adapt_steer(model, tok, ctrl, pairs, train, device, seed):
    ctrl.attach()
    params = ctrl.trainable_parameters()
    opt = torch.optim.Adam(params, lr=train.lr, weight_decay=train.weight_decay)
    step = 0
    while step < train.steps:
        for mb in iterate_minibatches(pairs, train.batch_size, seed + step):
            b = build_lm_batch(tok, mb, train.max_len, device)
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"])
            out.loss.backward()
            if train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, train.grad_clip)
            opt.step()
            step += 1
            if step >= train.steps:
                break


@torch.no_grad()
def ce_skip(model, batches, n_virtual):
    """teacher_forced_ce for peft prompt tuning: drop the n_virtual virtual-token positions from the logits."""
    import torch.nn.functional as F
    tot, n = 0.0, 0
    for b in batches:
        lg = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, n_virtual:, :]
        lg, lab = lg[:, :-1, :], b["labels"][:, 1:]
        m = lab != -100
        tot += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lab.reshape(-1), ignore_index=-100, reduction="sum"))
        n += int(m.sum())
    return tot / max(1, n)


def gen_record(model, tok, u, device, prefix="", truncate_blank=False):
    prompts = [p for p, _ in u.eval_pairs[:16]]
    raw = generate_original(model, tok, prompts, device, prefix=prefix)
    texts = [t.split("\n\n")[0] if truncate_blank else t for t in raw]
    sc = score_ctx(texts, u)
    refs = [t for _, t in u.eval_pairs[:16]]
    reach = scorer_v2.reachable_targets(u.eval_pairs, tok, 16, 64)
    orc, orr = score_ctx(refs, u), score_ctx(reach, u)
    g = dict(sc["v1"])
    g.update(v2=sc["v2"], v2f=sc["v2f"], oracle=orc, oracle_reach=orr, texts=texts)
    extra = {"per_cat_v2": sc["v2"]["per_cat_overall"], "per_cat_v1": sc["v1"]["per_cat_overall"],
             "axis_v2": sc["v2"]["axis_acc"]}
    if truncate_blank:
        rs = score_ctx(raw, u)
        extra.update(raw_overall_v2=rs["v2"]["overall_acc"], raw_overall_v1=rs["v1"]["overall_acc"], raw_texts=raw)
    return g, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--users", default="0-59")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--methods", default="base,steer_ttl,lora_ttl,prompt32,icl8")
    ap.add_argument("--pt-lr", type=float, default=None)
    ap.add_argument("--pt-lrs", default="", help="validation grid for prompt32, comma list")
    ap.add_argument("--variant", default="ctx")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--db", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    lo, hi = map(int, a.users.split("-"))
    users = [u for u in range(lo, hi + 1) if u % a.nshards == a.shard]
    seeds = [int(s) for s in a.seeds.split(",")]
    methods = [m for m in a.methods.split(",") if m]
    pt_lrs = [float(x) for x in a.pt_lrs.split(",") if x] or ([a.pt_lr] if a.pt_lr else [])
    if "prompt32" in methods and not pt_lrs:
        raise SystemExit("prompt32 needs --pt-lr or --pt-lrs")
    w = ResultWriter(a.db, "S7")
    base, tok = load_frozen_model(MODELS[a.model], device=a.device)
    train = TrainHP()
    L, H = len(base.model.layers), base.config.hidden_size
    dev = a.device

    def hp_of(m, extra=None):
        h = {"method": m, "task": "ctx", "n_train": 20, "steps": train.steps, "S7": "ctx-v1"}
        if m == "steer_ttl":
            h.update(lr=train.lr, steer_layers="all")
        if m == "lora_ttl":
            h.update(lora_r=8, lora_alpha=16, lr=train.lora_lr)
        if m == "icl8":
            h.update(k=8, truncate="first_blank_line")
        h.update(extra or {})
        return h

    def done(m, uid, seed, hp):
        r = w.conn.execute("SELECT 1 FROM runs WHERE stream='S7' AND variant=? AND method=? AND model=? AND user_id=?"
                           " AND seed=? AND hp_hash=?", (a.variant, m, a.model, uid, seed, hp_hash(hp))).fetchone()
        return r is not None

    def store(m, uid, seed, hp, ce, g, extra, npar, secs):
        metrics = {"eval_ce": ce, "trainable_params": npar, "adapt_seconds": secs, "format_acc": g["format_acc"],
                   "verbosity_match": g["verbosity_match"], "style_match": g["style_match"], **extra}
        w.write(m, a.model, uid, seed, hp, metrics, variant=a.variant, task="ctx", gen=g)

    for seed in seeds:
        for uid in users:
            u = make_ctx_user(uid, seed)
            eb = make_batches(tok, u.eval_pairs, train.max_len, dev, train.batch_size)
            t0 = time.time()
            if "base" in methods and not done("base", uid, seed, hp_of("base")):
                g, ex = gen_record(base, tok, u, dev)
                store("base", uid, seed, hp_of("base"), teacher_forced_ce(base, eb), g, ex, 0, 0.0)
            if "icl8" in methods and not done("icl8", uid, seed, hp_of("icl8")):
                pre = icl_prefix(u, 8)
                g, ex = gen_record(base, tok, u, dev, prefix=pre, truncate_blank=True)
                ceb = make_batches(tok, u.eval_pairs, 1024, dev, train.batch_size, prefix=pre)
                store("icl8", uid, seed, hp_of("icl8"), teacher_forced_ce(base, ceb), g, ex, 0, 0.0)
            if "steer_ttl" in methods and not done("steer_ttl", uid, seed, hp_of("steer_ttl")):
                reseed(seed, uid, 1)
                ctrl = SteerController(base, layer_indices(L, "all"), H, device=dev)
                with em.Stopwatch() as sw:
                    adapt_steer(base, tok, ctrl, u.train_pairs, train, dev, seed)
                g, ex = gen_record(base, tok, u, dev)
                store("steer_ttl", uid, seed, hp_of("steer_ttl"), teacher_forced_ce(base, eb), g, ex,
                      ctrl.num_trainable(), sw.seconds)
                ctrl.remove()
            if "lora_ttl" in methods and not done("lora_ttl", uid, seed, hp_of("lora_ttl")):
                reseed(seed, uid, 2)
                tl = TrainHP(lora_r=8, lora_alpha=16)
                peft = make_lora_model(base, tl)
                with em.Stopwatch() as sw:
                    adapt_peft(peft, tok, u.train_pairs, tl, device=dev, seed=seed)
                g, ex = gen_record(peft, tok, u, dev)
                npar = sum(p.numel() for p in peft.parameters() if p.requires_grad)
                store("lora_ttl", uid, seed, hp_of("lora_ttl"), teacher_forced_ce(peft, eb), g, ex, npar, sw.seconds)
                base = peft.unload()
                if hasattr(base, "peft_config"):
                    del base.peft_config
            if "prompt32" in methods:
                from steer.baselines.extra import make_prompt_model
                for lr in pt_lrs:
                    hp = hp_of("prompt32", {"n_virtual_tokens": 32, "lr": lr})
                    if done("prompt32", uid, seed, hp):
                        continue
                    reseed(seed, uid, 3)
                    tp = TrainHP(lora_lr=lr)
                    peft = make_prompt_model(base, n_virtual_tokens=32)
                    with em.Stopwatch() as sw:
                        adapt_peft(peft, tok, u.train_pairs, tp, device=dev, seed=seed)
                    g, ex = gen_record(peft, tok, u, dev)
                    npar = sum(p.numel() for p in peft.parameters() if p.requires_grad)
                    store("prompt32", uid, seed, hp, ce_skip(peft, eb, 32), g, ex, npar, sw.seconds)
                    base = peft.get_base_model()
                    del peft
                    if hasattr(base, "peft_config"):
                        del base.peft_config
                    for p in base.parameters():
                        p.requires_grad_(False)
            log.info(f"{a.model} seed {seed} user {uid} done in {time.time() - t0:.1f}s")
    log.info("shard complete")


if __name__ == "__main__":
    main()
