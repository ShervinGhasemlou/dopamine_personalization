"""S2 driver: per-user baselines on the synthetic style task (SmolLM2-360M), paired with Dopamine.

Protocol (fixed before any S2 result was seen; same as Dopamine unless stated):
  * data: steer.data.synthetic_users.make_user_data(u, DataHP(seed=S)), 20 adaptation pairs, 16 generation prompts, 100 CE
    pairs, 100 generic pairs; test users 0-99, validation users 100-129 (seed 0)
  * training: 60 steps, batch 4, steer's iterate_minibatches(pairs, 4, seed + step) and build_lm_batch(max_len 256), Adam
    (constant lr, wd 0), grad clip 1.0 on the method's parameters, loss = mean target-token CE; torch RNG reseeded per
    (seed, user) with exp.common.capture.seed_per_user before the adapter is built (LoRA A, LoReFT R init)
  * generation: per-prompt greedy, 64 new tokens (the archived path) for test rows; validation grids may use left-padded
    batched generation (--batched-gen) and say so in hp_json
  * scorers: v1 (archived), v2 (primary), v2f, oracle, reachable oracle (exp.common.scorer_v2)
  * lr selection: 3-point grid per method on validation users 100-129 (seed 0) by mean v2 overall accuracy (ties: lower
    eval CE); if the best lr is at an edge of the grid the grid is extended once by one point (x3 or /3) in that direction
  * training-free methods (StyleVector, contrast_all): see `sv` below and Appendix C of the paper (A: StyleVector, B: contrastive all-layer state)

Subcommands
  train   --cfgs name@lr,name@lr,...   train + evaluate every config for every user of this shard
  sv      --sv-cfgs ...                StyleVector / contrast_all: negatives + extraction (cached npz) + evaluation
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from exp.common import scorer_v2
from exp.common.capture import seed_per_user
from exp.common.writer import ResultWriter
from exp.S2 import methods as M
from steer.common.config import MODELS, DataHP, task_axes
from steer.common.modeling import load_frozen_model
from steer.common.textbatch import build_lm_batch, iterate_minibatches
from steer.data.synthetic_users import make_user_data
from steer.eval.mechanism import mechanism_metrics
from steer.eval.regression_eval import make_batches

DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cuda":  # GPU-ownership guard: GPU 1 via the S2 MPS daemon, or an explicitly owned GPU (3 for Amazon)
    _cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    _ok = (os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "").endswith("runs/S2/mps/pipe") and _cvd == "0") or _cvd in ("1", "3")
    if not _ok:
        raise SystemExit(f"refusing to run: CUDA_VISIBLE_DEVICES={_cvd!r} is not an S2 GPU")
EVEN16 = list(range(0, 32, 2))

# name -> (adapter class key, kwargs). Layer lists are for 32-layer SmolLM2 (Amazon SmolLM2 uses the same).
CONFIGS: Dict[str, Tuple[str, Dict]] = {
    "frozen": ("none", {}),
    "dopamine": ("dopamine", {}),
    "prompt32": ("prompt", {"n": 32}),
    "prompt8": ("prompt", {"n": 8}),
    "prefix1": ("prefix", {"n": 1}),
    "prefix10": ("prefix", {"n": 10}),
    "bitfit": ("bitfit", {}),
    "lnt": ("lnt", {}),
    "ia3": ("ia3", {}),
    "loreft_r1": ("loreft", {"r": 1, "layers": EVEN16, "p": 5, "s": 5}),
    "loreft_r4": ("loreft", {"r": 4, "layers": [3, 9, 18, 24], "p": 5, "s": 5}),
    "lora_o16": ("lora_o", {"r": 1, "layers": EVEN16}),
}


def cfg_of(name: str, L: int = 32):
    if name.startswith("dop1l_L"):
        return "dopamine", {"layers": [int(name[len("dop1l_L"):])]}
    kind, kw = CONFIGS[name]
    if L != 32 and "layers" in kw:  # other depths: every other layer / ReFT's 4 layers scaled by L/32
        kw = dict(kw, layers=list(range(0, L, 2)) if kw["layers"] == EVEN16 else
                  [int(round(x * L / 32)) for x in kw["layers"]])
    return kind, kw


def done_keys(db: str, variant: str):
    if not os.path.exists(db):
        return set()
    c = sqlite3.connect(db, timeout=120)
    try:
        return {(m, u, s, h) for m, u, s, h in c.execute("select method,user_id,seed,hp_hash from runs where variant=?",
                                                         (variant,))}
    except sqlite3.OperationalError:
        return set()
    finally:
        c.close()


@torch.no_grad()
def ce_of(ad: M.Adapter, batches) -> float:
    tot, n = 0.0, 0
    for b in batches:
        lg = ad.logits(b)[:, :-1].float()
        lb = b["labels"][:, 1:]
        m = lb != -100
        if m.sum() == 0:
            continue
        tot += float(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), lb.reshape(-1), ignore_index=-100,
                                                       reduction="sum"))
        n += int(m.sum())
    return tot / max(1, n)


def evaluate(ad: M.Adapter, tok, ud, scored, batched: bool, full: bool = True) -> Tuple[Dict, Dict]:
    prompts = [p for p, _ in ud.eval_pairs[:16]]
    texts = ad.generate_batch(prompts) if batched else [ad.generate(p) for p in prompts]
    sc = scorer_v2.score_texts(texts, ud.axes, scored)
    g = dict(sc["v1"])
    g.update({"v2": sc["v2"], "v2f": sc["v2f"], "texts": texts,
              "oracle": scorer_v2.oracle_scores(ud.eval_pairs, ud.axes, 16, scored),
              "oracle_reach": scorer_v2.oracle_scores_reachable(ud.eval_pairs, ud.axes, tok, 16, 64, scored)})
    eb = make_batches(tok, ud.eval_pairs, 256, DEV, 4 if full else 20)
    m = {"eval_ce": ce_of(ad, eb), "overall_acc": g["overall_acc"], "format_acc": g.get("format_acc"),
         "verbosity_match": g.get("verbosity_match"), "style_match": g.get("style_match")}
    if full:
        gb = make_batches(tok, ud.generic_pairs, 256, DEV, 4)
        gce = ce_of(ad, gb)
        with ad.disabled():
            gce0 = ce_of(ad, gb)
        kb = make_batches(tok, ud.eval_pairs[:16], 256, DEV, 4)

        def base_fn(b):
            with ad.disabled():
                return ad.logits(b)

        mech = mechanism_metrics(base_fn, ad.logits, kb)
        m.update({"generic_ce": gce, "generic_ce_delta": gce - gce0, "kl_drift": mech.get("mean_kl"), "mech": mech,
                  "argmax_agreement": mech.get("argmax_agreement")})
    return m, g


def train(ad: M.Adapter, tok, pairs, lr: float, seed: int, steps: int = 60) -> Dict:
    ps = ad.params()
    if not ps:
        return {}
    opt = torch.optim.Adam(ps, lr=lr, weight_decay=0.0)
    hist, step = [], 0
    while step < steps:
        for mb in iterate_minibatches(pairs, 4, seed + step):
            b = build_lm_batch(tok, mb, 256, DEV)
            opt.zero_grad(set_to_none=True)
            loss = ad.loss(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step()
            hist.append(float(loss.detach()))
            step += 1
            if step >= steps:
                break
    return {"train_ce_first": hist[0], "train_ce_last": hist[-1], "train_ce_hist": hist[::5]}


def users_of(a) -> List[int]:
    lo, hi = (int(x) for x in a.users.split("-"))
    return [u for u in range(lo, hi + 1) if u % a.num_shards == a.shard_id]


def load(a):
    base, tok = load_frozen_model(MODELS[a.model], device=DEV)
    return base, tok


def cmd_train(a):
    base, tok = load(a)
    w = ResultWriter(a.writer_db, "S2")
    _, scored = task_axes("format")
    done = done_keys(a.writer_db, a.variant) if a.skip_done else set()
    from exp.common.writer import hp_hash

    cfgs = [(c.split("@")[0], float(c.split("@")[1])) for c in a.cfgs.split(",")]
    for u in users_of(a):
        ud = make_user_data(u, DataHP(seed=a.seed), task="format")
        for name, lr in cfgs:
            kind, kw = cfg_of(name)
            hp = {"method": name, "kind": kind, "kw": kw, "lr": lr, "steps": a.steps, "bs": 4, "task": "format",
                  "n_train": 20, "gen": "batched" if a.batched_gen else "per_prompt", "variant": a.variant}
            if (name, u, a.seed, hp_hash(hp)) in done:
                continue
            s = seed_per_user(a.seed, u)
            torch.manual_seed(s)
            torch.cuda.manual_seed_all(s)
            if DEV == "cuda":
                torch.cuda.reset_peak_memory_stats()
            ad = M.build(kind, base, tok, DEV, **kw)
            t0 = time.time()
            st = train(ad, tok, ud.train_pairs, lr, a.seed, a.steps)
            if DEV == "cuda":
                torch.cuda.synchronize()
            secs = time.time() - t0
            if kind == "loreft":
                st["orth_err"] = ad.max_orth_err()
            m, g = evaluate(ad, tok, ud, scored, a.batched_gen, full=not a.fast)
            m.update(st)
            m.update({"trainable_params": ad.n_params, "adapt_seconds": secs, "lr": lr, "global_rng_seed": s,
                      "peak_mem_bytes": torch.cuda.max_memory_allocated() if DEV == "cuda" else None,
                      "eval_axes": ud.axes})
            ad.remove()
            del ad
            if DEV == "cuda":
                torch.cuda.empty_cache()
            w.write(name, a.model, u, a.seed, hp, m, variant=a.variant, task="format", gen=g)
            print(f"u{u} {name}@{lr:g} v1={m['overall_acc']:.3f} v2={g['v2']['overall_acc']:.3f} "
                  f"ce={m['eval_ce']:.3f} t={secs:.1f}s", flush=True)


# ------------------------------------------------------------------------------------------------ StyleVector / contrast
@torch.no_grad()
def self_negative_ids(model, tok, prompt: str) -> List[int]:
    enc = tok(prompt, return_tensors="pt").to(DEV)
    out = model.generate(**enc, max_new_tokens=64, do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id)
    ids = out[0, enc["input_ids"].shape[1]:].tolist()
    if tok.eos_token_id in ids:
        ids = ids[: ids.index(tok.eos_token_id)]
    return ids


def oracle_negative_ids(tok, prompt: str) -> List[int]:
    """N-oracle (privileged upper bound): the same facts rendered with NEUTRAL_AXES (generator internals)."""
    from steer.data.synthetic_users import NEUTRAL_AXES, _build_pool, neutral_facts, render

    subj = {p: sj for p, sj in _build_pool()}[prompt]
    return tok(render(neutral_facts(subj), NEUTRAL_AXES, "format"), add_special_tokens=False).input_ids


@torch.no_grad()
def extract(model, tok, ud, neg_type: str = "self") -> Dict[str, np.ndarray]:
    """Spec A (last-token block-output mean difference, all layers) and spec B (mean-pooled residual-write difference,
    all layers) from one frozen pass over pos/neg sequences (N-self negatives)."""
    L = len(model.model.layers)
    P = ud.train_pairs
    p_ids = [tok(x, add_special_tokens=True).input_ids for x, _ in P]
    pos = [p + tok(y, add_special_tokens=False).input_ids for p, (_, y) in zip(p_ids, P)]
    negs = [self_negative_ids(model, tok, x) if neg_type == "self" else oracle_negative_ids(tok, x) for x, _ in P]
    neg = [p + n for p, n in zip(p_ids, negs)]
    starts = [len(p) for p in p_ids]
    cap: Dict[int, torch.Tensor] = {}
    hs = [model.model.embed_tokens.register_forward_hook(lambda m, a, o: cap.__setitem__(-1, o))]
    for l in range(L):
        hs.append(model.model.layers[l].register_forward_hook(
            lambda m, a, o, l=l: cap.__setitem__(l, o[0] if isinstance(o, tuple) else o)))

    def feats(seqs):
        last = np.zeros((len(seqs), L, model.config.hidden_size), np.float32)
        mean_w = np.zeros_like(last)
        for i, (s, st) in enumerate(zip(seqs, starts)):
            assert len(s) <= 256
            x = torch.tensor([s], device=DEV)
            model(input_ids=x)
            Rm1 = cap[-1][0].float()
            lo = st if len(s) > st else st - 1  # empty negative: last prompt token
            prev = Rm1
            for l in range(L):
                R = cap[l][0].float()
                last[i, l] = R[len(s) - 1].cpu().numpy()
                mean_w[i, l] = (R - prev)[lo:len(s)].mean(0).cpu().numpy()
                prev = R
        return last, mean_w

    try:
        lp, wp = feats(pos)
        ln, wn = feats(neg)
    finally:
        for h in hs:
            h.remove()
    return {"sv": (lp - ln).mean(0), "ca": (wp - wn).mean(0), "neg_len": np.array([len(n) for n in negs]),
            "n_empty": np.array(sum(len(n) == 0 for n in negs))}


def parse_sv(spec: str):
    """'sv:L12:a1.0:gen' | 'ca:a0.3'"""
    f = spec.split(":")
    if f[0] == "sv":
        return {"method": "stylevector", "layer": int(f[1][1:]), "alpha": float(f[2][1:]), "pos_mode": f[3]}
    return {"method": "contrast_all", "alpha": float(f[1][1:]), "pos_mode": "all", "pool": "mean"}


def cmd_sv(a):
    base, tok = load(a)
    w = ResultWriter(a.writer_db, "S2")
    _, scored = task_axes("format")
    from exp.common.writer import hp_hash

    done = done_keys(a.writer_db, a.variant) if a.skip_done else set()
    specs = [parse_sv(x) for x in open(a.sv_cfgs).read().split()] if os.path.exists(a.sv_cfgs) else \
        [parse_sv(x) for x in a.sv_cfgs.split(",")]
    L = len(base.model.layers)
    for u in users_of(a):
        ud = make_user_data(u, DataHP(seed=a.seed), task="format")
        f = os.path.join(a.state_dir, f"seed{a.seed}", f"user_{u}.npz" if a.neg == "self" else f"user_{u}_{a.neg}.npz")
        t0 = time.time()
        if os.path.exists(f):
            z = dict(np.load(f))
            ext_s = float(z.get("extract_seconds", np.nan))
        else:
            z = extract(base, tok, ud, a.neg)
            ext_s = time.time() - t0
            z["extract_seconds"] = np.array(ext_s)
            os.makedirs(os.path.dirname(f), exist_ok=True)
            np.savez(f, **z)
        for sp in specs:
            hp = dict(sp, neg=a.neg, extract="mean_last" if sp["method"] == "stylevector" else "resid_write_mean",
                      task="format", gen="batched" if a.batched_gen else "per_prompt", variant=a.variant)
            if (sp["method"], u, a.seed, hp_hash(hp)) in done:
                continue
            if sp["method"] == "stylevector":
                ad = M.AddVec(base, tok, DEV, {sp["layer"]: torch.from_numpy(z["sv"][sp["layer"]])}, sp["alpha"],
                              sp["pos_mode"])
                floats = base.config.hidden_size
            else:
                ad = M.AddVec(base, tok, DEV, {l: torch.from_numpy(z["ca"][l]) for l in range(L)}, sp["alpha"], "all")
                floats = L * base.config.hidden_size
            m, g = evaluate(ad, tok, ud, scored, a.batched_gen, full=not a.fast)
            ad.remove()
            del ad
            if DEV == "cuda":
                torch.cuda.empty_cache()
            m.update({"trainable_params": 0, "state_floats": floats, "adapt_seconds": ext_s,
                      "n_empty_neg": int(z["n_empty"]), "mean_neg_len": float(np.mean(z["neg_len"])),
                      "vec_norm": float(np.linalg.norm(z["sv"][sp["layer"]])) if sp["method"] == "stylevector"
                      else float(np.linalg.norm(z["ca"])), "eval_axes": ud.axes})
            w.write(sp["method"], a.model, u, a.seed, hp, m, variant=a.variant, task="format", gen=g)
            print(f"u{u} {sp} v1={m['overall_acc']:.3f} v2={g['v2']['overall_acc']:.3f} ce={m['eval_ce']:.3f}",
                  flush=True)


# ------------------------------------------------------------------------------------------------ Amazon rating
@torch.no_grad()
def label_negative(ad_frozen_model, tok, prompt: str) -> str:
    """N-label: argmax_r log p_frozen(' r' | x) over r in 1..5 (teacher-forced, EOS excluded)."""
    best, br = -1e30, None
    p_ids = tok(prompt, add_special_tokens=True).input_ids
    for r in "12345":
        t = tok(" " + r, add_special_tokens=False).input_ids
        x = torch.tensor([p_ids + t], device=DEV)
        lp = torch.log_softmax(ad_frozen_model(input_ids=x).logits[0, len(p_ids) - 1:-1].float(), -1)
        s_ = float(sum(lp[i, t[i]] for i in range(len(t))))
        if s_ > best:
            best, br = s_, r
    return br


@torch.no_grad()
def extract_amazon(model, tok, ud):
    L = len(model.model.layers)
    P = ud.train_pairs
    negl = [label_negative(model, tok, x) for x, _ in P]
    cap = {}
    hs = [model.model.embed_tokens.register_forward_hook(lambda m, a, o: cap.__setitem__(-1, o))]
    for l in range(L):
        hs.append(model.model.layers[l].register_forward_hook(
            lambda m, a, o, l=l: cap.__setitem__(l, o[0] if isinstance(o, tuple) else o)))
    sv = np.zeros((L, model.config.hidden_size), np.float32)
    ca = np.zeros_like(sv)
    try:
        for (x, y), yn in zip(P, negl):
            p = tok(x, add_special_tokens=True).input_ids
            fe = []
            for yy in (y, " " + yn):
                s = p + tok(yy, add_special_tokens=False).input_ids
                model(input_ids=torch.tensor([s], device=DEV))
                last = np.stack([cap[l][0, len(s) - 1].float().cpu().numpy() for l in range(L)])
                prev, w = cap[-1][0].float(), []
                for l in range(L):
                    R = cap[l][0].float()
                    w.append((R - prev)[len(p):len(s)].mean(0).cpu().numpy())
                    prev = R
                fe.append((last, np.stack(w)))
            sv += (fe[0][0] - fe[1][0]) / len(P)
            ca += (fe[0][1] - fe[1][1]) / len(P)
    finally:
        for h in hs:
            h.remove()
    gold = [y.strip() for _, y in P]
    return {"sv": sv, "ca": ca, "neg_labels": np.array([int(r) for r in negl]),
            "share_equal": np.array(np.mean([a == b for a, b in zip(negl, gold)]))}


def cmd_amazon(a):
    from exp.S3.s3 import hist_majority, parse_users, score
    from steer.data.real_profiles import load_amazon_users, make_amazon_user, parse_rating
    from exp.common.writer import hp_hash

    assert os.environ.get("PYTHONHASHSEED") == "0"
    base, tok = load(a)
    w = ResultWriter(a.writer_db, "S2")
    done = done_keys(a.writer_db, a.variant) if a.skip_done else set()
    records = load_amazon_users(a.amazon_path)
    generic_pool = [r for rec in records[: a.n_pool][-20:] for r in rec["reviews"]]
    users = [u for i, u in enumerate(parse_users(a.users)) if i % a.num_shards == a.shard_id]
    cfgs = [c for c in a.cfgs.split(",") if c]
    L = len(base.model.layers)
    for u in users:
        ud = make_amazon_user(records[u], "amazon_rating", n_train=16, n_eval=8, generic_pool=generic_pool)
        hist = [int(t.strip()) for _, t in ud.train_pairs]
        maj = hist_majority(hist)
        z = None
        for c in cfgs:
            if c.startswith("sv:") or c.startswith("ca:"):
                sp = parse_sv(c)
                hp = dict(sp, neg="label", task="amazon_rating", variant=a.variant)
                name, lr = sp["method"], None
            else:
                name, lr = c.split("@")[0], float(c.split("@")[1])
                kind, kw = cfg_of(name, L)
                hp = {"method": name, "kind": kind, "kw": kw, "lr": lr, "steps": a.steps, "bs": 4,
                      "task": "amazon_rating", "n_train": 16, "variant": a.variant}
            if (name, u, a.seed, hp_hash(hp)) in done:
                continue
            s = seed_per_user(a.seed, u)
            torch.manual_seed(s)
            torch.cuda.manual_seed_all(s)
            t0 = time.time()
            st = {}
            if lr is None:
                if z is None:
                    f = os.path.join(a.state_dir, f"{a.model}_u{u}.npz")
                    if os.path.exists(f):
                        z = dict(np.load(f))
                    else:
                        z = extract_amazon(base, tok, ud)
                        z["extract_seconds"] = np.array(time.time() - t0)
                        os.makedirs(a.state_dir, exist_ok=True)
                        np.savez(f, **z)
                if name == "stylevector":
                    ad = M.AddVec(base, tok, DEV, {sp["layer"]: torch.from_numpy(z["sv"][sp["layer"]])}, sp["alpha"],
                                  sp["pos_mode"])
                else:
                    ad = M.AddVec(base, tok, DEV, {l: torch.from_numpy(z["ca"][l]) for l in range(L)}, sp["alpha"],
                                  "all")
                npar, secs = 0, float(z["extract_seconds"])
                st["share_neg_equal_gold"] = float(z["share_equal"])
            else:
                ad = M.build(kind, base, tok, DEV, **kw)
                st = train(ad, tok, ud.train_pairs, lr, a.seed, a.steps)
                npar, secs = ad.n_params, time.time() - t0
            eb = make_batches(tok, ud.eval_pairs, 256, DEV, 4)
            ce = ce_of(ad, eb)
            outs = [ad.generate(p, max_new=4) for p, _ in ud.eval_pairs]
            preds = [parse_rating(o) for o in outs]
            sc = score(preds, ud.eval_gold, maj)
            ad.remove()
            del ad
            if DEV == "cuda":
                torch.cuda.empty_cache()
            m = {"eval_ce": ce, "overall_acc": sc["acc"], "rating_mae": sc["mae"], "rating_mae_orig": sc["mae_orig"],
                 "unparseable_rate": sc["unparse"], "preds": preds, "gold": ud.eval_gold, "hist_major": maj,
                 "trainable_params": npar, "adapt_seconds": secs, "record_index": u, "amazon_user": ud.user_id}
            m.update(st)
            w.write(name, a.model, u, a.seed, hp, m, variant=a.variant, task="amazon_rating", gen={"texts": outs})
            print(f"u{u} {c} acc={sc['acc']:.3f} mae={sc['mae']:.3f} ce={ce:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--cfgs", required=True)
    t.add_argument("--steps", type=int, default=60)
    s = sp.add_parser("sv")
    s.add_argument("--sv-cfgs", required=True, help="comma list or a file with whitespace-separated specs")
    s.add_argument("--state-dir", default="runs/S2/sv_states")
    s.add_argument("--neg", default="self", choices=["self", "oracle"])
    z = sp.add_parser("amazon")
    z.add_argument("--cfgs", required=True, help="name@lr and sv:/ca: specs")
    z.add_argument("--steps", type=int, default=60)
    z.add_argument("--n-pool", type=int, default=300)
    z.add_argument("--amazon-path", default=os.environ.get("AMAZON_USERS"))
    z.add_argument("--state-dir", default="runs/S2/amazon_sv_states")
    for x in (t, s, z):
        x.add_argument("--model", default="smollm2-360m")
        x.add_argument("--users", default="0-99")
        x.add_argument("--seed", type=int, default=0)
        x.add_argument("--variant", required=True)
        x.add_argument("--writer-db", required=True)
        x.add_argument("--batched-gen", action="store_true")
        x.add_argument("--fast", action="store_true", help="skip generic CE / KL / argmax agreement (validation)")
        x.add_argument("--skip-done", action="store_true")
        x.add_argument("--shard-id", type=int, default=0)
        x.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    {"train": cmd_train, "sv": cmd_sv, "amazon": cmd_amazon}[a.cmd](a)


if __name__ == "__main__":
    main()
