"""S1 controls on SmolLM2-360M synthetic users (all built from the original steer functions, unchanged):

  eval      evaluate a list of (eval user, state) cells: user u's 16 generation prompts + 100 CE prompts, with
            - a saved per-user Dopamine/LoRA state of another user (deranged, transfer matrix), or a pooled state
            - or a frozen-model prefix: prompt_only (steer/baselines/prompt_only.build_profile_text) or in-context k demos
  pooled    train one Dopamine vector or one LoRA-r8 on the union of several users' adaptation sets (600 steps, bs 4)
  ntrain    per-user training on the first k of the user's 20 adaptation examples (eval prompts fixed = the n_train=20
            split, so all k share the same 100 eval prompts), then evaluation

Generation = the archived per-prompt greedy path (exp.common.gen.evaluate_generation_v2(batched=False)); CE =
steer.eval.regression_eval.teacher_forced_ce on the user's 100 eval pairs. Rows go to a ResultWriter DB (stream S1).

Pre-registered choices (fixed before any S1 result was seen):
  * derangement for seed S: numpy default_rng(10_000 + S).permutation(100), redrawn until it has no fixed point.
  * in-context: demos = the user's first k adaptation pairs, each rendered exactly as in training (prompt immediately
    followed by target, as build_lm_batch concatenates them), separated by "\n\n"; then the test prompt. Primary score
    truncates the generation at the first "\n\n" (the demo separator, i.e. a stop sequence); raw is also stored.
  * pooled lr: chosen on validation users 100-129 (pooled state trained on their adaptation sets, scored on their eval
    prompts, v2 overall accuracy), grid Dopamine {3e-3, 1e-2, 3e-2}, LoRA {1e-4, 2e-4, 5e-4, 1e-3, 2e-3}.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np
import torch

from exp.common import scorer_v2
from exp.common.capture import seed_per_user
from exp.common.gen import evaluate_generation_v2
from exp.common.writer import ResultWriter
from steer.baselines._peft_common import adapt_peft
from steer.baselines.lora_ttl import make_lora_model
from steer.baselines.prompt_only import build_profile_text
from steer.common.config import MODELS, DataHP, TrainHP, layer_indices, task_axes
from steer.common.modeling import load_frozen_model
from steer.data.synthetic_users import make_user_data
from steer.eval.regression_eval import make_batches, teacher_forced_ce
from steer.models.steer import SteerController

MODEL = "smollm2-360m"
DEV = "cuda"


def derangement(n: int, seed: int) -> List[int]:
    rng = np.random.default_rng(10_000 + seed)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return [int(x) for x in p]


def icl_prefix(ud, k: int) -> str:
    return "".join(p + t + "\n\n" for p, t in ud.train_pairs[:k])


def _load():
    base, tok = load_frozen_model(MODELS[MODEL], device=DEV)
    return base, tok


class StateHost:
    """Holds the frozen model plus either a Dopamine hook or a peft LoRA wrapper whose weights are swapped per cell."""

    def __init__(self, base, kind: str, lora_r: int = 8):
        self.kind = kind
        self.base = base
        if kind == "steer":
            L = len(base.model.layers)
            self.ctrl = SteerController(base, layer_indices(L, "all"), base.config.hidden_size, device=DEV)
            self.ctrl.attach()
            self.model = base
        elif kind == "lora":
            self.model = make_lora_model(base, TrainHP(lora_r=lora_r, lora_alpha=2 * lora_r))
        else:
            self.model = base

    def set_state(self, path: str):
        if self.kind == "steer":
            v = torch.from_numpy(np.load(path)).to(DEV)
            with torch.no_grad():
                self.ctrl.params.b.copy_(v)
        elif self.kind == "lora":
            from peft import set_peft_model_state_dict

            sd = torch.load(path, map_location=DEV)
            res = set_peft_model_state_dict(self.model, sd)
            if getattr(res, "unexpected_keys", None):
                raise RuntimeError(f"unexpected keys {res.unexpected_keys[:3]}")


def eval_cell(model, tok, ud, scored_axes, prefix: str = "", truncate: bool = False) -> Dict:
    g = evaluate_generation_v2(model, tok, ud.eval_pairs, ud.axes, DEV, prefix=prefix, gen_n=16,
                               scored_axes=scored_axes, batched=False)
    pairs = [(prefix + p, t) for p, t in ud.eval_pairs]
    ce = teacher_forced_ce(model, make_batches(tok, pairs, 256 + (len(tok(prefix).input_ids) if prefix else 0), DEV, 4))
    m = {"eval_ce": ce, "overall_acc": g["overall_acc"], "format_acc": g["format_acc"],
         "verbosity_match": g["verbosity_match"], "style_match": g["style_match"]}
    if truncate:
        raw = {"overall_acc_v1": g["overall_acc"], "overall_acc_v2": g["v2"]["overall_acc"], "texts": g["texts"]}
        tt = [t.split("\n\n")[0] for t in g["texts"]]
        sc = scorer_v2.score_texts(tt, ud.axes, scored_axes)
        g = dict(g)
        g.update({"v2": sc["v2"], "v2f": sc["v2f"], "texts": tt})
        g.update({k: v for k, v in sc["v1"].items()})
        m.update({"overall_acc": sc["v1"]["overall_acc"], "format_acc": sc["v1"].get("format_acc"),
                  "verbosity_match": sc["v1"].get("verbosity_match"), "style_match": sc["v1"].get("style_match"),
                  "untruncated": raw})
    return m, g


def cmd_eval(a):
    """cells file: JSON list of {"eval_user", "seed", "method", "state" (path or null), "src_user", "prefix": "none|
    prompt_only|icl", "k"}; this process does cells with index % nshards == shard. All cells must share one kind."""
    cells = json.load(open(a.cells))
    cells = [c for i, c in enumerate(cells) if i % a.num_shards == a.shard_id]
    w = ResultWriter(a.writer_db, "S1")
    if not cells:
        return
    base, tok = _load()
    host = StateHost(base, a.kind, a.lora_r)
    _, scored = task_axes(a.task)
    done = set()
    if a.skip_done and os.path.exists(a.writer_db):
        import sqlite3

        c = sqlite3.connect(a.writer_db)
        for hp, u, s in c.execute("select hp_json,user_id,seed from runs where variant=?", (a.variant,)):
            done.add((hp, u, s))
    for i, c in enumerate(cells):
        hp = {"method": c["method"], "task": a.task, "n_train": 20, "steps": 60, "steer_layers": "all",
              "src_user": c.get("src_user"), "state": c.get("state"), "prefix": c.get("prefix", "none"),
              "k": c.get("k"), "variant": a.variant}
        if (json.dumps(hp, default=str), c["eval_user"], c["seed"]) in done:
            continue
        ud =make_user_data(c["eval_user"], DataHP(seed=c["seed"]), task=a.task)
        if c.get("state"):
            host.set_state(c["state"])
        prefix, trunc = "", False
        if c.get("prefix") == "prompt_only":
            prefix = build_profile_text(ud.axes)
        elif c.get("prefix") == "icl":
            prefix, trunc = icl_prefix(ud, int(c["k"])), True
        m, g = eval_cell(host.model, tok, ud, scored, prefix, trunc)
        if c.get("src_user") is not None:
            sud = make_user_data(c["src_user"], DataHP(seed=c["seed"]), task=a.task)
            m["n_axes_agree"] = sum(ud.axes[x] == sud.axes[x] for x in scored)
            m["src_axes"] = sud.axes
        m["eval_axes"] = ud.axes
        w.write(c["method"], MODEL, c["eval_user"], c["seed"], hp, m, variant=a.variant, task=a.task, gen=g)
        print(f"[{i + 1}/{len(cells)}] {c['method']} u{c['eval_user']} src={c.get('src_user')} "
              f"v1={m['overall_acc']:.3f} v2={g['v2']['overall_acc']:.3f} ce={m['eval_ce']:.3f}", flush=True)


def cmd_pooled(a):
    base, tok = _load()
    users = list(range(a.u0, a.u1))
    pairs = []
    for u in users:
        pairs += make_user_data(u, DataHP(seed=a.seed), task=a.task).train_pairs
    torch.manual_seed(seed_per_user(a.seed, 10_000 + a.u0))
    if a.kind == "steer":
        from steer.scripts.run_steer import _adapt_steer

        L = len(base.model.layers)
        ctrl = SteerController(base, layer_indices(L, "all"), base.config.hidden_size, device=DEV)
        _adapt_steer(base, tok, ctrl, pairs, TrainHP(steps=a.steps, lr=a.lr), DEV, a.seed)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        np.save(a.out, ctrl.export_modes())
    else:
        peft = make_lora_model(base, TrainHP(lora_r=8, lora_alpha=16))
        st = adapt_peft(peft, tok, pairs, TrainHP(steps=a.steps, lora_lr=a.lr, lora_r=8, lora_alpha=16), device=DEV,
                        seed=a.seed)
        from peft import get_peft_model_state_dict

        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in get_peft_model_state_dict(peft).items()}, a.out)
        print("train_ce first/last", st["train_ce_first"], st["train_ce_last"])
    print("saved", a.out, "n_pairs", len(pairs))


def cmd_ntrain(a):
    from steer.scripts.run_steer import _adapt_steer

    base, tok = _load()
    w = ResultWriter(a.writer_db, "S1")
    _, scored = task_axes(a.task)
    L = len(base.model.layers)
    users = [u for u in range(a.n_users) if u % a.num_shards == a.shard_id]
    for u in users:
        ud = make_user_data(u, DataHP(seed=a.seed), task=a.task)
        for k in [int(x) for x in a.ks.split(",")]:
            tp = ud.train_pairs[:k]
            for kind in a.kinds.split(","):
                s = seed_per_user(a.seed, u)
                torch.manual_seed(s)
                torch.cuda.manual_seed_all(s)
                if kind == "steer":
                    ctrl = SteerController(base, layer_indices(L, "all"), base.config.hidden_size, device=DEV)
                    _adapt_steer(base, tok, ctrl, tp, TrainHP(steps=60), DEV, a.seed)
                    m, g = eval_cell(base, tok, ud, scored)
                    ctrl.remove()
                    method = "steer_ttl"
                else:
                    tl = TrainHP(steps=60, lora_r=8, lora_alpha=16)
                    peft = make_lora_model(base, tl)
                    adapt_peft(peft, tok, tp, tl, device=DEV, seed=a.seed)
                    m, g = eval_cell(peft, tok, ud, scored)
                    base = peft.unload()
                    method = "lora_ttl"
                hp = {"method": method, "task": a.task, "n_train": k, "steps": 60, "steer_layers": "all",
                      "variant": "ntrain", "eval_split": "n_train=20"}
                if method == "lora_ttl":
                    hp["lora_r"] = 8
                m["global_rng_seed"] = s
                w.write(method, MODEL, u, a.seed, hp, m, variant="ntrain", task=a.task, gen=g)
                print(f"u{u} k={k} {method} v1={m['overall_acc']:.3f} v2={g['v2']['overall_acc']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("eval")
    e.add_argument("--cells", required=True)
    e.add_argument("--kind", choices=["steer", "lora", "none"], required=True)
    e.add_argument("--lora-r", type=int, default=8)
    e.add_argument("--variant", required=True)
    e.add_argument("--skip-done", action="store_true")
    p = sp.add_parser("pooled")
    p.add_argument("--kind", choices=["steer", "lora"], required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--u0", type=int, default=0)
    p.add_argument("--u1", type=int, default=100)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--out", required=True)
    n = sp.add_parser("ntrain")
    n.add_argument("--ks", default="1,2,5,10,20")
    n.add_argument("--kinds", default="steer,lora")
    n.add_argument("--n-users", type=int, default=100)
    for x in (e, p, n):
        x.add_argument("--seed", type=int, default=0)
        x.add_argument("--task", default="format")
        x.add_argument("--writer-db", default="")
        x.add_argument("--shard-id", type=int, default=0)
        x.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    {"eval": cmd_eval, "pooled": cmd_pooled, "ntrain": cmd_ntrain}[a.cmd](a)


if __name__ == "__main__":
    main()
