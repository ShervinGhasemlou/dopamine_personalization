"""GAP: S2 per-user baselines on the S7 contextual-preference task (SmolLM2-360M).
Reuses S2's adapters/training loop (exp.S2.s2.train, exp.S2.methods.build) unchanged and S7's task + scorer
(exp.S7.contextual.make_ctx_user / score_ctx). lrs = S2's validation-selected lrs on the synthetic format task (results/S2/
selected.json); NOT re-tuned on the contextual task (deviation, logged). Dopamine is run through the same S2 code path so the
paired comparison shares generation/CE code. Per-prompt greedy generation, 64 new tokens, 16 prompts; CE on all eval pairs.
  python -m exp.GAP.s2_ctx --users 0-19 --seed 0 --cfgs dopamine@0.01,bitfit@0.01,... --db runs/GAP/s2ctx/s2ctx.db --shard-id 0 --num-shards 4
"""
import argparse, time
import torch
from exp.S2 import s2 as S
from exp.S2 import methods as M
from exp.S7.contextual import make_ctx_user, score_ctx
from exp.common.capture import seed_per_user
from exp.common.writer import ResultWriter, hp_hash
from steer.eval.regression_eval import make_batches

ap = argparse.ArgumentParser()
ap.add_argument("--users", default="0-19"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cfgs", required=True); ap.add_argument("--db", required=True)
ap.add_argument("--model", default="smollm2-360m"); ap.add_argument("--variant", default="s2ctx")
ap.add_argument("--shard-id", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
a = ap.parse_args()
base, tok = S.load(a)
L = len(base.model.layers)
w = ResultWriter(a.db, "GAP")
done = S.done_keys(a.db, a.variant)
for u in S.users_of(a):
    cu = make_ctx_user(u, a.seed)
    for c in a.cfgs.split(","):
        name, lr = c.split("@")[0], float(c.split("@")[1])
        kind, kw = S.cfg_of(name, L)
        hp = {"method": name, "kind": kind, "kw": kw, "lr": lr, "steps": 60, "bs": 4, "task": "ctx", "variant": a.variant}
        if (name, u, a.seed, hp_hash(hp)) in done:
            continue
        s = seed_per_user(a.seed, u); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
        ad = M.build(kind, base, tok, S.DEV, **kw)
        t0 = time.time()
        st = S.train(ad, tok, cu.train_pairs, lr, a.seed, 60) if lr > 0 else {}
        secs = time.time() - t0
        texts = [ad.generate(p) for p, _ in cu.eval_pairs[:16]]
        sc = score_ctx(texts, cu)
        ce = S.ce_of(ad, make_batches(tok, cu.eval_pairs, 256, S.DEV, 4))
        g = dict(sc["v1"]); g.update(v2=sc["v2"], v2f=sc["v2f"], texts=texts)
        m = {"eval_ce": ce, "overall_acc": g["overall_acc"], "trainable_params": ad.n_params, "adapt_seconds": secs, "lr": lr,
             "per_cat_v2": sc["v2"]["per_cat_overall"]}
        m.update(st)
        ad.remove(); del ad; torch.cuda.empty_cache()
        w.write(name, a.model, u, a.seed, hp, m, variant=a.variant, task="ctx", gen=g)
        print(f"u{u} s{a.seed} {name}@{lr:g} v2={sc['v2']['overall_acc']:.3f} ce={ce:.3f} t={secs:.1f}s", flush=True)
