"""S4 items 4+5: Dopamine trained on layer subsets, and at other insertion points. Same training loop/HPs as
run_steer._adapt_steer (Adam lr 1e-2, 60 steps, batch 4, clip 1.0, zero init). Users --users, seed 0.
Insertion points: mlp (mlp.down_proj output, default), attn (self_attn.o_proj output), resid (decoder-layer output,
i.e. residual stream after the block), embed (embed_tokens output only, one d-vector)."""
import argparse, logging, os, time
import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--hub", default=os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")))
ap.add_argument("--users", default="0-19")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--cells", default="all")
ap.add_argument("--db", required=True)
ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
torch.set_num_threads(a.threads)
import steer.common.config as cfg
cfg.HF_HUB = a.hub
from steer.common.config import DataHP, TrainHP, MODELS, task_axes
from steer.common.modeling import load_frozen_model
from steer.common.textbatch import build_lm_batch, iterate_minibatches
from steer.data.synthetic_users import make_user_data
from steer.eval.regression_eval import make_batches, teacher_forced_ce
from exp.common.gen import evaluate_generation_v2
from exp.common.writer import ResultWriter
import sqlite3

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("S4.layers")
R = list(range(32))
CELLS = {
    "mlp_all": ("mlp", R), "mlp_first": ("mlp", R[0:11]), "mlp_middle": ("mlp", R[11:22]), "mlp_last": ("mlp", R[22:32]),
    "mlp_every2": ("mlp", R[0::2]), "mlp_every4": ("mlp", R[0::4]),
    "mlp_L0": ("mlp", [0]), "mlp_L8": ("mlp", [8]), "mlp_L16": ("mlp", [16]), "mlp_L24": ("mlp", [24]), "mlp_L31": ("mlp", [31]),
    "attn_all": ("attn", R), "resid_all": ("resid", R), "embed": ("embed", [0]),
}


class Add:
    def __init__(self, model, point, layers, H, device="cpu"):
        self.b = nn.Parameter(torch.zeros(len(layers), H, device=device))
        self.h = []
        for i, l in enumerate(layers):
            if point == "mlp": mod = model.model.layers[l].mlp.down_proj
            elif point == "attn": mod = model.model.layers[l].self_attn.o_proj
            elif point == "resid": mod = model.model.layers[l]
            else: mod = model.model.embed_tokens
            self.h.append(mod.register_forward_hook(self._hook(i)))

    def _hook(self, i):
        def f(m, args, out):
            if isinstance(out, tuple):
                return (out[0] + self.b[i].to(out[0].dtype),) + tuple(out[1:])
            return out + self.b[i].to(out.dtype)
        return f

    def remove(self):
        for h in self.h: h.remove()


lo, hi = map(int, a.users.split("-"))
cells = list(CELLS) if a.cells == "all" else a.cells.split(",")
data = DataHP(n_users=100, n_train=20, seed=0)
train = TrainHP(steps=60)
_, scored = task_axes("format")
base, tok = load_frozen_model(MODELS["smollm2-360m"], device=a.device)
H = base.config.hidden_size
W = ResultWriter(a.db, "S4")
done = set(r[0] + "|" + str(r[1]) for r in sqlite3.connect(a.db).execute("select variant,user_id from runs"))
for u in range(lo, hi + 1):
    if u % a.nshards != a.shard:
        continue
    ud = make_user_data(u, data, n_train=20, task="format")
    evb = make_batches(tok, ud.eval_pairs, train.max_len, a.device, train.batch_size)
    for cell in cells:
        if f"{cell}|{u}" in done:
            continue
        point, layers = CELLS[cell]
        ad = Add(base, point, layers, H, a.device)
        opt = torch.optim.Adam([ad.b], lr=train.lr, weight_decay=train.weight_decay)
        step, t0 = 0, time.time()
        while step < train.steps:
            for mb in iterate_minibatches(ud.train_pairs, train.batch_size, 0 + step):
                batch = build_lm_batch(tok, mb, train.max_len, a.device)
                opt.zero_grad(set_to_none=True)
                base(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"]).loss.backward()
                torch.nn.utils.clip_grad_norm_([ad.b], train.grad_clip)
                opt.step(); step += 1
                if step >= train.steps: break
        with torch.no_grad():
            ce = teacher_forced_ce(base, evb)
            gen = evaluate_generation_v2(base, tok, ud.eval_pairs, ud.axes, a.device, gen_n=16, scored_axes=scored, batched=True)
        ad.remove()
        met = {"eval_ce": ce, "overall_acc": gen["overall_acc"], "format_acc": gen["format_acc"],
               "trainable_params": int(ad.b.numel()), "seconds": time.time() - t0}
        W.write("dop_variant", "smollm2-360m", u, 0, {"method": "dop_variant", "cell": cell}, met, variant=cell, task="format", gen=gen)
        log.info(f"u{u} {cell} v1={gen['overall_acc']:.3f} v2={gen['v2']['overall_acc']:.3f} ce={ce:.3f}")
