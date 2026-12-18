"""S4 item 2: re-optimize k-dim codes from scratch (no warm start), two parameterizations:
  orig : bias = c @ B_k                (as steer/models/steer.py SteerCode with basis=pca; mean NOT added)
  mean : bias = mu + c @ B_k
B_k = top-k centered PCs of archived modes (users 0-99). Test users (0-99) use the leave-one-user-out basis/mean;
validation users (100-129) use the all-100 basis. c init 0, Adam, batch 4, 60 Adam-step protocol; evaluated at each
step count in --eval-steps (one continuing run, so steps=60 and 240 share the first 60 steps)."""
import argparse, logging, os, time
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--hub", default=os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")))
ap.add_argument("--modes", default="archive/results/steer_modes/format_smollm2-360m")
ap.add_argument("--users", required=True)  # e.g. 100-109
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--ks", default="16,64")
ap.add_argument("--params", default="orig,mean")
ap.add_argument("--lrs", default="1e-2,1e-1,1,10")
ap.add_argument("--eval-steps", default="60,240")
ap.add_argument("--db", required=True)
ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
torch.set_num_threads(a.threads)
import steer.common.config as cfg
cfg.HF_HUB = a.hub
from steer.common.config import DataHP, TrainHP, MODELS, task_axes, layer_indices
from steer.common.modeling import load_frozen_model
from steer.common.textbatch import build_lm_batch, iterate_minibatches
from steer.data.synthetic_users import make_user_data
from steer.eval.regression_eval import make_batches, teacher_forced_ce
from steer.models.steer import SteerController
from exp.common.gen import evaluate_generation_v2
from exp.common.writer import ResultWriter
import sqlite3

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("S4.reopt")
M = np.stack([np.load(os.path.join(a.modes, f"user_{u}.npz"))["steer"] for u in range(100)]).astype(np.float64)


def pca(X):
    mu = X.mean(0); U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, Vt[: int((S > 1e-8 * S[0]).sum())]


lo, hi = map(int, a.users.split("-"))
evs = [int(s) for s in a.eval_steps.split(",")]
data = DataHP(n_users=100, n_train=20, seed=0)
train = TrainHP(steps=max(evs))
_, scored = task_axes("format")
base, tok = load_frozen_model(MODELS["smollm2-360m"], device=a.device)
L, H = len(base.model.layers), base.config.hidden_size
ctrl = SteerController(base, layer_indices(L, "all"), H, device=a.device).attach()
ctrl.params.b.requires_grad_(False)
W = ResultWriter(a.db, "S4")
done = set(r[0] + "|" + str(r[1]) for r in sqlite3.connect(a.db).execute("select variant,user_id from runs"))
mu_all, V_all = pca(M)

for u in range(lo, hi + 1):
    if u % a.nshards != a.shard:
        continue
    ud = make_user_data(u, data, n_train=20, task="format")
    evb = make_batches(tok, ud.eval_pairs, train.max_len, a.device, train.batch_size)
    mu, V = pca(np.delete(M, u, 0)) if u < 100 else (mu_all, V_all)
    for k in [int(x) for x in a.ks.split(",")]:
        Bk = torch.from_numpy(V[:k].astype(np.float32)).to(a.device)
        for par in a.params.split(","):
            off = torch.from_numpy(mu.astype(np.float32)).to(a.device) if par == "mean" else torch.zeros(Bk.shape[1], device=a.device)
            for lr in a.lrs.split(","):
                names = {s: f"{par}_k{k}_lr{lr}_s{s}" for s in evs}
                if all(f"{n}|{u}" in done for n in names.values()):
                    continue
                c = torch.zeros(k, device=a.device, requires_grad=True)
                opt = torch.optim.Adam([c], lr=float(lr), weight_decay=train.weight_decay)
                step, t0 = 0, time.time()
                while step < max(evs):
                    for mb in iterate_minibatches(ud.train_pairs, train.batch_size, 0 + step):
                        batch = build_lm_batch(tok, mb, train.max_len, a.device)
                        opt.zero_grad(set_to_none=True)
                        bias = off + c @ Bk
                        # route grad: temporarily make b a function of c
                        ctrl.params.b = torch.nn.Parameter(bias.detach().clone(), requires_grad=True)
                        out = base(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
                        out.loss.backward()
                        bias.backward(ctrl.params.b.grad)
                        if train.grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_([c], train.grad_clip)
                        opt.step(); step += 1
                        if step in evs:
                            with torch.no_grad():
                                ctrl.params.b = torch.nn.Parameter(off + c.detach() @ Bk, requires_grad=False)
                                ce = teacher_forced_ce(base, evb)
                                gen = evaluate_generation_v2(base, tok, ud.eval_pairs, ud.axes, a.device, gen_n=16,
                                                             scored_axes=scored, batched=True)
                            met = {"eval_ce": ce, "overall_acc": gen["overall_acc"], "format_acc": gen["format_acc"],
                                   "c_norm": float(c.norm()), "seconds": time.time() - t0, "trainable_params": k}
                            hp = {"method": "code_reopt", "param": par, "k": k, "lr": float(lr), "steps": step}
                            W.write("code_reopt", "smollm2-360m", u, 0, hp, met, variant=names[step], task="format", gen=gen)
                            log.info(f"u{u} {names[step]} v1={gen['overall_acc']:.3f} v2={gen['v2']['overall_acc']:.3f} ce={ce:.3f}")
                        if step >= max(evs):
                            break
