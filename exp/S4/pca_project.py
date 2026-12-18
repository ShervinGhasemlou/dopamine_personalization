"""S4 item 1: direct PCA projection of the archived trained Dopamine modes (no re-training).

What the original code did (steer/scripts/fit_steer_pca.py + steer/models/steer.py):
  fit_steer_pca centers the 100 modes, takes top PCs (B_steer, rows unit-norm) and SAVES steer_mean,
  but SteerParams(basis="pca") uses bias = c @ B[:k] with c init 0 and never adds steer_mean.
  So the original SteerCode could only represent vectors in span(centered PCs), without the mean.

Variants per user u (mode m_u, k in K):
  full          m_u                                      (sanity: should match archive steer_ttl)
  mean          mu (in-sample mean, k=0)
  mean_loo      mu_{-u}
  ins_mean_k    mu + P_k (m_u - mu)                       in-sample basis, mean added back
  loo_mean_k    mu_{-u} + P^{-u}_k (m_u - mu_{-u})        leave-one-user-out basis, mean added back
  ins_nomean_k  P_k m_u                                   best vector the ORIGINAL SteerCode param can express (L2)
Eval: v1/v2 (16 greedy prompts, 64 tokens), eval CE (100 prompts), as in run_steer.
"""
import argparse, json, logging, os, sys, time
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--hub", default=os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")))
ap.add_argument("--modes", default="archive/results/steer_modes/format_smollm2-360m")
ap.add_argument("--users", default="0-99")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--ks", default="1,2,4,8,16,32,64,99")
ap.add_argument("--variants", default="full,mean,mean_loo,ins_mean,loo_mean,ins_nomean")
ap.add_argument("--db", required=True)
ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
torch.set_num_threads(a.threads)
import steer.common.config as cfg
cfg.HF_HUB = a.hub
from steer.common.config import DataHP, TrainHP, MODELS, task_axes, layer_indices
from steer.common.modeling import load_frozen_model
from steer.data.synthetic_users import make_user_data
from steer.eval.regression_eval import make_batches, teacher_forced_ce
from steer.models.steer import SteerController
from exp.common.gen import evaluate_generation_v2
from exp.common.writer import ResultWriter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("S4.pca")

lo, hi = map(int, a.users.split("-"))
M = np.stack([np.load(os.path.join(a.modes, f"user_{u}.npz"))["steer"] for u in range(100)]).astype(np.float64)


def pca(X):
    mu = X.mean(0)
    C = X - mu
    U, S, Vt = np.linalg.svd(C, full_matrices=False)
    r = int((S > 1e-8 * S[0]).sum())
    return mu, Vt[:r]


mu_all, V_all = pca(M)


def unc(X):  # uncentered SVD basis (rows of Vt), for the "was the basis uncentered?" check
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt[: int((S > 1e-8 * S[0]).sum())]


Vu_all = unc(M) if any(v.endswith("unc") for v in a.variants.split(",")) else None
ks = [int(k) for k in a.ks.split(",")]
variants = a.variants.split(",")
data = DataHP(n_users=100, n_train=20, seed=0)
train = TrainHP(steps=60)
_, scored = task_axes("format")
base, tok = load_frozen_model(MODELS["smollm2-360m"], device=a.device)
L, H = len(base.model.layers), base.config.hidden_size
ctrl = SteerController(base, layer_indices(L, "all"), H, device=a.device).attach()
W = ResultWriter(a.db, "S4")
import sqlite3
done = set(r[0] + "|" + str(r[1]) for r in sqlite3.connect(a.db).execute("select variant,user_id from runs"))

for u in range(lo, hi + 1):
    if u % a.nshards != a.shard:
        continue
    ud = make_user_data(u, data, n_train=20, task="format")
    evb = make_batches(tok, ud.eval_pairs, train.max_len, a.device, train.batch_size)
    m = M[u]
    mu_l, V_l = pca(np.delete(M, u, 0))
    Vu_l = unc(np.delete(M, u, 0)) if "loo_unc" in variants else None
    cand = []
    if "full" in variants: cand.append(("full", 0, m))
    if "zero" in variants: cand.append(("zero", 0, np.zeros_like(m)))
    if "mean" in variants: cand.append(("mean", 0, mu_all))
    if "mean_loo" in variants: cand.append(("mean_loo", 0, mu_l))
    if "layerzero" in variants:
        G = {"zero_first": range(0, 11), "zero_middle": range(11, 22), "zero_last": range(22, 32),
             "keep_every2": [l for l in range(32) if l % 2], "keep_every4": [l for l in range(32) if l % 4 != 0]}
        for gname, zl in G.items():
            v = m.copy()
            for l in zl: v[l * H:(l + 1) * H] = 0
            cand.append((f"lz_{gname}", 0, v))
    for k in ks:
        if "ins_mean" in variants:
            Vk = V_all[:k]; cand.append((f"ins_mean_k{k}", k, mu_all + Vk.T @ (Vk @ (m - mu_all))))
        if "loo_mean" in variants:
            Vk = V_l[:k]; cand.append((f"loo_mean_k{k}", min(k, len(V_l)), mu_l + Vk.T @ (Vk @ (m - mu_l))))
        if "ins_nomean" in variants:
            Vk = V_all[:k]; cand.append((f"ins_nomean_k{k}", k, Vk.T @ (Vk @ m)))
        if "loo_nomean" in variants:
            Vk = V_l[:k]; cand.append((f"loo_nomean_k{k}", min(k, len(V_l)), Vk.T @ (Vk @ m)))
        if "ins_unc" in variants:
            Vk = Vu_all[:k]; cand.append((f"ins_unc_k{k}", k, Vk.T @ (Vk @ m)))
        if "loo_unc" in variants:
            Vk = Vu_l[:k]; cand.append((f"loo_unc_k{k}", min(k, len(Vu_l)), Vk.T @ (Vk @ m)))
    for name, k, vec in cand:
        if f"{name}|{u}" in done:
            continue
        t0 = time.time()
        with torch.no_grad():
            ctrl.params.b.copy_(torch.from_numpy(vec.astype(np.float32)).to(ctrl.params.b.device))
            ce = teacher_forced_ce(base, evb)
            gen = evaluate_generation_v2(base, tok, ud.eval_pairs, ud.axes, a.device, gen_n=16,
                                         scored_axes=scored, batched=True)
        rel = float(np.linalg.norm(vec - m) / np.linalg.norm(m))
        met = {"eval_ce": ce, "overall_acc": gen["overall_acc"], "format_acc": gen["format_acc"],
               "rel_l2_err": rel, "k_eff": k, "seconds": time.time() - t0}
        W.write("pca_project", "smollm2-360m", u, 0, {"method": "pca_project", "variant": name, "k": k},
                met, variant=name, task="format", gen=gen)
        log.info(f"u{u} {name} v1={gen['overall_acc']:.3f} v2={gen['v2']['overall_acc']:.3f} ce={ce:.3f} rel={rel:.3f} {time.time()-t0:.1f}s")
