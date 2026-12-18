"""S4 items 6+7: teacher-forced argmax agreement (steer/eval/mechanism.py, unchanged) for TauGate, ModeCode, IA3 next to
Dopamine (steer_ttl) and LoRA-r8, users 0-19 seed 0, original HPs; plus free-generation token edit rate
(normalized token Levenshtein between frozen and adapted greedy outputs, 16 prompts, 64 new tokens).
IA3: the archived grid driver is not in steer/scripts; we use make_ia3_model + adapt_peft (lr = TrainHP.lora_lr = 5e-4,
60 steps), which is what the remaining code supports."""
import argparse, json, logging, os, time
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--hub", default=os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")))
ap.add_argument("--users", default="0-19")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--methods", default="steer_ttl,lora_ttl,taugate_ttl,modecode_ttl,ia3_ttl")
ap.add_argument("--db", required=True)
ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
torch.set_num_threads(a.threads)
import steer.common.config as cfg
cfg.HF_HUB = a.hub
from steer.common.config import DataHP, TrainHP, MODELS, task_axes, layer_indices, TauGateHP, ModeCodeHP
from steer.common.modeling import load_frozen_model
from steer.data.synthetic_users import make_user_data
from steer.eval.regression_eval import make_batches, teacher_forced_ce
from steer.eval.mechanism import mechanism_metrics
from steer.models.steer import SteerController
from steer.models.hooks import TauGateController
from steer.methods.supervised_ttl import adapt_controller
from steer.baselines._peft_common import adapt_peft
from steer.baselines.lora_ttl import make_lora_model
from steer.baselines.ia3_ttl import make_ia3_model
from steer.scripts.run_steer import _adapt_steer, _ctrl_logit_fns
from exp.common.gen import evaluate_generation_v2
from exp.common.writer import ResultWriter
import sqlite3

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("S4.mech")


def lev(x, y):
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return max(n, m)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x[i - 1] != y[j - 1]))
        prev = cur
    return prev[m]


def edit_rate(tok, A, B):
    r = []
    for s, t in zip(A, B):
        x, y = tok(s, add_special_tokens=False)["input_ids"], tok(t, add_special_tokens=False)["input_ids"]
        r.append(lev(x, y) / max(1, len(x), len(y)))
    return float(np.mean(r)), r


lo, hi = map(int, a.users.split("-"))
data = DataHP(n_users=100, n_train=20, seed=0)
train = TrainHP(steps=60)
_, scored = task_axes("format")
base, tok = load_frozen_model(MODELS["smollm2-360m"], device=a.device)
L, H = len(base.model.layers), base.config.hidden_size
W = ResultWriter(a.db, "S4")
done = set(r[0] + "|" + str(r[1]) for r in sqlite3.connect(a.db).execute("select method,user_id from runs"))
seed = 0
for u in range(lo, hi + 1):
    if u % a.nshards != a.shard:
        continue
    ud = make_user_data(u, data, n_train=20, task="format")
    evb = make_batches(tok, ud.eval_pairs, train.max_len, a.device, train.batch_size)
    klb = make_batches(tok, ud.eval_pairs[:16], train.max_len, a.device, train.batch_size)
    with torch.no_grad():
        g0 = evaluate_generation_v2(base, tok, ud.eval_pairs, ud.axes, a.device, gen_n=16, scored_axes=scored, batched=True)
        ce0 = teacher_forced_ce(base, evb)
    if f"base|{u}" not in done:
        W.write("base", "smollm2-360m", u, seed, {"method": "base"}, {"eval_ce": ce0, "overall_acc": g0["overall_acc"]},
                variant="mech", task="format", gen=g0)
    for meth in a.methods.split(","):
        if f"{meth}|{u}" in done:
            continue
        torch.manual_seed(seed)
        t0 = time.time()
        model = base
        if meth == "steer_ttl":
            ctrl = SteerController(base, layer_indices(L, "all"), H, device=a.device)
            _adapt_steer(base, tok, ctrl, ud.train_pairs, train, a.device, seed)
            blf, alf = _ctrl_logit_fns(base, ctrl)
        elif meth in ("taugate_ttl", "modecode_ttl"):
            hp = TauGateHP() if meth == "taugate_ttl" else ModeCodeHP(code_dim=64)
            ctrl = TauGateController(base, hp, mode=meth.split("_")[0], device=a.device)
            adapt_controller(base, tok, ctrl, ud.train_pairs, train, device=a.device, seed=seed)
            blf, alf = _ctrl_logit_fns(base, ctrl)
        else:
            tl = TrainHP(steps=60, lora_r=8, lora_alpha=16)
            model = make_lora_model(base, tl) if meth == "lora_ttl" else make_ia3_model(base, tl)
            adapt_peft(model, tok, ud.train_pairs, tl, device=a.device, seed=seed)
            def alf(b, m=model): return m(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            def blf(b, m=model):
                with m.disable_adapter():
                    return m(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        with torch.no_grad():
            ce = teacher_forced_ce(model, evb)
            gen = evaluate_generation_v2(model, tok, ud.eval_pairs, ud.axes, a.device, gen_n=16, scored_axes=scored, batched=True)
            mech = mechanism_metrics(blf, alf, klb)
        er, per = edit_rate(tok, g0["texts"], gen["texts"])
        met = {"eval_ce": ce, "overall_acc": gen["overall_acc"], "format_acc": gen["format_acc"], "edit_rate": er,
               "edit_rate_per_prompt": per, "frac_prompts_changed": float(np.mean([p > 0 for p in per])),
               "seconds": time.time() - t0}
        met.update(mech)
        W.write(meth, "smollm2-360m", u, seed, {"method": meth}, met, variant="mech", task="format", gen=gen)
        log.info(f"u{u} {meth} v2={gen['v2']['overall_acc']:.3f} argmax={mech['argmax_agreement']:.3f} edit={er:.3f}")
        if meth in ("lora_ttl", "ia3_ttl"):
            base = model.unload()
        else:
            ctrl.remove()
