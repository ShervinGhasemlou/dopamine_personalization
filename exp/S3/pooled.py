"""Train ONE pooled Dopamine vector or ONE pooled LoRA on the history reviews of the 1,000 pooled-train users (500-1499).

Same loss/batching/optimizer as the per-user loop (exp/S3/s3.train_loop), bs --bs, checkpoints saved at --ckpts.
  python -m exp.S3.pooled --method dop --lr 1e-3 --ckpts 500,1000,2000 --out runs/S3/pooled/smol_dop_lr1e-3
"""

from __future__ import annotations

import argparse
import logging
import os

import torch

from exp.S3.s3 import parse_users, train_loop
from steer.baselines.lora_ttl import make_lora_model
from steer.common.config import MODELS, TrainHP, layer_indices
from steer.common.modeling import load_frozen_model
from steer.data.real_profiles import load_amazon_users, make_amazon_user
from steer.models.steer import SteerController

log = logging.getLogger("s3.pooled")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="smollm2-360m")
    ap.add_argument("--task", default="amazon_rating")
    ap.add_argument("--method", required=True, choices=["dop", "lora"])
    ap.add_argument("--users", default="500-1499")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--ckpts", default="500,1000,2000")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0"
    os.makedirs(args.out, exist_ok=True)
    recs = load_amazon_users(os.environ["AMAZON_USERS"])
    pairs = []
    for u in parse_users(args.users):
        pairs += make_amazon_user(recs[u], args.task, 16, 8, generic_pool=None).train_pairs
    base, tok = load_frozen_model(MODELS[args.model], device=args.device)
    L, H = len(base.model.layers), base.config.hidden_size
    hp = TrainHP()
    ckpts = [int(x) for x in args.ckpts.split(",")]
    log.info(f"pooled {args.method} lr={args.lr} pairs={len(pairs)} ckpts={ckpts}")
    if args.method == "dop":
        ctrl = SteerController(base, layer_indices(L, "all"), H, device=args.device).attach()
        params = ctrl.trainable_parameters()
        model = base

        def save(step):
            torch.save({"b": ctrl.params.b.detach().cpu()}, os.path.join(args.out, f"step{step}.pt"))
            log.info(f"saved step {step}")
    else:
        torch.manual_seed(0)
        model = make_lora_model(base, TrainHP(lora_r=args.lora_r, lora_alpha=2 * args.lora_r))
        params = [p for p in model.parameters() if p.requires_grad]
        from peft import get_peft_model_state_dict

        def save(step):
            sd = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()}
            torch.save(sd, os.path.join(args.out, f"step{step}.pt"))
            log.info(f"saved step {step}")

    train_loop(model, tok, params, pairs, args.lr, ckpts, args.bs, hp.max_len, args.device, 0, save)
    open(os.path.join(args.out, "DONE"), "w").write("ok\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
