"""S1 matched reruns: the ORIGINAL steer.scripts.run_steer driver, wrapped by exp.common.capture (v2/oracle/texts,
per-(seed,user) RNG), plus saving of every trained per-user state so that controls (deranged, transfer matrix) can
re-evaluate them without retraining.

Saved states (no change to any computation; saving happens after training returns):
  <state-dir>/steer_ttl/seed{S}/user_{U}.npy      Dopamine vector (L*d float32), from ctrl.export_modes()
  <state-dir>/lora_r{R}/seed{S}/user_{U}.pt       peft LoRA state dict (get_peft_model_state_dict)

Usage (box):
  python -m exp.S1.run_matched --state-dir runs/S1/states --writer-db runs/S1/matched/results.db --variant matched -- \
      --model smollm2-360m --n-users 100 --seed 0 --methods base,steer_ttl,lora_ttl --lora-r 8 \
      --shard-id 0 --num-shards 8 --db runs/S1/matched/steer_s0_r8_sh0.db
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

from exp.common import capture
from exp.common.writer import ResultWriter

CUR = {"user": None, "seed": None}


def main() -> None:
    argv = sys.argv[1:]
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-dir", required=True)
    ap.add_argument("--writer-db", required=True)
    ap.add_argument("--variant", default="matched")
    a = ap.parse_args(argv[:i])
    rest = argv[i + 1 :]

    writer = ResultWriter(a.writer_db, "S1")
    capture.install(writer, a.variant, False)
    import steer.scripts.run_steer as rs

    rs.evaluate_generation = sys.modules["steer.eval.personalization_eval"].evaluate_generation
    capture.install_seed_per_user()

    lora_r = int(rest[rest.index("--lora-r") + 1]) if "--lora-r" in rest else 8

    orig_run_user = rs.run_user

    methods_arg = rest[rest.index("--methods") + 1] if "--methods" in rest else "base,steer_ttl,lora_ttl"
    want = [m for m in methods_arg.split(",") if m in ("steer_ttl", "lora_ttl")]

    def already_done(uid, seed) -> bool:  # restart support: skip users whose requested rows are all present
        import json
        import sqlite3

        c = sqlite3.connect(a.writer_db, timeout=60)
        have = set()
        for m, hp in c.execute("select method, hp_json from runs where variant=? and user_id=? and seed=?",
                               (a.variant, uid, seed)):
            h = json.loads(hp)
            if m == "lora_ttl" and h.get("lora_r") != lora_r:
                continue
            have.add(m)
        c.close()
        return all(m in have for m in want)

    def run_user(*args, **kw):
        CUR["user"] = args[3].user_id
        CUR["seed"] = args[8] if len(args) > 8 else kw["seed"]
        if already_done(CUR["user"], CUR["seed"]):
            print(f"skip done user {CUR['user']}", flush=True)
            return args[0]
        return orig_run_user(*args, **kw)

    rs.run_user = run_user

    orig_adapt_steer = rs._adapt_steer

    def adapt_steer(model, tok, ctrl, *args, **kw):
        out = orig_adapt_steer(model, tok, ctrl, *args, **kw)
        if ctrl.code_dim == 0:
            d = os.path.join(a.state_dir, "steer_ttl", f"seed{CUR['seed']}")
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, f"user_{CUR['user']}.npy"), ctrl.export_modes())
        return out

    rs._adapt_steer = adapt_steer

    orig_adapt_peft = rs.adapt_peft

    def adapt_peft(peft, *args, **kw):
        out = orig_adapt_peft(peft, *args, **kw)
        from peft import get_peft_model_state_dict

        d = os.path.join(a.state_dir, f"lora_r{lora_r}", f"seed{CUR['seed']}")
        os.makedirs(d, exist_ok=True)
        sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(peft).items()}
        torch.save(sd, os.path.join(d, f"user_{CUR['user']}.pt"))
        return out

    rs.adapt_peft = adapt_peft

    sys.argv = ["steer.scripts.run_steer"] + rest
    rs.main()


if __name__ == "__main__":
    main()
