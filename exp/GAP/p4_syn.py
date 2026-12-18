"""GAP: synthetic P4 tuning grid (pre-registered; Appendix C of the paper) using S1's matched driver unchanged.

Patches only (a) TrainHP defaults lr / lora_lr (hp_json does not record lr, so every config gets its own variant name and
writer DB), and (b) a user window [u0, u1) so validation users 100-129 can be run with --n-users 130.
  python -m exp.GAP.p4_syn --lr 1e-2 --lora-lr 5e-4 --u0 100 -- <exp.S1.run_matched args> -- <run_steer args>
"""
import argparse, functools, sys

ap = argparse.ArgumentParser()
ap.add_argument("--lr", type=float, required=True)
ap.add_argument("--lora-lr", type=float, required=True)
ap.add_argument("--u0", type=int, default=0)
i = sys.argv.index("--")
a = ap.parse_args(sys.argv[1:i])
sys.argv = [sys.argv[0]] + sys.argv[i + 1:]

import steer.scripts.run_steer as rs
from steer.common.config import TrainHP

rs.TrainHP = functools.partial(TrainHP, lr=a.lr, lora_lr=a.lora_lr)
_orig = rs.run_user


def run_user(*args, **kw):
    if args[3].user_id < a.u0:
        return args[0]
    return _orig(*args, **kw)


rs.run_user = run_user
from exp.S1 import run_matched

run_matched.main()
