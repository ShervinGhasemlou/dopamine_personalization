"""GAP: S7 contextual task with a non-default Dopamine lr (validation grid / tuned-lr test). Patches only TrainHP's default
lr inside exp.S7.run_ctx (used by steer_ttl); writes to its own DB with variant ctx_doplr<lr>.
  python -m exp.GAP.ctx_doplr --lr 3e-2 -- <exp.S7.run_ctx args>"""
import argparse, functools, sys
ap = argparse.ArgumentParser(); ap.add_argument("--lr", type=float, required=True)
i = sys.argv.index("--"); a = ap.parse_args(sys.argv[1:i]); sys.argv = [sys.argv[0]] + sys.argv[i + 1:]
import exp.S7.run_ctx as rc
from steer.common.config import TrainHP
rc.TrainHP = functools.partial(TrainHP, lr=a.lr)
rc.main()
