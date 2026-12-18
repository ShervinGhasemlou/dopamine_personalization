"""User sharding across processes/GPUs (shared code).

  my_users(n_users, shard_id, num_shards)   -> users u in range(n_users) with u % num_shards == shard_id (the original
                                               drivers' rule, so --shard-id/--num-shards of run_steer/run_real agree)
  split(items, shard_id, num_shards)         -> the same rule by position for arbitrary lists

Launcher: run one command per shard, each with its own CUDA_VISIBLE_DEVICES, wait for all, and write a status JSON.
Placeholders in the command: {shard} {nshards} {gpu}. Typically run inside a tmux session named <stream>-<job>:
  python -m exp.common.shard --gpus 0 --per-gpu 4 --log-dir runs/S1/logs/matched -- \
      python -m steer.scripts.run_steer --n-users 100 --shard-id {shard} --num-shards {nshards} --db runs/S1/a.db
Notes: several processes per GPU are fine for SmolLM2 (check nvidia-smi). With sharding, LoRA's init (global torch RNG,
consumed once per user in process order) differs from a single-process run; see exp/common/capture.py.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import List, Sequence


def my_users(n_users: int, shard_id: int, num_shards: int) -> List[int]:
    return [u for u in range(n_users) if u % num_shards == shard_id]


def split(items: Sequence, shard_id: int, num_shards: int) -> list:
    return [x for i, x in enumerate(items) if i % num_shards == shard_id]


def main() -> None:
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit(__doc__)
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", required=True, help="comma list, e.g. 0 or 2,3")
    ap.add_argument("--per-gpu", type=int, default=1)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--status", default=None, help="status json (default <log-dir>/status.json)")
    a = ap.parse_args(argv[:i])
    cmd = argv[i + 1 :]
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    n = len(gpus) * a.per_gpu
    os.makedirs(a.log_dir, exist_ok=True)
    status_path = a.status or os.path.join(a.log_dir, "status.json")
    procs = []
    for s in range(n):
        gpu = gpus[s % len(gpus)]
        c = [x.format(shard=s, nshards=n, gpu=gpu) for x in cmd]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        log = open(os.path.join(a.log_dir, f"shard{s:02d}.log"), "w")
        procs.append((s, gpu, c, subprocess.Popen(c, env=env, stdout=log, stderr=subprocess.STDOUT), log, time.time()))
    status = {"cmd": cmd, "n_shards": n, "gpus": gpus, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "shards": {}}
    pending = {s for s, *_ in procs}
    while pending:
        for s, gpu, c, p, log, t0 in procs:
            if s in pending and p.poll() is not None:
                pending.discard(s)
                log.close()
                status["shards"][s] = {"gpu": gpu, "rc": p.returncode, "seconds": round(time.time() - t0, 1)}
                json.dump(status, open(status_path, "w"), indent=1)
        time.sleep(5)
    status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    status["all_ok"] = all(v["rc"] == 0 for v in status["shards"].values())
    json.dump(status, open(status_path, "w"), indent=1)
    print(json.dumps(status), flush=True)
    sys.exit(0 if status["all_ok"] else 1)


if __name__ == "__main__":
    main()
