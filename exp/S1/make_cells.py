"""Write S1 cell lists (JSON) for exp.S1.s1 eval.  python -m exp.S1.make_cells --out-dir runs/S1/cells"""

import argparse
import json
import os

from exp.S1.s1 import derangement

ST = "runs/S1/states"


def state(kind, seed, u):
    return f"{ST}/steer_ttl/seed{seed}/user_{u}.npy" if kind == "steer" else f"{ST}/lora_r8/seed{seed}/user_{u}.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    meth = {"steer": "steer_ttl", "lora": "lora_ttl"}

    def dump(name, cells):
        json.dump(cells, open(os.path.join(a.out_dir, name + ".json"), "w"), indent=0)
        print(name, len(cells))

    for seed in (0, 1, 2):
        pi = derangement(100, seed)
        for kind in ("steer", "lora"):
            dump(f"deranged_s{seed}_{kind}",
                 [{"eval_user": u, "seed": seed, "method": meth[kind], "src_user": pi[u], "state": state(kind, seed, pi[u])}
                  for u in range(100)]
                 + [{"eval_user": u, "seed": seed, "method": meth[kind], "src_user": u, "state": state(kind, seed, u)}
                    for u in range(5)])  # own-state reload check (must equal the matched row)
        dump(f"prompt_only_s{seed}", [{"eval_user": u, "seed": seed, "method": "prompt_only", "prefix": "prompt_only"}
                                      for u in range(100)])
        for k in (4, 8):
            dump(f"icl{k}_s{seed}", [{"eval_user": u, "seed": seed, "method": f"icl_k{k}", "prefix": "icl", "k": k}
                                     for u in range(100)])
    for kind in ("steer", "lora"):
        dump(f"transfer_{kind}", [{"eval_user": u, "seed": 0, "method": meth[kind], "src_user": v, "state": state(kind, 0, v)}
                                  for u in range(30) for v in range(30)])


if __name__ == "__main__":
    main()
