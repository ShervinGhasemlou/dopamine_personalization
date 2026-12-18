"""Were the archived Amazon base rows and Dopamine rows evaluated on the same reviews? (Setup diagnostic)

archive/real.db (amazon_rating, SmolLM2): for users 0..~140 the surviving `base` row was written by the LoRA-r4 process
(base row ~8 s before that process's lora_ttl r4 row), while steer_ttl and lora_ttl r8 rows come from the base/steer/r8
process. Each process shuffles a user's 24 reviews with random.Random(hash(user_id)); if str-hash salting differed
between processes, their 8-review eval sets differ.

For each user: compute per-review frozen-model statistics at the target positions (summed NLL, entropy, top1-top2
margin, count). Identify the steer process's eval set as the 8-subsets whose mean base entropy and margin equal the
steer row's entropy_base / margin_base (mechanism metrics are computed on the frozen model over the same eval batches),
and the base row's eval set as the subsets whose mean NLL equals the base row's eval_ce. Report whether they coincide.

Usage: python -m exp.setup.amazon_process_split --amazon PATH --users 0,1,2,3,4 [--hub H] [--device cpu] --out f.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np

from exp.common.writer import open_archive


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--amazon", required=True)
    ap.add_argument("--users", default="0,1,2,3,4")
    ap.add_argument("--hub", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tol-mech", type=float, default=2e-4)
    ap.add_argument("--tol-ce", type=float, default=2e-4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import steer.common.config as cfg

    if a.hub:
        cfg.HF_HUB = a.hub
    import torch
    import torch.nn.functional as F
    from steer.common.config import MODELS, TrainHP
    from steer.common.modeling import load_frozen_model
    from steer.common.textbatch import build_lm_batch
    from steer.data.real_profiles import _rating_pair, load_amazon_users

    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    model, tok = load_frozen_model(MODELS["smollm2-360m"], device=dev)
    train = TrainHP()
    recs = load_amazon_users(a.amazon)[:300]
    conn = open_archive("real")
    combos = np.array(list(itertools.combinations(range(24), 8)), dtype=np.int16)
    out = {}
    for u in [int(x) for x in a.users.split(",")]:
        base = json.loads(conn.execute("SELECT metrics_json FROM runs WHERE method='base' AND model='smollm2-360m' AND "
                                       "hp_hash='68b924053426' AND user_id=?", (u,)).fetchone()[0])
        st = json.loads(conn.execute("SELECT metrics_json FROM runs WHERE method='steer_ttl' AND model='smollm2-360m' "
                                     "AND hp_hash='e9c9af037efa' AND user_id=?", (u,)).fetchone()[0])
        nll, ent, mar, cnt = [], [], [], []
        with torch.no_grad():
            for r in recs[u]["reviews"]:
                b = build_lm_batch(tok, [_rating_pair(r)], train.max_len, dev)
                lg = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1, :].float()
                lab = b["labels"][:, 1:]
                mask = (lab != -100).reshape(-1)
                L = lg.reshape(-1, lg.shape[-1])[mask]
                g = lab.reshape(-1)[mask]
                lp = F.log_softmax(L, -1)
                nll.append(float(-lp.gather(1, g[:, None]).sum()))
                ent.append(float((-(lp.exp() * lp).sum(-1)).sum()))
                t2 = L.topk(2, -1).values
                mar.append(float((t2[:, 0] - t2[:, 1]).sum()))
                cnt.append(int(mask.sum()))
        nll, ent, mar, cnt = map(np.array, (nll, ent, mar, cnt))
        T = cnt[combos].sum(1)
        m_ent, m_mar, m_ce = ent[combos].sum(1) / T, mar[combos].sum(1) / T, nll[combos].sum(1) / T
        steer_set = np.flatnonzero((np.abs(m_ent - st["entropy_base"]) < a.tol_mech) &
                                   (np.abs(m_mar - st["margin_base"]) < a.tol_mech * 10) &
                                   (T == int(round(st["n_positions"]))))
        base_set = np.flatnonzero(np.abs(m_ce - base["eval_ce"]) < a.tol_ce)
        inter = np.intersect1d(steer_set, base_set)
        best_s = int(np.argmin(np.abs(m_ent - st["entropy_base"]) + np.abs(m_mar - st["margin_base"]) / 10))
        rec = {"n_steer_candidates": int(len(steer_set)), "n_base_candidates": int(len(base_set)),
               "n_both": int(len(inter)),
               "steer_best_subset": combos[best_s].tolist(),
               "steer_best_err": [float(m_ent[best_s] - st["entropy_base"]), float(m_mar[best_s] - st["margin_base"])],
               "base_ce_of_steer_best_subset": float(m_ce[best_s]), "archive_base_eval_ce": base["eval_ce"],
               "abs_gap_base_ce_on_steer_subset": float(abs(m_ce[best_s] - base["eval_ce"]))}
        out[u] = rec
        print(u, rec, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
