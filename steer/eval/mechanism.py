"""Mechanism probes that explain *why* an activation mode lowers cross-entropy
without changing generation: it nudges the next-token distribution but rarely
flips the argmax.

All metrics are computed over target positions (labels != -100) by comparing the
base and adapted next-token distributions.
"""

from typing import Callable, Dict, List

import torch
import torch.nn.functional as F


@torch.no_grad()
def mechanism_metrics(
    get_logits_base: Callable[[dict], torch.Tensor],
    get_logits_adapt: Callable[[dict], torch.Tensor],
    batches: List[dict],
) -> Dict[str, float]:
    """Return a dict of mechanism statistics aggregated over target tokens:

    * argmax_agreement: fraction of positions where the top-1 token is unchanged
      (high => adaptation cannot change which token is generated greedily).
    * top5_agreement: fraction where base top-1 stays within adapted top-5.
    * entropy_base / entropy_adapt: mean next-token entropy (nats).
    * margin_base / margin_adapt: mean top1-top2 logit margin.
    * mean_kl: KL(base || adapt) (nats), for reference.
    * target_logprob_gain: mean increase in the gold token's log-prob (this is
      exactly what drives the CE reduction).
    """
    agree = total = 0
    top5 = 0
    ent_b = ent_a = marg_b = marg_a = kl_sum = tlp_gain = 0.0
    for b in batches:
        lb = get_logits_base(b)[:, :-1, :].float()
        la = get_logits_adapt(b)[:, :-1, :].float()
        labels = b["labels"][:, 1:]
        mask = (labels != -100).reshape(-1)
        n = int(mask.sum())
        if n == 0:
            continue
        V = lb.shape[-1]
        lb = lb.reshape(-1, V)[mask]
        la = la.reshape(-1, V)[mask]
        gold = labels.reshape(-1)[mask]

        ab = lb.argmax(dim=-1)
        aa = la.argmax(dim=-1)
        agree += int((ab == aa).sum())
        top5_idx = la.topk(5, dim=-1).indices
        top5 += int((top5_idx == ab.unsqueeze(1)).any(dim=1).sum())
        total += n

        pb = F.log_softmax(lb, dim=-1)
        pa = F.log_softmax(la, dim=-1)
        ent_b += float((-(pb.exp() * pb).sum(-1)).sum())
        ent_a += float((-(pa.exp() * pa).sum(-1)).sum())
        # top1-top2 margin in logit space
        tb = lb.topk(2, dim=-1).values
        ta = la.topk(2, dim=-1).values
        marg_b += float((tb[:, 0] - tb[:, 1]).sum())
        marg_a += float((ta[:, 0] - ta[:, 1]).sum())
        kl_sum += float((pb.exp() * (pb - pa)).sum(-1).sum())
        tlp_gain += float(
            (pa.gather(1, gold.unsqueeze(1)) - pb.gather(1, gold.unsqueeze(1))).sum()
        )
    d = max(1, total)
    return {
        "argmax_agreement": agree / d,
        "top5_agreement": top5 / d,
        "entropy_base": ent_b / d,
        "entropy_adapt": ent_a / d,
        "entropy_change": (ent_a - ent_b) / d,
        "margin_base": marg_b / d,
        "margin_adapt": marg_a / d,
        "mean_kl": kl_sum / d,
        "target_logprob_gain": tlp_gain / d,
        "n_positions": float(total),
    }
