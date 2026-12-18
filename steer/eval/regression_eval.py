"""Regression / safety eval: held-out CE on user targets, generic-prompt CE drift,
and KL drift from base on user prompts.
"""

from typing import Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F
from steer.common.textbatch import build_lm_batch


def make_batches(
    tok,
    pairs: List[Tuple[str, str]],
    max_len: int,
    device: str,
    batch_size: int,
    prefix: str = "",
) -> List[dict]:
    if prefix:
        pairs = [(prefix + p, t) for (p, t) in pairs]
    batches = []
    for i in range(0, len(pairs), batch_size):
        batches.append(build_lm_batch(tok, pairs[i : i + batch_size], max_len, device))
    return batches


@torch.no_grad()
def teacher_forced_ce(model: torch.nn.Module, batches: List[dict]) -> float:
    total_loss = 0.0
    total_tok = 0
    for b in batches:
        out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
        logits = out.logits[:, :-1, :]
        labels = b["labels"][:, 1:]
        mask = labels != -100
        if mask.sum() == 0:
            continue
        ll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_loss += float(ll)
        total_tok += int(mask.sum())
    return total_loss / max(1, total_tok)


@torch.no_grad()
def mean_kl_drift(
    get_logits_base: Callable[[dict], torch.Tensor],
    get_logits_adapt: Callable[[dict], torch.Tensor],
    batches: List[dict],
) -> float:
    """Mean KL(base || adapt) over target positions (labels != -100)."""
    total_kl = 0.0
    total_tok = 0
    for b in batches:
        lb = get_logits_base(b)[:, :-1, :]
        la = get_logits_adapt(b)[:, :-1, :]
        labels = b["labels"][:, 1:]
        mask = (labels != -100).reshape(-1)
        if mask.sum() == 0:
            continue
        pb = F.log_softmax(lb.reshape(-1, lb.shape[-1])[mask], dim=-1)
        pa = F.log_softmax(la.reshape(-1, la.shape[-1])[mask], dim=-1)
        kl = (pb.exp() * (pb - pa)).sum(dim=-1)
        total_kl += float(kl.sum())
        total_tok += int(mask.sum())
    return total_kl / max(1, total_tok)
