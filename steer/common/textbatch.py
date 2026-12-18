"""Tokenization into causal-LM CE batches with prompt tokens masked out of the loss."""

from typing import List, Tuple

import torch


def build_lm_batch(
    tok,
    pairs: List[Tuple[str, str]],
    max_len: int,
    device: str,
) -> dict:
    """Build a padded batch from (prompt, target) pairs.

    Labels are -100 on prompt and pad tokens so CE is computed only over target
    tokens. Returns dict with input_ids, attention_mask, labels.
    """
    input_ids_list: List[List[int]] = []
    labels_list: List[List[int]] = []

    for prompt, target in pairs:
        p_ids = tok(prompt, add_special_tokens=True).input_ids
        t_ids = tok(target, add_special_tokens=False).input_ids
        if tok.eos_token_id is not None:
            t_ids = t_ids + [tok.eos_token_id]
        ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + list(t_ids)
        ids = ids[:max_len]
        labels = labels[:max_len]
        input_ids_list.append(ids)
        labels_list.append(labels)

    max_b = max(len(x) for x in input_ids_list)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    inp = torch.full((len(input_ids_list), max_b), pad_id, dtype=torch.long)
    att = torch.zeros((len(input_ids_list), max_b), dtype=torch.long)
    lab = torch.full((len(input_ids_list), max_b), -100, dtype=torch.long)
    for i, (ids, labels) in enumerate(zip(input_ids_list, labels_list)):
        n = len(ids)
        inp[i, :n] = torch.tensor(ids, dtype=torch.long)
        att[i, :n] = 1
        lab[i, :n] = torch.tensor(labels, dtype=torch.long)
    return {
        "input_ids": inp.to(device),
        "attention_mask": att.to(device),
        "labels": lab.to(device),
    }


def iterate_minibatches(pairs: List[Tuple[str, str]], batch_size: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(pairs), generator=g).tolist()
    for i in range(0, len(order), batch_size):
        yield [pairs[j] for j in order[i : i + batch_size]]
