"""Batched greedy generation with left padding (shared code).

The original evaluation (steer/eval/personalization_eval.evaluate_generation) generates one prompt at a time. This
module generates a list of prompts in left-padded batches with the same decoding settings (greedy, num_beams=1,
max_new_tokens=64, pad_token_id=tok.pad_token_id, prompt tokenized with the tokenizer's default special tokens).
Real tokens get the same position ids as unpadded (HF generate derives position_ids from the attention mask) and pad
keys are masked, so outputs are mathematically identical; numerically they can differ by kernel-shape effects, which
can flip a greedy argmax at near-ties. We checked it against the original path; keep the original per-prompt path for headline numbers unless the agreement is exact.

Works for any model the original path works for (frozen base with SteerController hooks attached, peft models). The
additive Dopamine hook also touches pad positions, which is harmless because pad keys are masked.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch

from exp.common import scorer_v2


@torch.no_grad()
def generate_batched(model, tok, prompts: Sequence[str], device: str, prefix: str = "", max_new_tokens: int = 64,
                     batch_size: int = 16) -> List[str]:
    out_texts: List[str] = []
    old_side = tok.padding_side
    tok.padding_side = "left"
    try:
        for i in range(0, len(prompts), batch_size):
            chunk = [prefix + p for p in prompts[i : i + batch_size]]
            enc = tok(chunk, return_tensors="pt", padding=True).to(device)
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                 pad_token_id=tok.pad_token_id)
            new = out[:, enc["input_ids"].shape[1] :]
            out_texts.extend(tok.decode(row, skip_special_tokens=True) for row in new)
    finally:
        tok.padding_side = old_side
    return out_texts


@torch.no_grad()
def generate_original(model, tok, prompts: Sequence[str], device: str, prefix: str = "",
                      max_new_tokens: int = 64) -> List[str]:
    """The archived per-prompt path (steer.eval.personalization_eval.generate), returning the texts."""
    from steer.eval.personalization_eval import generate

    return [generate(model, tok, p, device, prefix=prefix, max_new_tokens=max_new_tokens) for p in prompts]


def evaluate_generation_v2(model, tok, eval_pairs: Sequence[Tuple[str, str]], axes: Dict[str, str], device: str,
                           prefix: str = "", gen_n: int = 16, max_new_tokens: int = 64,
                           scored_axes: Optional[Sequence[str]] = None, batched: bool = False,
                           batch_size: int = 16) -> Dict:
    """Drop-in for steer's evaluate_generation that also returns v2/v2f scores, the oracle and the texts.

    Top-level keys are v1 (identical to evaluate_generation when batched=False); extra keys: "v2", "v2f", "oracle"
    ({"v1","v2","v2f"} on the full reference targets), "oracle_reach" (targets cut to max_new_tokens tokens: the
    ceiling a perfect model can reach under the protocol), "texts".
    """
    n = min(gen_n, len(eval_pairs))
    prompts = [p for p, _ in list(eval_pairs)[:n]]
    if batched:
        texts = generate_batched(model, tok, prompts, device, prefix, max_new_tokens, batch_size)
    else:
        texts = generate_original(model, tok, prompts, device, prefix, max_new_tokens)
    sc = scorer_v2.score_texts(texts, axes, scored_axes)
    out = dict(sc["v1"])
    out["v2"] = sc["v2"]
    out["v2f"] = sc["v2f"]
    out["oracle"] = scorer_v2.oracle_scores(eval_pairs, axes, n, scored_axes)
    out["oracle_reach"] = scorer_v2.oracle_scores_reachable(eval_pairs, axes, tok, n, max_new_tokens, scored_axes)
    out["texts"] = texts
    return out
