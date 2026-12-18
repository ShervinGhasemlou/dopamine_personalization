"""Shared adaptation loop for peft adapters (LoRA / IA3)."""

import logging
from typing import Dict, List, Tuple

import torch
from steer.common.config import TrainHP
from steer.common.textbatch import build_lm_batch, iterate_minibatches
from steer.eval.edge_metrics import optimizer_state_bytes

logger: logging.Logger = logging.getLogger(__name__)

# attn + MLP projections, present in both Llama and Qwen2.
LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
IA3_TARGETS = ["k_proj", "v_proj", "down_proj"]
IA3_FF = ["down_proj"]


def adapt_peft(
    peft_model: torch.nn.Module,
    tok,
    train_pairs: List[Tuple[str, str]],
    hp: TrainHP,
    device: str = "cuda",
    seed: int = 0,
) -> Dict:
    params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=hp.lora_lr, weight_decay=hp.weight_decay)

    ce_history: List[float] = []
    step = 0
    done = False
    while not done:
        for mb in iterate_minibatches(train_pairs, hp.batch_size, seed + step):
            batch = build_lm_batch(tok, mb, hp.max_len, device)
            opt.zero_grad(set_to_none=True)
            out = peft_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            out.loss.backward()
            if hp.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, hp.grad_clip)
            opt.step()
            ce_history.append(float(out.loss.detach().cpu()))
            step += 1
            if step >= hp.steps:
                done = True
                break

    return {
        "train_ce_history": ce_history,
        "train_ce_first": ce_history[0] if ce_history else None,
        "train_ce_last": ce_history[-1] if ce_history else None,
        "num_steps": step,
        "optimizer_bytes": optimizer_state_bytes(opt),
    }
