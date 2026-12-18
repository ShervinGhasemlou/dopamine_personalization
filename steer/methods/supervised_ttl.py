"""Supervised CE adaptation loop for TauGate / ModeCode controllers."""

import logging
from typing import Dict, List, Tuple

import torch
from steer.common.config import TrainHP
from steer.common.textbatch import build_lm_batch, iterate_minibatches
from steer.eval.edge_metrics import optimizer_state_bytes
from steer.models.hooks import TauGateController

logger: logging.Logger = logging.getLogger(__name__)


def adapt_controller(
    model: torch.nn.Module,
    tok,
    controller: TauGateController,
    train_pairs: List[Tuple[str, str]],
    hp: TrainHP,
    device: str = "cuda",
    seed: int = 0,
) -> Dict:
    """Calibrate thresholds, then optimize the controller's trainable params on
    masked CE over the user's train examples. Returns training stats.
    """
    controller.attach()

    # Calibration batches from train prompts (prompt-only forward is fine).
    calib_batches: List[torch.Tensor] = []
    for mb in iterate_minibatches(train_pairs, hp.batch_size, seed):
        b = build_lm_batch(tok, mb, hp.max_len, device)
        calib_batches.append(b["input_ids"])
    controller.calibrate(calib_batches)

    params = controller.trainable_parameters()
    opt = torch.optim.Adam(params, lr=hp.lr, weight_decay=hp.weight_decay)

    ce_history: List[float] = []
    step = 0
    done = False
    while not done:
        for mb in iterate_minibatches(train_pairs, hp.batch_size, seed + step):
            batch = build_lm_batch(tok, mb, hp.max_len, device)
            opt.zero_grad(set_to_none=True)
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = out.loss
            loss.backward()
            if hp.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, hp.grad_clip)
            opt.step()
            ce_history.append(float(loss.detach().cpu()))
            step += 1
            if step >= hp.steps:
                done = True
                break

    # gamma bound diagnostic
    with torch.no_grad():
        gam_max = 0.0
        if controller.mode == "taugate":
            for li in controller.layer_indices:
                _, g = controller.params.get(li)
                gam_max = max(gam_max, float(torch.tanh(g).abs().max().cpu()))
        else:
            _, gamma_all = controller.params._generate()
            gam_max = float(torch.tanh(gamma_all).abs().max().cpu())

    return {
        "train_ce_history": ce_history,
        "train_ce_first": ce_history[0] if ce_history else None,
        "train_ce_last": ce_history[-1] if ce_history else None,
        "gain_abs_max": gam_max,
        "num_steps": step,
        "optimizer_bytes": optimizer_state_bytes(opt),
    }
