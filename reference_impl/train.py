"""Train each user's Dopamine mode separately from explicit tokenized histories."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import platform

import torch
import transformers
from transformers import AutoModelForCausalLM

from data import load_records, collate
from dopamine import Dopamine, causal_nll


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="HF identifier or local checkpoint directory.")
    p.add_argument("--revision", help="Pin the immutable HF revision for a research run.")
    p.add_argument("--train-jsonl", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="Mode-only .safetensors checkpoint.")
    p.add_argument("--steps", type=int, default=60, help="Optimization steps per user.")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument("--pad-token-id", type=int)
    p.add_argument("--local-files-only", action="store_true")
    return p.parse_args()


def train(args) -> dict:
    if args.steps < 1 or args.batch_size < 1 or not 0 < args.lr < float("inf"):
        raise ValueError("steps, batch-size, and lr must be positive.")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    backbone = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, local_files_only=args.local_files_only,
        torch_dtype=getattr(torch, args.dtype), attn_implementation="eager",
    ).to(args.device)
    records = load_records(args.train_jsonl, backbone.config.vocab_size)
    grouped = defaultdict(list)
    for row in records:
        grouped[row.user_id].append(row)
    user_keys = sorted(grouped)
    pad = args.pad_token_id
    if pad is None:
        pad = backbone.config.pad_token_id
    if pad is None:
        raise ValueError("Supply --pad-token-id when the checkpoint has no padding token.")
    if not 0 <= pad < backbone.config.vocab_size:
        raise ValueError("Invalid pad token ID.")
    revision = args.revision or getattr(backbone.config, "_commit_hash", None)
    adapter = Dopamine(
        backbone, user_keys, backbone_id=args.model, backbone_revision=revision,
    ).train()
    summaries = []
    for user_index, key in enumerate(user_keys):
        # Independent optimizer state and 60 steps PER USER, not shared global steps.
        optimizer = torch.optim.Adam(
            [adapter.modes[user_index]], lr=args.lr, betas=(0.9, 0.999), eps=1e-8,
            weight_decay=0.0,
        )
        rng = random.Random(args.seed + user_index)
        rows = grouped[key]
        losses = []
        for _ in range(args.steps):
            selected = [rows[rng.randrange(len(rows))] for _ in range(args.batch_size)]
            batch = collate(selected, pad, args.device)
            adapter.zero_grad(set_to_none=True)
            outputs = adapter(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                user_ids=[user_index] * len(selected),
            )
            nll, count = causal_nll(outputs.logits, batch["labels"])
            loss = nll.sum() / count.sum()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Nonfinite loss for user index {user_index}.")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        summaries.append({
            "user_index": user_index, "history_examples": len(rows),
            "first_batch_ce": losses[0], "last_batch_ce": losses[-1],
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    adapter.save_modes(args.output)
    report = {
        "implementation": "new_reference_implementation",
        "backbone_id": args.model, "backbone_revision": revision,
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "device": args.device,
        "dtype": args.dtype, "seed": args.seed, "steps_per_user": args.steps,
        "batch_size": args.batch_size, "learning_rate": args.lr,
        "optimizer": "Adam", "betas": [0.9, 0.999], "eps": 1e-8,
        "weight_decay": 0.0, "sampling": "with_replacement_per_user",
        "backbone_mode": "eval", "attention_implementation": "eager",
        "parameters_per_user": adapter.parameters_per_user,
        "users": len(user_keys), "pad_token_id": pad,
        "data_sha256": hashlib.sha256(args.train_jsonl.read_bytes()).hexdigest(),
        "mode_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "training_record_ids": [r.record_id for r in records],
        "training_sequence_sha256": [
            [r.user_id, hashlib.sha256(json.dumps(r.input_ids).encode()).hexdigest()]
            for r in records
        ],
        "summaries": summaries,
    }
    args.output.with_suffix(".run.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in
                      ["users", "parameters_per_user", "steps_per_user", "backbone_revision"]}))
    return report


if __name__ == "__main__":
    train(parse_args())
