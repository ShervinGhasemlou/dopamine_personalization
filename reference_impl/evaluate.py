"""Evaluate target CE, greedy-token agreement, and optional strict rating accuracy.

No synthetic style scorer is reconstructed here. Evaluation writes raw user-level
metrics so future analyses do not have to rely on rounded aggregate summaries.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import load_records, collate, collate_prompts
from dopamine import Dopamine, causal_nll, read_mode_metadata


def parse_rating(text: str) -> int | None:
    stripped = text.strip()
    return int(stripped) if re.fullmatch(r"[1-5]", stripped) else None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--mode-file", type=Path, required=True)
    p.add_argument("--eval-jsonl", type=Path, required=True)
    p.add_argument("--train-manifest", type=Path, required=True,
                   help="The .run.json file emitted by train.py; checks recorded overlap.")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument("--ratings", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--local-files-only", action="store_true")
    return p.parse_args()


@torch.no_grad()
def evaluate(args) -> dict:
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive.")
    meta = read_mode_metadata(args.mode_file)
    revision = args.revision or meta["backbone_revision"]
    base = AutoModelForCausalLM.from_pretrained(
        args.model, revision=revision, local_files_only=args.local_files_only,
        torch_dtype=getattr(torch, args.dtype), attn_implementation="eager",
    ).to(args.device).eval()
    adapter = Dopamine(
        base, meta["user_keys"], backbone_id=args.model,
        backbone_revision=revision,
    ).eval()
    adapter.load_modes(args.mode_file)
    rows = load_records(args.eval_jsonl, base.config.vocab_size)
    manifest = json.loads(args.train_manifest.read_text())
    if manifest["mode_sha256"] != hashlib.sha256(args.mode_file.read_bytes()).hexdigest():
        raise ValueError("Training manifest does not match this mode checkpoint.")
    overlap = {r.record_id for r in rows} & set(manifest["training_record_ids"])
    seqs = {(r.user_id, hashlib.sha256(json.dumps(r.input_ids).encode()).hexdigest()) for r in rows}
    seq_overlap = seqs & {tuple(item) for item in manifest["training_sequence_sha256"]}
    if overlap or seq_overlap:
        raise ValueError("Recorded training/evaluation overlap detected.")
    if any(r.user_id not in adapter.user_to_index for r in rows):
        raise ValueError("An evaluation user has no learned mode.")
    if args.ratings and any(r.rating is None for r in rows):
        raise ValueError("Every rating-evaluation record needs a gold rating.")
    tokenizer = None
    if args.ratings:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model, revision=revision, local_files_only=args.local_files_only,
        )
    pad = manifest["pad_token_id"]
    user_sums = defaultdict(lambda: defaultdict(float))
    outputs = []
    for start in range(0, len(rows), args.batch_size):
        part = rows[start:start + args.batch_size]
        batch = collate(part, pad, args.device)
        ids = [adapter.user_to_index[r.user_id] for r in part]
        conditioned = adapter(
            batch["input_ids"], ids, attention_mask=batch["attention_mask"]
        ).logits
        # The mode context is reset when adapter.forward() returns.
        frozen = base(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            use_cache=False,
        ).logits
        nll, counts = causal_nll(conditioned, batch["labels"])
        base_nll, _ = causal_nll(frozen, batch["labels"])
        target_mask = batch["labels"][:, 1:] != -100
        agree = ((conditioned[:, :-1].argmax(-1) == frozen[:, :-1].argmax(-1))
                 & target_mask).sum(-1)
        completions = [None] * len(part)
        if tokenizer is not None:
            prompts = collate_prompts(part, pad, args.device)
            generated = adapter.generate(
                **prompts, user_ids=ids, max_new_tokens=args.max_new_tokens,
                pad_token_id=pad,
            )
            completions = tokenizer.batch_decode(
                generated[:, prompts["input_ids"].shape[1]:], skip_special_tokens=True,
            )
        for i, row in enumerate(part):
            total = user_sums[row.user_id]
            total["nll"] += float(nll[i])
            total["frozen_nll"] += float(base_nll[i])
            total["tokens"] += int(counts[i])
            total["agreements"] += int(agree[i])
            total["examples"] += 1
            prediction = parse_rating(completions[i]) if args.ratings else None
            if args.ratings:
                total["correct"] += int(prediction == row.rating)
                total["invalid"] += int(prediction is None)
            outputs.append({
                "record_id": row.record_id, "user_id": row.user_id,
                "target_tokens": int(counts[i]),
                "target_ce": float(nll[i] / counts[i]),
                "frozen_target_ce": float(base_nll[i] / counts[i]),
                "completion": completions[i], "predicted_rating": prediction,
                "gold_rating": row.rating,
            })
    users = []
    for key, s in user_sums.items():
        row = {
            "user_id": key, "examples": int(s["examples"]),
            "target_ce": s["nll"] / s["tokens"],
            "frozen_target_ce": s["frozen_nll"] / s["tokens"],
            "teacher_forced_top1_agreement": s["agreements"] / s["tokens"],
        }
        if args.ratings:
            row["rating_accuracy"] = s["correct"] / s["examples"]
            row["invalid_fraction"] = s["invalid"] / s["examples"]
        users.append(row)
    metric_names = ["target_ce", "frozen_target_ce", "teacher_forced_top1_agreement"]
    if args.ratings:
        metric_names += ["rating_accuracy", "invalid_fraction"]
    report = {
        "implementation": "new_reference_implementation",
        "aggregation": "unweighted_mean_of_user_metrics",
        "users": users, "records": outputs,
        "means": {k: sum(r[k] for r in users) / len(users) for k in metric_names},
        "data_sha256": hashlib.sha256(args.eval_jsonl.read_bytes()).hexdigest(),
        "mode_sha256": hashlib.sha256(args.mode_file.read_bytes()).hexdigest(),
        "rating_parser": "entire_stripped_completion_must_match_[1-5]" if args.ratings else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["means"]))
    return report


if __name__ == "__main__":
    evaluate(parse_args())
