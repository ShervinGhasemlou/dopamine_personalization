"""Explicit tokenized JSONL schema; no reconstruction of missing dataset rules."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import torch


@dataclass(frozen=True)
class Record:
    record_id: str
    user_id: str
    input_ids: list[int]
    labels: list[int]
    rating: int | None = None

    @property
    def prompt_ids(self) -> list[int]:
        first = next(i for i, label in enumerate(self.labels) if label != -100)
        return self.input_ids[:first]


def load_records(path: str | Path, vocab_size: int) -> list[Record]:
    records = []
    seen = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("record_id", "user_id"):
                if not isinstance(row.get(key), str) or not row[key]:
                    raise ValueError(f"Line {line_number}: {key} must be a nonempty string.")
            if row["record_id"] in seen:
                raise ValueError(f"Duplicate record_id: {row['record_id']}")
            seen.add(row["record_id"])
            ids, labels = row.get("input_ids"), row.get("labels")
            if not isinstance(ids, list) or not isinstance(labels, list) or len(ids) != len(labels):
                raise ValueError("input_ids and labels must be equal-length lists.")
            if len(ids) < 2 or any(type(t) is not int or not 0 <= t < vocab_size for t in ids):
                raise ValueError("input_ids contain invalid tokens or fewer than two tokens.")
            if any(type(t) is not int for t in labels):
                raise ValueError("labels must be integers.")
            if labels[0] != -100 or all(t == -100 for t in labels[1:]):
                raise ValueError("Require a masked nonempty prompt and a supervised completion.")
            start = next(i for i, label in enumerate(labels) if label != -100)
            if labels[start:] != ids[start:]:
                raise ValueError("Require one contiguous completion labeled with its input IDs.")
            rating = row.get("rating")
            if rating is not None and (type(rating) is not int or rating not in range(1, 6)):
                raise ValueError("rating must be an integer from 1 to 5.")
            records.append(Record(row["record_id"], row["user_id"], ids, labels, rating))
    if not records:
        raise ValueError("No records found.")
    return records


def collate(records: list[Record], pad_token_id: int, device: str | torch.device) -> dict:
    if not records:
        raise ValueError("Cannot collate an empty batch.")
    length = max(len(r.input_ids) for r in records)
    ids = torch.full((len(records), length), pad_token_id, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(records):
        n = len(row.input_ids)
        ids[i, :n] = torch.tensor(row.input_ids)
        labels[i, :n] = torch.tensor(row.labels)
        mask[i, :n] = 1
    return {k: v.to(device) for k, v in {
        "input_ids": ids, "labels": labels, "attention_mask": mask
    }.items()}


def collate_prompts(records: list[Record], pad_token_id: int, device) -> dict:
    prompts = [r.prompt_ids for r in records]
    length = max(map(len, prompts))
    ids = torch.full((len(records), length), pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, prompt in enumerate(prompts):
        ids[i, -len(prompt):] = torch.tensor(prompt)
        mask[i, -len(prompt):] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
