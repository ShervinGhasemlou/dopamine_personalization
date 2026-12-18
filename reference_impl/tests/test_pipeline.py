import argparse
import json
from pathlib import Path
import subprocess
import sys

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from conftest import make_backbone
from data import load_records
from evaluate import evaluate, parse_rating
from train import train


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def test_train_evaluate_and_tokenize_cli_roundtrip(tmp_path):
    base_dir = tmp_path / "tiny-model"
    make_backbone().save_pretrained(base_dir)
    vocab = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3,
             "review": 4, "1": 5, "2": 6, "3": 7, "4": 8, "5": 9}
    vocab.update({f"word{i}": i for i in range(10, 32)})
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", bos_token="[BOS]",
        eos_token="[EOS]", unk_token="[UNK]",
    ).save_pretrained(base_dir)
    raw = tmp_path / "raw.jsonl"
    train_path = tmp_path / "train.jsonl"
    write_rows(raw, [
        {"record_id": "train-a", "user_id": "a", "prompt": "review word10",
         "completion": "5", "rating": 5},
        {"record_id": "train-b", "user_id": "b", "prompt": "review word11",
         "completion": "1", "rating": 1},
    ])
    root = Path(__file__).resolve().parents[1]
    subprocess.run([
        sys.executable, str(root / "tokenize_jsonl.py"), "--tokenizer", str(base_dir),
        "--input", str(raw), "--output", str(train_path), "--bos", "--local-files-only",
    ], check=True, capture_output=True, text=True)
    mode_file = tmp_path / "modes.safetensors"
    args = argparse.Namespace(
        model=str(base_dir), revision=None, train_jsonl=train_path,
        output=mode_file, steps=3, batch_size=2, lr=.01, seed=0,
        device="cpu", dtype="float32", pad_token_id=0, local_files_only=True,
    )
    report = train(args)
    assert report["users"] == 2 and report["parameters_per_user"] == 32
    assert all(r["last_batch_ce"] < r["first_batch_ce"] for r in report["summaries"])
    eval_path = tmp_path / "eval.jsonl"
    write_rows(eval_path, [
        {"record_id": "eval-a", "user_id": "a",
         "input_ids": [1, 4, 12, 9], "labels": [-100, -100, -100, 9], "rating": 5},
        {"record_id": "eval-b", "user_id": "b",
         "input_ids": [1, 4, 13, 5], "labels": [-100, -100, -100, 5], "rating": 1},
    ])
    ev = argparse.Namespace(
        model=str(base_dir), revision=None, mode_file=mode_file,
        eval_jsonl=eval_path, train_manifest=mode_file.with_suffix(".run.json"),
        output=tmp_path / "metrics.json", batch_size=2, device="cpu",
        dtype="float32", ratings=True, max_new_tokens=1, local_files_only=True,
    )
    scores = evaluate(ev)
    assert len(scores["users"]) == 2
    assert 0 <= scores["means"]["rating_accuracy"] <= 1
    assert 0 <= scores["means"]["teacher_forced_top1_agreement"] <= 1
    assert all(row["target_tokens"] == 1 for row in scores["records"])
    ev.eval_jsonl = train_path
    with pytest.raises(ValueError, match="overlap"):
        evaluate(ev)


@pytest.mark.parametrize("text,expected", [
    ("1", 1), (" 5\n", 5), ("10", None), ("4 stars", None), ("", None),
])
def test_strict_rating_parser(text, expected):
    assert parse_rating(text) == expected


def test_rejects_invalid_target_mask(tmp_path):
    path = tmp_path / "bad.jsonl"
    write_rows(path, [{"record_id": "x", "user_id": "a",
                      "input_ids": [1, 4, 5], "labels": [-100, 4, -100]}])
    with pytest.raises(ValueError, match="contiguous"):
        load_records(path, 32)
