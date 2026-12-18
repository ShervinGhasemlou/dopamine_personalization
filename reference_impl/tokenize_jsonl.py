"""Prepare explicit prompt/completion JSONL with a documented token boundary.

Input: record_id, user_id, prompt, completion, optional integer rating.
This plain-text format does not reconstruct the original chat templates.
"""
import argparse
import json
from pathlib import Path
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--revision")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bos", action="store_true")
    p.add_argument("--eos", action="store_true")
    p.add_argument("--local-files-only", action="store_true")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(
        args.tokenizer, revision=args.revision, local_files_only=args.local_files_only,
    )
    if args.bos and tok.bos_token_id is None or args.eos and tok.eos_token_id is None:
        raise ValueError("The requested BOS/EOS token is undefined.")
    result = []
    for line in args.input.read_text().splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        # Tokenize separately so the conditioning/target boundary is unambiguous.
        prompt = tok.encode(raw["prompt"], add_special_tokens=False)
        target = tok.encode(raw["completion"], add_special_tokens=False)
        if args.bos:
            prompt.insert(0, tok.bos_token_id)
        if args.eos:
            target.append(tok.eos_token_id)
        if not prompt or not target:
            raise ValueError("Both prompt and completion must contain tokens.")
        row = {
            "record_id": raw["record_id"], "user_id": raw["user_id"],
            "input_ids": prompt + target, "labels": [-100] * len(prompt) + target,
        }
        if "rating" in raw:
            row["rating"] = raw["rating"]
        result.append(json.dumps(row))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(result) + "\n")
    args.output.with_suffix(".tokenization.json").write_text(json.dumps({
        "tokenizer": args.tokenizer, "revision": args.revision,
        "prompt_and_completion_tokenized_separately": True,
        "chat_template": None, "bos": args.bos, "eos": args.eos,
        "truncation": None,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
