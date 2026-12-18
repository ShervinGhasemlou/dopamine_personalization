"""Setup step 3: Amazon Reviews 2023 Books -> the archived 2,000-user pool, user lists, provenance (box side).

Original pipeline: steer/scripts/download_data.py (huggingface_hub snapshot_download of
raw/review_categories/Books.jsonl, 20.1 GB) then steer/scripts/prep_amazon.py (streams the file, keeps the first 2,000
users reaching 24 reviews, max 8M lines). Through some Hugging Face mirrors snapshot_download fails on LFS
files, and prep only reads the first ~304k lines (Books.jsonl is grouped by user), so this driver:
  1. GET-downloads a prefix of Books.jsonl (default 1.2 GB) with exp/common/fetch_hf.py, keeps complete lines only;
  2. runs the ORIGINAL prep_amazon.py on it (unchanged; --src/--out are its own flags) and checks that prep stopped on
     --target-users (2,000) strictly before the end of the prefix, so the output equals prep on the full file;
  3. writes sha256s, the user lists and DATA_INFO.json under data/amazon/.
The original download_data.py is attempted separately (see exp/setup/run_setup_jobs.sh) and logged either way.

User lists (indices into the pool order, which is the order run_real uses: records[:n_users]):
  test_smollm2 = 0..299 (archived SmolLM2 users), test_qwen15 = 0..149 (archived Qwen2.5-1.5B users),
  val = 300..499 (200 users), pooled_train = 500..1499 (1,000 users), spare = 1500..1999. All disjoint from tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

from exp.common import fetch_hf

REPO = "McAuley-Lab/Amazon-Reviews-2023"
PATH = "raw/review_categories/Books.jsonl"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/amazon")
    ap.add_argument("--prefix-bytes", type=int, default=1_200_000_000)
    ap.add_argument("--expect-sha256", default="a98ddad460c93ff70a2974a8cf1a0968f87fb862dc09030c05347df1312ec279",
                    help="sha256 of the same prep run on the Mac (prefix streamed through the same mirror)")
    a = ap.parse_args()
    od = a.out_dir
    os.makedirs(os.path.join(od, "raw"), exist_ok=True)
    os.makedirs(os.path.join(od, "logs"), exist_ok=True)
    info = {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "repo": REPO, "path": PATH}
    meta = fetch_hf.model_info(REPO, "datasets")
    info["dataset_revision"] = meta["sha"]
    full = next(f for f in fetch_hf.tree(REPO, meta["sha"], "datasets") if f["path"] == PATH)
    info["full_file_size"] = full.get("size")
    info["full_file_lfs_sha256"] = (full.get("lfs") or {}).get("oid")
    raw_part = os.path.join(od, "raw", "Books.prefix.bytes")
    t0 = time.time()
    got = fetch_hf.download(f"{fetch_hf.E}/datasets/{REPO}/resolve/{meta['sha']}/{PATH}", raw_part, -1, a.prefix_bytes)
    info["prefix_download_bytes"] = got
    info["prefix_download_seconds"] = round(time.time() - t0, 1)
    prefix = os.path.join(od, "raw", "Books.prefix_complete_lines.jsonl")
    n_lines = 0
    with open(raw_part, "rb") as f, open(prefix, "wb") as g:
        data = f.read()
        cut = data.rfind(b"\n") + 1
        g.write(data[:cut])
        n_lines = data[:cut].count(b"\n")
    info["prefix_complete_lines"] = n_lines
    info["prefix_sha256"] = sha256(prefix)
    out = os.path.join(od, "amazon_books_users.jsonl")
    log = os.path.join(od, "logs", "prep_amazon.log")
    root = os.environ.get("DOPA_ROOT", ".")
    cmd = [sys.executable, os.path.join(root, "steer", "scripts", "prep_amazon.py"), "--src", prefix, "--out", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    open(log, "w").write(r.stdout + r.stderr)
    m = re.search(r"selected (\d+) users after ([\d,]+) lines", r.stdout + r.stderr)
    if r.returncode != 0 or not m:
        raise SystemExit(f"prep failed rc={r.returncode}; see {log}")
    sel, stop_line = int(m.group(1)), int(m.group(2).replace(",", ""))
    info.update({"prep_cmd": " ".join(cmd), "prep_selected_users": sel, "prep_stopped_after_lines": stop_line,
                 "prep_complete_because_target_reached": bool(sel == 2000 and stop_line < n_lines)})
    if not info["prep_complete_because_target_reached"]:
        raise SystemExit(f"prefix too short: prep read {stop_line} of {n_lines} lines and selected {sel}")
    info["pool_sha256"] = sha256(out)
    info["pool_sha256_matches_mac_prep"] = info["pool_sha256"] == a.expect_sha256
    recs = [json.loads(l) for l in open(out)]
    info["pool_users"] = len(recs)
    info["reviews_per_user"] = sorted({len(r["reviews"]) for r in recs})
    lists = {"test_smollm2": range(0, 300), "test_qwen15": range(0, 150), "val": range(300, 500),
             "pooled_train": range(500, 1500), "spare": range(1500, 2000)}
    for name, rng in lists.items():
        json.dump([{"idx": i, "user_id": recs[i]["user_id"]} for i in rng],
                  open(os.path.join(od, f"users_{name}.json"), "w"))
    info["user_lists"] = {k: [v.start, v.stop - 1] for k, v in lists.items()}
    info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    json.dump(info, open(os.path.join(od, "DATA_INFO.json"), "w"), indent=1)
    print(json.dumps(info, indent=1), flush=True)


if __name__ == "__main__":
    main()
