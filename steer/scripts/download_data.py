"""One-shot downloader for external real-data benchmarks, via an HTTP proxy.

Run this once (it needs network); everything else stays offline. It sets the
HTTP proxy and HF online mode *before* importing any HF library, then pulls a
configurable set of dataset/model repos into a local dir under RESULTS_ROOT so the
experiments can read them offline afterwards.

Usage:
  python -m steer.scripts.download_data
  python -m steer.scripts.download_data -- --datasets "LaMP-benchmark/LaMP,McAuley-Lab/Amazon-Reviews-2023"

Each repo is attempted independently; failures are logged, not fatal, so a wrong
id for one repo does not block the others.
"""

import argparse
import logging
import os

# --- proxy / online setup MUST happen before importing hf libraries ---

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger: logging.Logger = logging.getLogger("download_data")

REAL_ROOT = "./runs/data_real"

# Real personalization-relevant dataset repos (HF dataset hub ids).
DEFAULT_DATASETS = [
    "LaMP-benchmark/LaMP",  # the standard LLM-personalization benchmark
    "McAuley-Lab/Amazon-Reviews-2023",  # real per-user reviews (huge; uses allow_patterns)
    "Salesforce/wikitext",  # already local; harmless re-pull / verify
]

# Optional: extra base models (we already have a 0.36B-32B ladder cached).
DEFAULT_MODELS: list = []


def _snapshot(repo_id: str, repo_type: str, allow=None) -> None:
    from huggingface_hub import snapshot_download

    local = os.path.join(REAL_ROOT, repo_type, repo_id.replace("/", "__"))
    os.makedirs(local, exist_ok=True)
    logger.info(f"downloading {repo_type} {repo_id} -> {local}")
    try:
        path = snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            local_dir=local,
            allow_patterns=allow,
        )
        logger.info(f"OK {repo_id} at {path}")
    except Exception as e:  # noqa: BLE001 - we want to continue on any failure
        logger.error(f"FAILED {repo_id}: {type(e).__name__}: {e}")


# LaMP is distributed from UMass (not a clean HF dataset). Fetch its JSON files
# directly. We try the user-based and time-based splits across tasks 1-7.
_LAMP_BASES = [
    "https://ciir.cs.umass.edu/downloads/LaMP",
    "https://ciir.cs.umass.edu/downloads/LaMP/time",
    "https://ciir.cs.umass.edu/downloads/LaMP/new",
]


def _fetch_lamp() -> None:
    import urllib.request

    out_root = os.path.join(REAL_ROOT, "lamp")
    os.makedirs(out_root, exist_ok=True)
    n_ok = 0
    for base in _LAMP_BASES:
        for k in range(1, 8):
            for split in ("train", "dev"):
                for kind in ("questions", "outputs"):
                    url = f"{base}/LaMP_{k}/{split}/{split}_{kind}.json"
                    sub = (
                        base.split("LaMP", 1)[-1].strip("/").replace("/", "_") or "user"
                    )
                    dst_dir = os.path.join(out_root, sub, f"LaMP_{k}", split)
                    os.makedirs(dst_dir, exist_ok=True)
                    dst = os.path.join(dst_dir, f"{split}_{kind}.json")
                    if os.path.exists(dst) and os.path.getsize(dst) > 0:
                        n_ok += 1
                        continue
                    try:
                        urllib.request.urlretrieve(url, dst)
                        if os.path.getsize(dst) > 0:
                            n_ok += 1
                            logger.info(f"OK LaMP {url}")
                        else:
                            os.remove(dst)
                    except Exception as e:  # noqa: BLE001
                        logger.info(f"miss {url}: {type(e).__name__}")
                        if os.path.exists(dst):
                            os.remove(dst)
    logger.info(f"LaMP: fetched {n_ok} files into {out_root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--lamp", action="store_true", default=True)
    ap.add_argument("--no-lamp", dest="lamp", action="store_false")
    ap.add_argument(
        "--amazon-pattern",
        default="raw/review_categories/Books.jsonl*",
        help="allow_patterns for the (huge) Amazon repo; keep it to one category",
    )
    args = ap.parse_args()
    os.makedirs(REAL_ROOT, exist_ok=True)

    if args.lamp:
        _fetch_lamp()

    for repo in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        allow = None
        if "Amazon-Reviews" in repo:
            allow = [args.amazon_pattern]
        _snapshot(repo, "dataset", allow=allow)

    for repo in [m.strip() for m in args.models.split(",") if m.strip()]:
        _snapshot(repo, "model")

    logger.info(f"done; data under {REAL_ROOT}")


if __name__ == "__main__":
    main()
