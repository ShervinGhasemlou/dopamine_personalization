"""GET-based fetcher for the Hugging Face Hub, or for a mirror given by HF_ENDPOINT.

It uses plain GETs on .../resolve/<rev>/<path>, which also work through mirrors on which huggingface_hub cannot
download LFS files.

Models land in the standard hub layout so that steer/common/config.py (which looks in ~/.cache/huggingface/hub)
resolves them offline:
    $HF_HUB_CACHE/models--<org>--<name>/snapshots/<source_commit_sha>/<files>   and   refs/main = <source_commit_sha>
Every file is size-checked against the repository tree; LFS files are also sha256-checked (--verify) when the tree
exposes the LFS oid. A JSON manifest records repo, revision, files, sizes and hashes.

Gated repos (the Llama-3.2 repos) can be installed under the gated name from a byte-identical ungated copy with
--source: every weight/config/tokenizer file must have the same git blob id as the gated repo's tree, otherwise the
fetch fails. Files whose blob ids differ are listed in the manifest; generation_config.json files that are invalid JSON
(early uploads of the Llama-3.2 repos) are rewritten with the same keys as valid JSON and recorded as such.

Usage:
  python -m exp.common.fetch_hf model HuggingFaceTB/SmolLM2-360M [--source org/name] [--verify] [--manifest out.json]
  python -m exp.common.fetch_hf models list.txt --manifest out.json   # lines: "<target> [<source>]"
  python -m exp.common.fetch_hf dataset-file McAuley-Lab/Amazon-Reviews-2023 raw/review_categories/Books.jsonl \
      --out data/amazon/raw/Books.jsonl [--max-bytes N]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import fnmatch
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional

import requests

E = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HUB = os.environ.get("HF_HUB_CACHE", os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub"))
KEEP = ["*.json", "*.safetensors", "*.model", "*.tiktoken", "tokenizer*", "*.jinja", "merges.txt", "vocab.txt", "*.py"]
SKIP_PREFIX = ("original/", "onnx/", "openvino/", "metal/", "gguf/", ".git")
S = requests.Session()


def _get_json(url: str, tries: int = 6):
    err = None
    for a in range(tries):
        try:
            r = S.get(url, timeout=120)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(5 * (a + 1))
    raise RuntimeError(f"GET {url} failed: {err!r}")


def model_info(repo: str, kind: str = "models") -> dict:
    return _get_json(f"{E}/api/{kind}/{repo}")


def tree(repo: str, rev: str, kind: str = "models") -> List[dict]:
    d = _get_json(f"{E}/api/{kind}/{repo}/tree/{rev}?recursive=true")
    return [x for x in d if x.get("type") == "file"]


def wanted(path: str) -> bool:
    base = os.path.basename(path)
    if path.startswith(SKIP_PREFIX) or base.startswith("consolidated"):
        return False
    if "/" in path:  # sub-folders: only safetensors shards
        return base.endswith(".safetensors")
    return any(fnmatch.fnmatch(base, k) for k in KEEP)


def sha256_file(p: str, bufsize: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(url: str, dst: str, size: int = -1, max_bytes: Optional[int] = None, tries: int = 8) -> int:
    """Stream url -> dst (atomic via .part, resumable with Range when the server honours it)."""
    if os.path.exists(dst) and (size < 0 or os.path.getsize(dst) == size) and max_bytes is None:
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".part"
    err = None
    for a in range(tries):
        try:
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            headers = {"Range": f"bytes={have}-"} if have > 0 else {}
            with S.get(url, stream=True, timeout=(60, 900), headers=headers) as r:
                r.raise_for_status()
                mode = "ab" if (have > 0 and r.status_code == 206) else "wb"
                if mode == "wb":
                    have = 0
                with open(tmp, mode) as out:
                    for chunk in r.iter_content(8 << 20):
                        out.write(chunk)
                        have += len(chunk)
                        if max_bytes is not None and have >= max_bytes:
                            break
            got = os.path.getsize(tmp)
            if max_bytes is None and size >= 0 and got != size:
                raise IOError(f"size mismatch {dst}: {got} != {size}")
            os.replace(tmp, dst)
            return got
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(10 * (a + 1))
    raise RuntimeError(f"{url}: {err!r}"[:400])


def _fix_generation_config(p: str) -> Optional[str]:
    """Early uploads of the Llama-3.2 repos ship generation_config.json with a JSON syntax error (trailing/missing comma). Rewrite it with
    the same keys/values as valid JSON. Returns a note if rewritten."""
    raw = open(p).read()
    try:
        json.loads(raw)
        return None
    except json.JSONDecodeError:
        pass
    import re

    pairs = re.findall(r'"([^"]+)"\s*:\s*("[^"]*"|true|false|null|-?[0-9.eE+-]+)', raw)
    d = {k: json.loads(v) for k, v in pairs}
    os.replace(p, p + ".orig_invalid_json")
    with open(p, "w") as f:
        json.dump(d, f, indent=2)
    return f"generation_config.json was invalid JSON; rewritten with identical keys {sorted(d)} (original kept as .orig_invalid_json)"


def fetch_model(target: str, source: Optional[str] = None, verify: bool = False, threads: int = 8) -> Dict:
    """Download `source` (default: target) into the hub layout under the name `target`."""
    t0 = time.time()
    src = source or target
    info = model_info(src)
    rev = info["sha"]
    files = [f for f in tree(src, rev) if wanted(f["path"])]
    if not any(f["path"].endswith(".safetensors") for f in files):
        raise RuntimeError(f"{src}@{rev}: no safetensors in tree")
    rec: Dict = {"target": target, "source": src, "revision": rev, "lastModified": info.get("lastModified")}
    if source and source != target:  # byte-identity check against the gated target's tree
        tgt_info = model_info(target)
        tgt_tree = {f["path"]: f for f in tree(target, tgt_info["sha"])}
        rec["target_revision"] = tgt_info["sha"]
        same, diff = [], []
        for f in files:
            g = tgt_tree.get(f["path"])
            (same if (g is not None and g.get("oid") == f.get("oid") and g.get("size") == f.get("size")) else diff).append(f["path"])
        rec["identical_blob_ids"] = same
        rec["different_from_target"] = diff
        critical = [p for p in diff if not p.endswith(("generation_config.json", "README.md"))]
        if critical:
            raise RuntimeError(f"{src} differs from {target} on {critical}; refusing to install under the gated name")
    snap = os.path.join(HUB, "models--" + target.replace("/", "--"), "snapshots", rev)
    os.makedirs(snap, exist_ok=True)

    def one(f):
        return download(f"{E}/{src}/resolve/{rev}/{f['path']}", os.path.join(snap, f["path"]), f.get("size", -1))

    with cf.ThreadPoolExecutor(threads) as ex:
        new_bytes = sum(ex.map(one, files))
    refs = os.path.join(HUB, "models--" + target.replace("/", "--"), "refs")
    os.makedirs(refs, exist_ok=True)
    with open(os.path.join(refs, "main"), "w") as f:
        f.write(rev)
    notes = []
    gc = os.path.join(snap, "generation_config.json")
    if os.path.exists(gc):
        n = _fix_generation_config(gc)
        if n:
            notes.append(n)
    out_files = []
    for f in files:
        p = os.path.join(snap, f["path"])
        ent = {"path": f["path"], "size": os.path.getsize(p), "git_oid": f.get("oid")}
        lfs = (f.get("lfs") or {}).get("oid")
        if lfs and set(lfs) != {"*"}:
            ent["lfs_sha256"] = lfs
            if verify:
                h = sha256_file(p)
                ent["sha256_ok"] = h == lfs
                if h != lfs:
                    raise RuntimeError(f"sha256 mismatch {p}")
        out_files.append(ent)
    rec.update({"snapshot": snap, "files": out_files, "notes": notes, "total_gb": sum(x["size"] for x in out_files) / 1e9,
                "new_gb": new_bytes / 1e9, "seconds": round(time.time() - t0, 1)})
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model")
    m.add_argument("repo")
    m.add_argument("--source", default=None)
    m.add_argument("--verify", action="store_true")
    m.add_argument("--manifest", default=None)
    ms = sub.add_parser("models")
    ms.add_argument("listfile")
    ms.add_argument("--verify", action="store_true")
    ms.add_argument("--manifest", required=True)
    ms.add_argument("--npar", type=int, default=3)
    d = sub.add_parser("dataset-file")
    d.add_argument("repo")
    d.add_argument("path")
    d.add_argument("--out", required=True)
    d.add_argument("--rev", default=None)
    d.add_argument("--max-bytes", type=int, default=None)
    a = ap.parse_args()

    if a.cmd == "model":
        rec = fetch_model(a.repo, a.source, a.verify)
        print(json.dumps({k: v for k, v in rec.items() if k != "files"}, indent=1), flush=True)
        if a.manifest:
            json.dump(rec, open(a.manifest, "w"), indent=1)
    elif a.cmd == "models":
        jobs = []
        for line in open(a.listfile):
            line = line.split("#", 1)[0].strip()
            if line:
                parts = line.split()
                jobs.append((parts[0], parts[1] if len(parts) > 1 else None))
        recs = {}

        def run(job):
            tgt, src = job
            try:
                r = fetch_model(tgt, src, a.verify)
                print(f"MODEL_OK {tgt} <- {r['source']}@{r['revision']} {r['total_gb']:.1f}GB new={r['new_gb']:.1f}GB "
                      f"{r['seconds']:.0f}s notes={r['notes']}", flush=True)
                return tgt, r
            except Exception as e:  # noqa: BLE001
                print(f"MODEL_FAIL {tgt} {e!r}"[:500], flush=True)
                return tgt, {"target": tgt, "source": src, "error": repr(e)[:500]}

        with cf.ThreadPoolExecutor(a.npar) as ex:
            for tgt, r in ex.map(run, jobs):
                recs[tgt] = r
                json.dump(recs, open(a.manifest, "w"), indent=1)
        print("DOWNLOADS_DONE", flush=True)
    else:
        info = model_info(a.repo, "datasets")
        rev = a.rev or info["sha"]
        size = next((f.get("size", -1) for f in tree(a.repo, rev, "datasets") if f["path"] == a.path), -1)
        t0 = time.time()
        got = download(f"{E}/datasets/{a.repo}/resolve/{rev}/{a.path}", a.out, size, a.max_bytes)
        print(json.dumps({"repo": a.repo, "revision": rev, "path": a.path, "out": a.out, "bytes": got,
                          "full_size": size, "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
