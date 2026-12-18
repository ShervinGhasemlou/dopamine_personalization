"""Per-user result writer (shared code).

SQLite, WAL mode (many sharded processes can write one DB). Schema = the archive `runs` table (steer/common/db.py) plus:
  stream, variant      who wrote the row and which experimental variant (e.g. 'matched', 'deranged', 'lr=1e-3')
  task, scorer         task name; scorer set used ('v1+v2+v2f' for synthetic, 'rating' for Amazon, ...)
  overall_acc          v1 style accuracy (the paper metric; in the archive it only lives in metrics_json)
  overall_acc_v2, format_acc_v2, casing_acc_v2, overall_acc_v2f
  oracle_acc_v1, oracle_acc_v2   reference targets of the same prompts scored with v1 / v2
  oracle_reach_v1, oracle_reach_v2  the same targets cut to max_new_tokens (64) tokens of the model's tokenizer: the
                                  ceiling a perfect model can reach under the generation protocol
  axis_v1_json, axis_v2_json     per-axis accuracies
  gens_json            the generated texts (so any scorer can be re-applied later without regenerating)
  host, git_rev, created_at
Unique key: (stream, variant, method, model, user_id, seed, hp_hash); re-writing a key updates the row.

Usage:
  w = ResultWriter("runs/S1/results.db", stream="S1")
  w.write(method="steer_ttl", model="smollm2-360m", user_id=3, seed=0, hp={...}, metrics={...}, variant="matched",
          task="format", gen=<dict returned by exp.common.gen.evaluate_generation_v2>)
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sqlite3
import subprocess
import time
from typing import Any, Dict, List, Optional

ARCHIVE_PROMOTED = ["eval_ce", "format_acc", "verbosity_match", "style_match", "win_vs_base", "win_vs_prompt",
                    "kl_drift", "generic_ce", "generic_ce_delta", "trainable_params", "optimizer_bytes",
                    "peak_mem_bytes", "adapt_seconds", "tok_per_s_before", "tok_per_s_after"]
EXTRA = ["overall_acc", "overall_acc_v2", "format_acc_v2", "casing_acc_v2", "overall_acc_v2f", "oracle_acc_v1",
         "oracle_acc_v2", "oracle_reach_v1", "oracle_reach_v2", "axis_v1_json", "axis_v2_json", "gens_json"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    stream TEXT NOT NULL,
    variant TEXT NOT NULL DEFAULT '',
    method TEXT NOT NULL,
    model TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    hp_hash TEXT NOT NULL,
    hp_json TEXT NOT NULL,
    task TEXT,
    scorer TEXT,
    eval_ce REAL, format_acc REAL, verbosity_match REAL, style_match REAL, win_vs_base REAL, win_vs_prompt REAL,
    kl_drift REAL, generic_ce REAL, generic_ce_delta REAL,
    trainable_params INTEGER, optimizer_bytes INTEGER, peak_mem_bytes INTEGER, adapt_seconds REAL,
    tok_per_s_before REAL, tok_per_s_after REAL,
    overall_acc REAL, overall_acc_v2 REAL, format_acc_v2 REAL, casing_acc_v2 REAL, overall_acc_v2f REAL,
    oracle_acc_v1 REAL, oracle_acc_v2 REAL, oracle_reach_v1 REAL, oracle_reach_v2 REAL,
    axis_v1_json TEXT, axis_v2_json TEXT, gens_json TEXT,
    metrics_json TEXT,
    host TEXT, git_rev TEXT, created_at REAL,
    UNIQUE(stream, variant, method, model, user_id, seed, hp_hash)
);
CREATE INDEX IF NOT EXISTS idx_runs_mm ON runs(method, model, seed);
CREATE INDEX IF NOT EXISTS idx_runs_user ON runs(user_id);
"""


def hp_hash(hp: Dict[str, Any]) -> str:
    """Same hash as steer/common/db.py, so rows join with the archive on hp_hash."""
    return hashlib.sha1(json.dumps(hp, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _git_rev() -> str:
    for p in (os.environ.get("DOPA_ROOT", "."), os.getcwd()):
        f = os.path.join(p, "GIT_REV")
        if os.path.exists(f):
            return open(f).read().strip()
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:  # noqa: BLE001
        return ""


class ResultWriter:
    def __init__(self, path: str, stream: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.stream = stream
        self.conn = sqlite3.connect(path, timeout=120.0)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.executescript(SCHEMA)
        self.host = socket.gethostname()
        self.git_rev = _git_rev()

    def write(self, method: str, model: str, user_id: int, seed: int, hp: Dict[str, Any], metrics: Dict[str, Any],
              variant: str = "", task: Optional[str] = None, scorer: Optional[str] = None,
              gen: Optional[Dict] = None) -> None:
        m = dict(metrics)
        row: Dict[str, Any] = {k: m.get(k) for k in ARCHIVE_PROMOTED}
        row["overall_acc"] = m.get("overall_acc")
        if gen is not None and "v2" in gen:  # synthetic: output of gen.evaluate_generation_v2 / the capture wrapper
            row["overall_acc"] = gen.get("overall_acc", row["overall_acc"])
            v2, v2f, orc = gen.get("v2") or {}, gen.get("v2f") or {}, gen.get("oracle") or {}
            row["overall_acc_v2"] = v2.get("overall_acc")
            row["format_acc_v2"] = v2.get("format_acc")
            row["casing_acc_v2"] = (v2.get("axis_acc") or {}).get("casing")
            row["overall_acc_v2f"] = v2f.get("overall_acc")
            row["oracle_acc_v1"] = (orc.get("v1") or {}).get("overall_acc")
            row["oracle_acc_v2"] = (orc.get("v2") or {}).get("overall_acc")
            reach = gen.get("oracle_reach") or {}
            row["oracle_reach_v1"] = (reach.get("v1") or {}).get("overall_acc")
            row["oracle_reach_v2"] = (reach.get("v2") or {}).get("overall_acc")
            row["axis_v1_json"] = json.dumps(gen.get("axis_acc"))
            row["axis_v2_json"] = json.dumps(v2.get("axis_acc"))
            row["gens_json"] = json.dumps(gen.get("texts"))
            scorer = scorer or "v1+v2+v2f"
            m.setdefault("v2", {k: v2.get(k) for k in ("overall_acc", "format_acc", "axis_acc")})
            m.setdefault("v2f", {k: v2f.get(k) for k in ("overall_acc", "format_acc", "axis_acc")})
            if "batched" in gen:
                m.setdefault("batched_check", gen["batched"])
        elif gen is not None:  # e.g. Amazon rating: raw generations (+ anything else) only
            row["gens_json"] = json.dumps(gen.get("texts"))
            for k, v in gen.items():
                if k != "texts":
                    m.setdefault(k, v)
        cols = ["stream", "variant", "method", "model", "user_id", "seed", "hp_hash", "hp_json", "task", "scorer"]
        vals: List[Any] = [self.stream, variant, method, model, int(user_id), int(seed), hp_hash(hp),
                           json.dumps(hp, default=str), task, scorer]
        for k in ARCHIVE_PROMOTED + EXTRA:
            cols.append(k)
            vals.append(row.get(k))
        cols += ["metrics_json", "host", "git_rev", "created_at"]
        vals += [json.dumps(m, default=str), self.host, self.git_rev, time.time()]
        key = ("stream", "variant", "method", "model", "user_id", "seed", "hp_hash")
        sql = (f"INSERT INTO runs ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)}) "
               f"ON CONFLICT({','.join(key)}) DO UPDATE SET "
               + ",".join(f"{c}=excluded.{c}" for c in cols if c not in key))
        for attempt in range(20):
            try:
                self.conn.execute(sql, vals)
                self.conn.commit()
                return
            except sqlite3.OperationalError as e:
                if "locked" in str(e).lower() and attempt < 19:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise

    def close(self) -> None:
        self.conn.close()


def open_archive(name: str, root: Optional[str] = None) -> sqlite3.Connection:
    """Read-only connection to an archive DB (archive/<name>.db). immutable=1 is required: the files are read-only
    WAL databases, and a normal open tries to write the -shm file."""
    root = root or os.path.join(os.environ.get("DOPA_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))), "archive")
    return sqlite3.connect(f"file:{os.path.join(root, name + '.db')}?immutable=1", uri=True)
