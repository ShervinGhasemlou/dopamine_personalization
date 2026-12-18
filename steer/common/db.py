"""SQLite results store. WAL mode so sharded GPU processes can write concurrently.

A single table of runs keyed by
(method, model, user_id, seed, hyperparams_hash), metrics stored as JSON plus a
few promoted columns for easy querying.
"""

import hashlib
import json
import sqlite3
import time
from typing import Any, Dict, List, Optional

from steer.common.config import DB_PATH, ensure_dirs

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    method TEXT NOT NULL,
    model TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    hp_hash TEXT NOT NULL,
    hp_json TEXT NOT NULL,
    -- promoted quality metrics
    eval_ce REAL,
    format_acc REAL,
    verbosity_match REAL,
    style_match REAL,
    win_vs_base REAL,
    win_vs_prompt REAL,
    -- regression / safety
    kl_drift REAL,
    generic_ce REAL,
    generic_ce_delta REAL,
    -- cost ledger
    trainable_params INTEGER,
    optimizer_bytes INTEGER,
    peak_mem_bytes INTEGER,
    adapt_seconds REAL,
    tok_per_s_before REAL,
    tok_per_s_after REAL,
    -- everything else
    metrics_json TEXT,
    created_at REAL,
    UNIQUE(method, model, user_id, seed, hp_hash)
);
CREATE INDEX IF NOT EXISTS idx_runs_method ON runs(method);
CREATE INDEX IF NOT EXISTS idx_runs_user ON runs(user_id);
"""

_PROMOTED = [
    "eval_ce",
    "format_acc",
    "verbosity_match",
    "style_match",
    "win_vs_base",
    "win_vs_prompt",
    "kl_drift",
    "generic_ce",
    "generic_ce_delta",
    "trainable_params",
    "optimizer_bytes",
    "peak_mem_bytes",
    "adapt_seconds",
    "tok_per_s_before",
    "tok_per_s_after",
]


def hp_hash(hp: Dict[str, Any]) -> str:
    blob = json.dumps(hp, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def connect(path: str = DB_PATH) -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(path, timeout=60.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.executescript(_SCHEMA)
    return conn


def upsert_run(
    conn: sqlite3.Connection,
    method: str,
    model: str,
    user_id: int,
    seed: int,
    hp: Dict[str, Any],
    metrics: Dict[str, Any],
) -> None:
    h = hp_hash(hp)
    cols = ["method", "model", "user_id", "seed", "hp_hash", "hp_json"]
    vals: List[Any] = [method, model, user_id, seed, h, json.dumps(hp, default=str)]
    for k in _PROMOTED:
        cols.append(k)
        vals.append(metrics.get(k))
    cols.append("metrics_json")
    vals.append(json.dumps(metrics, default=str))
    cols.append("created_at")
    vals.append(time.time())

    placeholders = ",".join("?" for _ in cols)
    updates = ",".join(
        f"{c}=excluded.{c}"
        for c in cols
        if c not in ("method", "model", "user_id", "seed", "hp_hash")
    )
    sql = (
        f"INSERT INTO runs ({','.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT(method, model, user_id, seed, hp_hash) DO UPDATE SET {updates}"
    )
    for attempt in range(8):
        try:
            conn.execute(sql, vals)
            conn.commit()
            return
        except sqlite3.OperationalError as e:
            if "locked" in str(e).lower() and attempt < 7:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise


def fetch_all(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    cur = conn.execute("SELECT * FROM runs")
    names = [d[0] for d in cur.description]
    return [dict(zip(names, row)) for row in cur.fetchall()]


def count_runs(conn: sqlite3.Connection, method: Optional[str] = None) -> int:
    if method is None:
        return conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    return conn.execute(
        "SELECT COUNT(*) FROM runs WHERE method=?", (method,)
    ).fetchone()[0]
