"""Rebuild the run databases and record files that the analysis modules read, from the CSV exports in records/ and
submitted_version/ (standard library only, no GPU).

  python -m exp.common.restore_records [--records records] [--submitted submitted_version] [--root .] [--all-rows]
                                       [--force]

Writes, under --root, the files listed in records/index.csv (column restores_to): SQLite `runs` tables in the schema
of exp/common/writer.py, the JSONL row files of S3 and S5, and archive/<name>.db (schema of steer/common/db.py) from
submitted_version/<name>_runs.csv. Run the analysis modules of records/index.csv from --root afterwards; they write the
tables in results/. Columns that the exports leave out (host, git_rev, created_at and gens_json in runs; id and
created_at in archive) are NULL. Existing files are not overwritten unless --force is given.

--all-rows also restores the rows of records/S4/layers.csv and records/S4/pca_project_gpu.csv with
in_results_table = 0 (users that finished after the results/S4 tables were computed); without it the restored
databases hold exactly the rows behind those tables.

CSV conventions: in the database exports an empty cell is NULL. In the S3 and S5 exports (one row per JSON record) an
empty cell means the field is absent, "null" is None, "true"/"false" are booleans, lists or objects are JSON, and a
cell in double quotes is a JSON string (used for strings that would otherwise read as a number, e.g. "60").
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
from collections import OrderedDict

csv.field_size_limit(sys.maxsize)

ABSENT = object()
RUNS_EXTRA = ("row_id", "source_db", "in_results_table")


def dec(s):
    """Decode one cell of an S3/S5 export (see the module docstring)."""
    if s == "":
        return ABSENT
    if s == "null":
        return None
    if s == "true":
        return True
    if s == "false":
        return False
    if s[0] in '[{"':
        return json.loads(s)
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        r = csv.reader(fh)
        header = next(r)
        return header, [row for row in r]


def prepare(path, force):
    if os.path.exists(path):
        if not force:
            sys.exit(f"{path} exists; use --force to overwrite")
        for ext in ("", "-wal", "-shm", "-journal"):
            if os.path.exists(path + ext):
                os.remove(path + ext)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def insert_rows(con, cols, rows):
    types = {r[1]: (r[2] or "").upper() for r in con.execute("pragma table_info(runs)")}
    unknown = [c for c in cols if c not in types]
    if unknown:
        sys.exit(f"columns not in the schema: {unknown}")
    conv = []
    for c in cols:
        t = types[c]
        conv.append(int if t.startswith("INT") else float if t.startswith("REAL") else str)
    q = f"INSERT INTO runs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
    con.executemany(q, ([None if v == "" else f(v) for f, v in zip(conv, row)] for row in rows))


def restore_runs_db(csv_path, target, root, all_rows, force):
    from exp.common.writer import SCHEMA
    header, rows = read_csv(csv_path)
    idx = {c: i for i, c in enumerate(header)}
    if "in_results_table" in idx and not all_rows:
        rows = [r for r in rows if r[idx["in_results_table"]] == "1"]
    groups = OrderedDict()
    for r in rows:
        t = r[idx["source_db"]] if target == "(source_db)" else target
        groups.setdefault(t, []).append(r)
    keep = [c for c in header if c not in RUNS_EXTRA]
    out = []
    for t, rs in groups.items():
        path = os.path.join(root, t)
        prepare(path, force)
        con = sqlite3.connect(path)
        con.executescript(SCHEMA)
        insert_rows(con, ["id"] + keep, ([r[idx["row_id"]]] + [r[idx[c]] for c in keep] for r in rs))
        con.commit()
        con.close()
        out.append((t, len(rs)))
    return out


def write_jsonl(path, records, force):
    prepare(path, force)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


def records_of(header, rows, skip):
    """Yield (row, record) with the fields in column order; absent fields are left out."""
    for row in rows:
        rec = OrderedDict()
        for c, v in zip(header, row):
            if c in skip:
                continue
            x = dec(v)
            if x is not ABSENT:
                rec[c] = x
        yield row, rec


def restore_s3_rows(csv_path, root, force):
    header, rows = read_csv(csv_path)
    files = OrderedDict()
    for row, rec in records_of(header, rows, {"model_dir", "cell", "file", "line"}):
        d = dict(zip(header, row))
        files.setdefault(os.path.join("runs", "S3", d["model_dir"], d["cell"], d["file"]), []).append(rec)
    for t, recs in files.items():
        write_jsonl(os.path.join(root, t), recs, force)
    return [(t, len(r)) for t, r in files.items()]


def restore_s3_cfg(csv_path, root, force):
    header, rows = read_csv(csv_path)
    out = []
    for row, rec in records_of(header, rows, {"model_dir", "cell", "file"}):
        d = dict(zip(header, row))
        t = os.path.join("runs", "S3", d["model_dir"], d["cell"], d["file"])
        path = os.path.join(root, t)
        prepare(path, force)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1)
        out.append((t, 1))
    return out


def restore_s3_pool_labels(csv_path, root, force):
    header, rows = read_csv(csv_path)
    by = OrderedDict()
    for row in rows:
        d = dict(zip(header, row))
        e = by.setdefault(d["model_dir"], {"pool_label_counts": OrderedDict(), "global_majority": int(d["global_majority"])})
        e["pool_label_counts"][d["label"]] = int(d["count"])
    out = []
    for m, obj in by.items():
        t = os.path.join("runs", "S3", m, "pool_labels.json")
        path = os.path.join(root, t)
        prepare(path, force)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(obj, fh)
        out.append((t, 1))
    return out


def restore_s5(csv_path, family, root, force):
    header, rows = read_csv(csv_path)
    files = OrderedDict()
    for row, rec in records_of(header, rows, {"file", "line"}):
        files.setdefault(os.path.join("runs", "S5", family, dict(zip(header, row))["file"]), []).append(rec)
    for t, recs in files.items():
        write_jsonl(os.path.join(root, t), recs, force)
    return [(t, len(r)) for t, r in files.items()]


def restore_archive(submitted, root, force):
    from steer.common.db import _SCHEMA
    out = []
    for fn in sorted(os.listdir(submitted)):
        if not fn.endswith("_runs.csv"):
            continue
        t = os.path.join("archive", fn[: -len("_runs.csv")] + ".db")
        path = os.path.join(root, t)
        prepare(path, force)
        header, rows = read_csv(os.path.join(submitted, fn))
        con = sqlite3.connect(path)
        con.executescript(_SCHEMA)
        insert_rows(con, header, rows)
        con.commit()
        con.close()
        out.append((t, len(rows)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--records", default="records")
    ap.add_argument("--submitted", default="submitted_version")
    ap.add_argument("--root", default=".")
    ap.add_argument("--all-rows", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    _, index = read_csv(os.path.join(a.records, "index.csv"))
    done = []
    for rec, kind, target, *_ in index:
        p = os.path.join(a.records, rec)
        if kind == "runs_db":
            done += restore_runs_db(p, target, a.root, a.all_rows, a.force)
        elif kind == "s3_rows":
            done += restore_s3_rows(p, a.root, a.force)
        elif kind == "s3_cfg":
            done += restore_s3_cfg(p, a.root, a.force)
        elif kind == "s3_pool_labels":
            done += restore_s3_pool_labels(p, a.root, a.force)
        elif kind.startswith("s5_"):
            done += restore_s5(p, kind[3:], a.root, a.force)
    if os.path.isdir(a.submitted):
        done += restore_archive(a.submitted, a.root, a.force)
    os.makedirs(os.path.join(a.root, "runs", "GAP", "analysis"), exist_ok=True)  # exp/GAP/s4_summarize.py and pooled_retest.py write here
    n_files = len(done)
    n_rows = sum(n for _, n in done)
    print(f"restored {n_files} files ({n_rows} rows or records) under {os.path.abspath(a.root)}")


if __name__ == "__main__":
    main()
