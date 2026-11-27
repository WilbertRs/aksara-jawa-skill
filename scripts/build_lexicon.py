#!/usr/bin/env python3
"""Kompilasi kamus fonetik TSV/JSONL menjadi SQLite (idempoten).

Contoh:
    python scripts/build_lexicon.py
    python scripts/build_lexicon.py --extra data/kaikki.tsv --db /tmp/jv.sqlite
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TSV = ROOT / "data" / "seed_lexicon.tsv"
DEFAULT_DB = ROOT / "data" / "jv_lexicon.sqlite"

COLUMNS = ("surface", "phonetic", "lang", "gloss", "priority")

SCHEMA = """
CREATE TABLE lexicon (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    surface TEXT NOT NULL,
    phonetic TEXT NOT NULL,
    lang TEXT NOT NULL DEFAULT '',
    gloss TEXT NOT NULL DEFAULT '',
    priority INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_lexicon_surface ON lexicon(surface);
PRAGMA user_version = 1;
"""


def _clean_row(raw: dict) -> dict | None:
    surface = str(raw.get("surface", "")).strip().lower()
    phonetic = str(raw.get("phonetic", "")).strip()
    if not surface or not phonetic:
        return None
    try:
        priority = int(raw.get("priority", 0) or 0)
    except (TypeError, ValueError):
        priority = 0
    return {
        "surface": surface,
        "phonetic": phonetic,
        "lang": str(raw.get("lang", "")).strip(),
        "gloss": str(raw.get("gloss", "")).strip(),
        "priority": priority,
    }


def read_tsv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for line_no, cells in enumerate(reader, start=1):
            if not cells or not "".join(cells).strip():
                continue
            if cells[0].lstrip().startswith("#"):
                continue
            if [c.strip().lower() for c in cells[:5]] == list(COLUMNS):
                continue  # header
            if len(cells) != 5:
                raise ValueError(
                    "%s:%d: kolom %d, seharusnya 5 (surface, phonetic, lang, gloss, priority)"
                    % (path, line_no, len(cells))
                )
            row = _clean_row(dict(zip(COLUMNS, cells)))
            if row:
                rows.append(row)
    return rows


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("%s:%d: JSON tidak valid: %s" % (path, line_no, exc))
            row = _clean_row(payload)
            if row:
                rows.append(row)
    return rows


def read_source(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError("sumber lexicon tidak ditemukan: %s" % path)
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    return read_tsv(path)


def dedupe(rows: list[dict]) -> list[dict]:
    """Buang duplikat persis; homograf (phonetic berbeda) tetap dipertahankan."""
    merged: dict[tuple[str, str, str, str], dict] = {}
    for row in rows:
        key = (row["surface"], row["phonetic"], row["lang"], row["gloss"])
        current = merged.get(key)
        if current is None or row["priority"] > current["priority"]:
            merged[key] = row
    return list(merged.values())


def build_database(rows: list[dict], db_path: Path) -> dict:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".lexicon-", suffix=".sqlite", dir=db_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        connection = sqlite3.connect(tmp_path)
        try:
            connection.executescript(SCHEMA)
            connection.executemany(
                "INSERT INTO lexicon (surface, phonetic, lang, gloss, priority) "
                "VALUES (:surface, :phonetic, :lang, :gloss, :priority)",
                rows,
            )
            connection.commit()
        finally:
            connection.close()
        os.replace(tmp_path, db_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    connection = sqlite3.connect(str(db_path))
    try:
        entries = connection.execute("SELECT COUNT(*) FROM lexicon").fetchone()[0]
        homographs = connection.execute(
            "SELECT COUNT(*) FROM ("
            " SELECT surface FROM lexicon GROUP BY surface"
            " HAVING COUNT(DISTINCT phonetic) > 1)"
        ).fetchone()[0]
    finally:
        connection.close()
    return {"db": str(db_path), "entries": entries, "homographs": homographs}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bangun data/jv_lexicon.sqlite dari korpus TSV/JSONL."
    )
    parser.add_argument(
        "--tsv",
        action="append",
        dest="tsv",
        metavar="PATH",
        help="sumber TSV utama (boleh berulang; default data/seed_lexicon.tsv)",
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="PATH",
        help="sumber tambahan .tsv atau .jsonl (boleh berulang)",
    )
    parser.add_argument("--db", default=str(DEFAULT_DB), metavar="PATH")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    sources = [Path(p) for p in (args.tsv or [str(DEFAULT_TSV)])]
    sources += [Path(p) for p in args.extra]

    rows: list[dict] = []
    for source in sources:
        rows.extend(read_source(source))

    unique = dedupe(rows)
    if not unique:
        print("tidak ada entri untuk dibangun", file=sys.stderr)
        return 1

    summary = build_database(unique, Path(args.db))
    if not args.quiet:
        print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
