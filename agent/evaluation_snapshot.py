"""Canonical SQLite evidence records for a rebuilt evaluation workspace."""

from contextlib import closing
import json
import sqlite3


def records(db, sql, json_column, ignored_key=None):
    rows = []
    for row in db.execute(sql):
        cells = list(row)
        value = json.loads(cells[json_column])
        if ignored_key is not None:
            value.pop(ignored_key, None)
        cells[json_column] = value
        rows.append(cells)
    return rows


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def portable_indexes(catalog, corpus):
    """Keep logical content and retrieval order while discarding SQLite layout and build time."""
    with closing(sqlite3.connect(catalog.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        registry = {
            "artifacts": records(db, "SELECT id,payload FROM artifacts ORDER BY id", 1),
            "runs": records(db, "SELECT id,payload FROM runs ORDER BY id", 1),
            # Preserve the iteration order used by the code index query.
            "code_chunks": records(db, "SELECT id,source_commit,payload FROM code_chunks ORDER BY rowid", 2),
        }
    with closing(sqlite3.connect(corpus.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        documents = {
            "documents": records(db, "SELECT id,source,metadata,active FROM documents ORDER BY id", 2,
                                 "fetched_or_indexed_utc"),
            # expand_section selects nearest chunks by rowid, including gaps in that sequence.
            "chunks": db.execute("SELECT rowid,id,document,anchor,section,body FROM chunks ORDER BY rowid").fetchall(),
        }
    return encode(registry), encode(documents)
