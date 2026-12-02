from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from agent.evaluation_snapshot import portable_indexes


def build(root, stamp, reverse):
    root.mkdir()
    catalog, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    with closing(sqlite3.connect(catalog)) as db, db:
        db.executescript("""
            CREATE TABLE artifacts(id TEXT PRIMARY KEY, payload TEXT);
            CREATE TABLE runs(id TEXT PRIMARY KEY, payload TEXT);
            CREATE TABLE code_chunks(id TEXT PRIMARY KEY, source_commit TEXT, payload TEXT);
        """)
        items = [("a", '{"file":"a"}'), ("b", '{"file":"b"}')]
        db.executemany("INSERT INTO artifacts VALUES (?,?)", list(reversed(items)) if reverse else items)
        db.execute("INSERT INTO runs VALUES ('run',?)", (json.dumps({"files": dict(items if reverse else reversed(items))}),))
        db.execute("INSERT INTO code_chunks VALUES ('code','commit','{"line":1}')")
    with closing(sqlite3.connect(corpus)) as db, db:
        db.executescript("""
            CREATE TABLE documents(id TEXT PRIMARY KEY, source TEXT, metadata TEXT, active INTEGER);
            CREATE TABLE chunks(id TEXT PRIMARY KEY, document TEXT, anchor TEXT, section TEXT, body TEXT);
        """)
        doc = json.dumps({"version": "2.7", "fetched_or_indexed_utc": stamp})
        db.execute("INSERT INTO documents VALUES ('doc','official',?,1)", (doc,))
        db.execute("INSERT INTO chunks VALUES ('part','doc','anchor','section','original text')")
    return catalog, corpus


class EvaluationSnapshotTests(unittest.TestCase):
    def test_canonicalizes_physical_insert_order_and_provenance_timestamp(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            left = build(root / "left", "earlier", False)
            right = build(root / "right", "later", True)
            self.assertNotEqual(left[0].read_bytes(), right[0].read_bytes())
            self.assertNotEqual(left[1].read_bytes(), right[1].read_bytes())
            self.assertEqual(portable_indexes(*left), portable_indexes(*right))

    def test_keeps_document_text_and_neighbor_identity(self):
        with TemporaryDirectory() as path:
            catalog, corpus = build(Path(path) / "fixture", "stamp", False)
            first = portable_indexes(catalog, corpus)
            with closing(sqlite3.connect(corpus)) as db, db:
                db.execute("UPDATE chunks SET body='new text'")
            self.assertNotEqual(first, portable_indexes(catalog, corpus))
            with closing(sqlite3.connect(corpus)) as db, db:
                db.execute("UPDATE chunks SET body='original text',rowid=7")
            self.assertNotEqual(first, portable_indexes(catalog, corpus))
