from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent.evaluation_snapshot import portable_indexes
from agent.evidence import EvidenceError
from agent.snapshot_artifacts import DIR_FD_SUPPORTED, SnapshotArtifactReader
from agent.tasks import artifact_fingerprint, source_snapshot


def build(root, stamp, reverse):
    root.mkdir()
    catalog, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    with closing(sqlite3.connect(catalog)) as db, db:
        db.executescript("""
            CREATE TABLE artifacts(id TEXT PRIMARY KEY, payload TEXT);
            CREATE TABLE runs(id TEXT PRIMARY KEY, payload TEXT);
            CREATE TABLE code_chunks(id TEXT PRIMARY KEY, source_commit TEXT, payload TEXT);
        """)
        items = []
        for name in ("a", "b"):
            raw = f"{name} content".encode()
            (root / name).write_bytes(raw)
            data = {"id": name, "file": name, "bytes": len(raw), "sha256": sha256(raw).hexdigest(),
                    "url": f"https://example.test/{name}"}
            items.append((name, json.dumps(data)))
        db.executemany("INSERT INTO artifacts VALUES (?,?)", list(reversed(items)) if reverse else items)
        db.execute("INSERT INTO runs VALUES ('run',?)", (json.dumps({"files": dict(items if reverse else reversed(items))}),))
        db.execute("INSERT INTO code_chunks VALUES ('code','commit',?)", (json.dumps({"line": 1}),))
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
    @unittest.skipUnless(DIR_FD_SUPPORTED, "requires POSIX directory handles and symbolic links")
    def test_anchored_snapshot_matches_path_reader_and_rejects_external_links(self):
        with TemporaryDirectory() as path:
            base = Path(path)
            root = base / "fixture"
            catalog, corpus = build(root, "stamp", False)
            nested = root / "nested"
            nested.mkdir()
            (root / "a").rename(nested / "a")
            (root / "b").rename(nested / "b")
            (root / "alias").symlink_to(nested, target_is_directory=True)
            (root / "single").symlink_to(nested / "b")
            with closing(sqlite3.connect(catalog)) as db, db:
                for ident, name in (("a", "alias/a"), ("b", "single")):
                    data = json.loads(db.execute("SELECT payload FROM artifacts WHERE id=?", (ident,)).fetchone()[0])
                    db.execute("UPDATE artifacts SET payload=? WHERE id=?", (json.dumps(data | {"file": name}), ident))
            for portable in (False, True):
                expected = source_snapshot(root, catalog, corpus, portable=portable)
                with patch("agent.snapshot_artifacts.DIR_FD_SUPPORTED", False):
                    self.assertEqual(source_snapshot(root, catalog, corpus, portable=portable), expected)

            outside = base / "other"
            outside.mkdir()
            (outside / "a").write_bytes(b"a content")
            (root / "alias").unlink()
            (root / "alias").symlink_to(outside, target_is_directory=True)
            for portable in (False, True):
                with self.assertRaises(EvidenceError) as error:
                    source_snapshot(root, catalog, corpus, portable=portable)
                self.assertEqual(error.exception.code, "path_outside_root")

    @unittest.skipUnless(DIR_FD_SUPPORTED, "requires POSIX directory handles")
    def test_snapshot_rejects_replaced_parent_even_if_opened_directory_survives(self):
        with TemporaryDirectory() as path:
            root = Path(path).resolve()
            directory = root / "nested"
            directory.mkdir()
            (directory / "a").write_bytes(b"same content")
            with closing(SnapshotArtifactReader(root)) as reader:
                artifact_fingerprint(Path("nested/a"), opener=reader.open)
                directory.rename(root / "former")
                directory.mkdir()
                (directory / "a").write_bytes(b"same content")
                with self.assertRaisesRegex(EvidenceError, "directory changed"):
                    reader.finish()

    def test_shared_artifact_is_read_once_per_invocation_and_hashed_again_after_an_edit(self):
        with TemporaryDirectory() as path:
            root = Path(path) / "fixture"
            catalog, corpus = build(root, "stamp", False)
            with closing(sqlite3.connect(catalog)) as db, db:
                raw = db.execute("SELECT payload FROM artifacts WHERE id='a'").fetchone()[0]
                db.execute("INSERT INTO artifacts VALUES ('x',?)", (json.dumps(json.loads(raw) | {"id": "x"}),))
            with patch("agent.tasks.artifact_fingerprint", wraps=artifact_fingerprint) as hashed:
                before = source_snapshot(root, catalog, corpus)
                source_snapshot(root, catalog, corpus, portable=True)
                self.assertEqual([call.args[0].name for call in hashed.call_args_list], ["a", "b", "a", "b"])
            artifact = root / "a"
            stat = artifact.stat()
            artifact.write_bytes(b"x content")
            os.utime(artifact, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.assertEqual((artifact.stat().st_size, artifact.stat().st_mtime_ns), (stat.st_size, stat.st_mtime_ns))
            self.assertNotEqual(source_snapshot(root, catalog, corpus), before)
            with self.assertRaisesRegex(EvidenceError, "hash or size"):
                source_snapshot(root, catalog, corpus, portable=True)

    def test_portable_snapshot_checks_each_shared_reference_against_its_own_pin(self):
        with TemporaryDirectory() as path:
            root = Path(path) / "fixture"
            catalog, corpus = build(root, "stamp", False)
            with closing(sqlite3.connect(catalog)) as db, db:
                raw = db.execute("SELECT payload FROM artifacts WHERE id='a'").fetchone()[0]
                db.execute("INSERT INTO artifacts VALUES ('x',?)",
                           (json.dumps(json.loads(raw) | {"id": "x", "sha256": "0" * 64}),))
            with patch("agent.tasks.artifact_fingerprint", wraps=artifact_fingerprint) as hashed:
                with self.assertRaisesRegex(EvidenceError, "hash or size differs: x"):
                    source_snapshot(root, catalog, corpus, portable=True)
                self.assertEqual(hashed.call_count, 2)

    def test_download_hash_drift_is_ignored_only_for_pinned_articles(self):
        with TemporaryDirectory() as path:
            catalog, corpus = build(Path(path) / "fixture", "stamp", False)
            pinned = {"kind": "official_docs", "source_digest": "a" * 64, "article_sha256": "b" * 64}

            def set_metadata(value):
                with closing(sqlite3.connect(corpus)) as db, db:
                    db.execute("UPDATE documents SET metadata=?", (json.dumps(value),))

            set_metadata({**pinned, "observed_source_digest": "c" * 64})
            original = portable_indexes(catalog, corpus)
            set_metadata({**pinned, "observed_source_digest": "d" * 64})
            self.assertEqual(original, portable_indexes(catalog, corpus))
            set_metadata({**pinned, "article_sha256": "e" * 64, "observed_source_digest": "d" * 64})
            self.assertNotEqual(original, portable_indexes(catalog, corpus))
            set_metadata({"kind": "official_docs", "observed_source_digest": "c" * 64})
            unpinned = portable_indexes(catalog, corpus)
            set_metadata({"kind": "official_docs", "observed_source_digest": "d" * 64})
            self.assertNotEqual(unpinned, portable_indexes(catalog, corpus))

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

    def test_portable_snapshot_checks_artifact_bytes_and_keeps_strict_guard_available(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            left, right = root / "left", root / "right"
            a = build(left, "old timestamp", False)
            b = build(right, "new timestamp", True)
            self.assertNotEqual(source_snapshot(left, *a), source_snapshot(right, *b))
            self.assertEqual(source_snapshot(left, *a, portable=True), source_snapshot(right, *b, portable=True))
            (right / "a").write_bytes(b"a changed")
            with self.assertRaisesRegex(EvidenceError, "hash or size"):
                source_snapshot(right, *b, portable=True)
