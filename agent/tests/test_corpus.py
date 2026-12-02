import tempfile
import unittest
from pathlib import Path

from agent.corpus import article_digest, digest, expand_section, passages, update
from agent.evidence import EvidenceError


class CorpusTests(unittest.TestCase):
    def test_revisions_deletions_and_historical_sections(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            spec = {"id": "cuda", "title": "CUDA semantics", "kind": "official_docs",
                    "version": "2.7", "url": "https://docs.pytorch.org/docs/2.7/notes/cuda.html"}
            path = root / (digest(spec["url"].encode()) + ".html")
            db = root / "docs.sqlite"
            page = '<article id="pytorch-article"><h2>CUDA<a class="headerlink" href="#cuda">¶</a></h2><p>{}</p></article>'
            path.write_text(page.format("First"), encoding="utf-8")
            self.assertEqual(update(db, root, root, [spec], offline=True)["changes"]["added"], 1)
            self.assertEqual(update(db, root, root, [spec], offline=True)["changes"]["unchanged"], 1)
            original = list(passages(db, version="2.7", kind="official_docs"))[0]
            self.assertTrue(original["url"].endswith("#cuda"))
            self.assertEqual(list(passages(db, version="2.5")), [])
            path.write_text(page.format("Second"), encoding="utf-8")
            result = update(db, root, root, [spec], offline=True)
            self.assertEqual(result["changes"], {"added": 1, "unchanged": 0, "retired": 1})
            self.assertEqual(len({doc["revision_id"] for doc in result["documents"]}), 2)
            self.assertIn("Second", list(passages(db))[0]["body"])
            self.assertIn("First", expand_section(db, original["id"])[0]["body"])
            self.assertEqual(update(db, root, root, [], offline=True)["changes"]["retired"], 1)
            self.assertEqual(list(passages(db)), [])

    def test_pinned_article_accepts_changed_html_wrapper_and_rejects_changed_body(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            spec = {"id": "cuda", "title": "CUDA semantics", "kind": "official_docs",
                    "version": "2.7", "url": "https://docs.pytorch.org/docs/2.7/notes/cuda.html"}
            path = root / (digest(spec["url"].encode()) + ".html")
            page = b'<article id="pytorch-article"><p>Original</p></article>'
            path.write_bytes(page)
            original = update(root / "original.sqlite", root, root, [spec], offline=True)["documents"][0]
            pins = {"cuda": {key: original[key] for key in ("url", "version", "revision_id", "source_digest")}}
            pins["cuda"]["article_sha256"] = article_digest([("", "", "Original")])
            wrapped = b"<html><nav>New navigation</nav>" + page + b"</html>"
            path.write_bytes(wrapped)
            rebuilt = root / "rebuilt.sqlite"
            observed = update(rebuilt, root, root, [spec], offline=True, pinned_articles=pins)["documents"][0]
            self.assertEqual(observed["revision_id"], original["revision_id"])
            self.assertEqual(observed["source_digest"], digest(page))
            self.assertEqual(observed["observed_source_digest"], digest(wrapped))
            path.write_bytes(wrapped.replace(b"Original", b"Updated"))
            with self.assertRaisesRegex(EvidenceError, "Registered article differs"):
                update(rebuilt, root, root, [spec], offline=True, pinned_articles=pins)
            self.assertIn("Original", next(passages(rebuilt))["body"])
