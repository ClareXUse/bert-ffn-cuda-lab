import tempfile
import unittest
from pathlib import Path

from agent.corpus import digest, expand_section, passages, update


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
