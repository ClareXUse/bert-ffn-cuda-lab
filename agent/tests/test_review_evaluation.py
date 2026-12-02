from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.eval_freeze import hash_bytes
from agent.review_evaluation import ReviewSheet, report


class AttachedReviewTests(unittest.TestCase):
    def test_review_is_bound_to_cell_bytes_and_keeps_origins_separate(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            run = b'{"split":"holdout","arms":["agent"]}'
            cell = b'{"case_id":"c","arm":"agent","score":{"deterministic_gate":true}}'
            (path / "run.json").write_bytes(run)
            result = path / "c.agent.json"
            result.write_bytes(cell)
            grade = {"case_id": "c", "arm": "agent", "cell_sha256": hash_bytes(cell),
                     "citations_support": True, "attribution": "pass", "completeness": True, "note": "Scope verified"}
            base = {"run_sha256": hash_bytes(run), "reviewer": "reviewer", "grades": [grade]}
            independent = ReviewSheet(**base, origin="independent_human")
            ai = ReviewSheet(**base, origin="model")
            output = report(path, [independent, ai])
            self.assertEqual(set(output["results"]), {"independent_human", "model"})
            self.assertEqual(output["results"]["independent_human"]["agent"]["complete_with_evidence"],
                             {"passed": 1, "total": 1})
            result.write_bytes(cell + b"\n")
            with self.assertRaisesRegex(ValueError, "content has changed"):
                report(path, [independent])
