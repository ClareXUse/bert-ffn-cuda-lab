import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.eval_freeze import hash_bytes
from agent.evaluation_results import FILE, result_manifest
from agent.review_evaluation import ReviewSheet, report


class AttachedReviewTests(unittest.TestCase):
    def test_review_summary_counts_unreviewed_cells_and_disagreement_without_private_fields(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            run = json.dumps({"split": "holdout", "arms": ["rag", "agent"], "bundle": {"count": 2},
                              "result_manifest_required": True}).encode()
            summary = b'{"arms":{}}'
            (path / "run.json").write_bytes(run)
            (path / "summary.json").write_bytes(summary)
            cells = {}
            for case in ("first-private", "second-private"):
                for arm in ("rag", "agent"):
                    cell = json.dumps({"case_id": case, "arm": arm, "score": {"deterministic_gate": True}}).encode()
                    (path / f"{case}.{arm}.json").write_bytes(cell)
                    cells[(case, arm)] = hash_bytes(cell)

            grade = {"case_id": "first-private", "arm": "agent", "cell_sha256": cells[("first-private", "agent")],
                     "citations_support": True, "attribution": "not_applicable", "completeness": True,
                     "note": "This is a private review note"}
            def sheet(reviewer, origin, grade):
                return ReviewSheet(run_sha256=hash_bytes(run), reviewer=reviewer, origin=origin, grades=[grade])

            one = sheet("first-reviewer", "independent_human", grade)
            with self.assertRaisesRegex(ValueError, "complete result manifest"):
                report(path, [one])
            (path / FILE).write_text(json.dumps(result_manifest(run, summary, cells)), encoding="utf-8")
            two = sheet("another-reviewer", "independent_human", {**grade, "completeness": False})
            ai = sheet("model", "model", grade)
            value = report(path, [one, two, ai], summary_only=True)
            self.assertFalse(value["independent_coverage_complete"])
            self.assertEqual(value["independent_coverage"]["agent"]["disputed_cells"], 1)
            self.assertEqual(value["independent_coverage"]["agent"]["unreviewed_cells"], 1)
            self.assertEqual(value["independent_coverage"]["rag"]["unreviewed_cells"], 2)
            self.assertNotIn("reviews", value)
            rendered = json.dumps(value)
            for secret in ("first-private", "second-private", "private review note", "first-reviewer"):
                self.assertNotIn(secret, rendered)

            all_reviewed = ReviewSheet(run_sha256=hash_bytes(run), reviewer="another-fixture-reviewer",
                                       origin="independent_human", grades=[
                {**grade, "case_id": case, "arm": arm, "cell_sha256": digest}
                for (case, arm), digest in cells.items()
            ])
            complete = report(path, [all_reviewed], summary_only=True)
            self.assertTrue(complete["independent_coverage_complete"])
            self.assertEqual(complete["independent_coverage"]["rag"]["all_received_grades_pass"],
                             {"passed": 2, "total": 2})

            # Integrity applies to every cell, including one no reviewer has graded.
            (path / "second-private.rag.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs from the published result manifest"):
                report(path, [one])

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
