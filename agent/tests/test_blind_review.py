import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.blind_review import attach, export, json_bytes, review_page
from agent.eval_freeze import hash_bytes
from agent.evaluation_results import FILE, result_manifest
from agent.review_evaluation import report
from agent.runtime_tools import ToolResult


class BlindReviewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rubric = b"Evaluate only evidence.\n"
        self.freeze = json_bytes({"rubric_sha256": hash_bytes(self.rubric)})
        self.run = self.root / "run"
        self.run.mkdir()
        run = json_bytes({"split": "holdout", "arms": ["hidden-arm-a", "hidden-arm-b"], "bundle": {"count": 1},
                          "freeze_sha256": hash_bytes(self.freeze), "result_manifest_required": True})
        summary = b'{"arms":{}}'
        (self.run / "run.json").write_bytes(run)
        (self.run / "summary.json").write_bytes(summary)
        self.cells = {}
        self.source = {"source_id": "trace-record", "url": "https://example.org/evidence",
                       "title": "Measured trace", "sha256": "a" * 64, "kind": "experiment"}
        receipt = ToolResult(status="ok", data={"internal": "orchestrator"}, sources=[self.source])
        for arm in ("hidden-arm-a", "hidden-arm-b"):
            result = {"question": "Which trace measured the claim?", "tokens": {"input": 0, "output": 0},
                      "stop_reason": "answered", "claim_verification": True, "tool_calls": 1,
                      "trace": [{"event": "tool", "name": "summarize_trace", "reference_ids": ["E1"],
                                 "result": receipt.model_dump(mode="json"), "orchestrator": arm}], "answer": {
                          "status": "answered", "answer": "Recorded trace value.", "citations": ["E1"],
                          "claims": [{"text": "Recorded trace value.", "citations": ["E1"], "some_id": arm}],
                          "references": [{"id": "E1", **self.source}],
                          "refusal_evidence": {"code": "invalid_scope", "tool": arm, "trace_index": 0}}}
            key = ("private-test-case", arm)
            raw = json_bytes({"case_id": key[0], "arm": arm, "result": result, "score": {"deterministic_gate": True}})
            (self.run / f"{key[0]}.{arm}.json").write_bytes(raw)
            self.cells[key] = hash_bytes(raw)
        (self.run / FILE).write_bytes(json_bytes(result_manifest(run, summary, self.cells)))

    def issue(self, name):
        path = self.root / name
        export(self.run, self.rubric, self.freeze, path)
        return path

    def grades(self, path):
        template = json.loads((path / "share/grades-template.json").read_bytes())
        template["reviewer"] = "test fixture"
        for row in template["grades"]:
            row.update(citations_support=True, attribution="not_applicable", completeness=True, note="fixture grade")
        return template

    def test_round_trip_uses_distinct_ids_and_retains_evidence(self):
        one, two = self.issue("one"), self.issue("two")
        raw = (one / "share/packet.json").read_bytes()
        for internal in (b"hidden-arm", b"private-test-case", b"orchestrator", b"deterministic_gate", b"trace_index"):
            self.assertNotIn(internal, raw)
        packet = json.loads(raw)
        page = (one / "share/review.html").read_text(encoding="utf-8")
        for internal in ("hidden-arm", "private-test-case", "orchestrator", "deterministic_gate", "trace_index"):
            self.assertNotIn(internal, page)
        marker = '<script type="application/json" id="assignment">'
        embedded = json.loads(page.split(marker, 1)[1].split("</script>", 1)[0])
        self.assertEqual(embedded, {"packet": packet, "packet_sha256": hash_bytes(raw),
                                    "rubric": self.rubric.decode()})
        self.assertEqual(packet["items"][0]["response"]["references"], [{"id": "E1", **self.source}])
        first, second = self.grades(one), self.grades(two)
        self.assertFalse({row["item_id"] for row in first["grades"]} & {row["item_id"] for row in second["grades"]})
        mapped = attach(self.run, one, json_bytes(first), "development_human")
        self.assertEqual({(row.case_id, row.arm): row.cell_sha256 for row in mapped.grades}, self.cells)
        self.assertEqual(report(self.run, [mapped])["results"]["development_human"]["hidden-arm-a"]["reviewed_cells"], 1)
        self.assertFalse(report(self.run, [mapped])["independent_coverage_complete"])
        first["grades"].pop()
        self.assertEqual(len(attach(self.run, one, json_bytes(first), "development_human").grades), 1)

    def test_html_preserves_special_text_and_attachment_checks_the_original_page(self):
        target = self.issue("page")
        rubric = b'</script><script>window.changed = true</script>'
        packet = (target / "share/packet.json").read_bytes()
        view = review_page(packet, hash_bytes(packet), rubric)
        self.assertNotIn(rubric, view)
        marker = b'<script type="application/json" id="assignment">'
        data = json.loads(view.split(marker, 1)[1].split(b"</script>", 1)[0])
        self.assertEqual(data["rubric"], rubric.decode())

        grades = json_bytes(self.grades(target))
        page = target / "share/review.html"
        page.write_bytes(view)
        with self.assertRaisesRegex(ValueError, "archived review page changed"):
            attach(self.run, target, grades, "development_human")
        page.unlink()
        with self.assertRaises(FileNotFoundError):
            attach(self.run, target, grades, "development_human")

        custody = target / "private/key.json"
        old_key = json.loads(custody.read_bytes())
        del old_key["review_page_sha256"]
        custody.write_bytes(json_bytes(old_key))
        self.assertEqual(len(attach(self.run, target, grades, "development_human").grades), 2)

    def test_wrong_packet_duplicate_unknown_and_tampered_result_are_rejected(self):
        one, two = self.issue("one"), self.issue("two")
        submitted = self.grades(one)
        origin = "development_human"
        with self.assertRaisesRegex(ValueError, "different review export"):
            attach(self.run, two, json_bytes(submitted), origin)
        with self.assertRaisesRegex(ValueError, "duplicate or unknown"):
            attach(self.run, one, json_bytes({**submitted, "grades": submitted["grades"] * 2}), origin)
        with self.assertRaisesRegex(ValueError, "duplicate or unknown"):
            attach(self.run, one, json_bytes({**submitted, "grades": [{**submitted["grades"][0], "item_id": "0" * 32}]}), origin)
        delivery = one / "share/packet.json"
        original = delivery.read_bytes()
        delivery.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "different review export"):
            attach(self.run, one, json_bytes(submitted), origin)
        delivery.write_bytes(original)
        (one / "share/rubric.md").write_text("Changed rubric", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            attach(self.run, one, json_bytes(submitted), origin)
        (one / "share/rubric.md").write_bytes(self.rubric)
        partial = {**submitted, "grades": submitted["grades"][:1]}
        graded = attach(self.run, one, json_bytes(partial), origin).grades[0].arm
        ungraded = next(arm for _, arm in self.cells if arm != graded)
        (self.run / f"private-test-case.{ungraded}.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "differs from the published result manifest"):
            attach(self.run, one, json_bytes(partial), origin)

    def test_holdout_needs_the_frozen_rubric_and_original_commitment(self):
        path = self.root / "blind"
        for rubric, freeze in ((self.rubric, None), (self.rubric + b" ", self.freeze),
                               (self.rubric, self.freeze + b" ")):
            with self.assertRaisesRegex(ValueError, "rubric and commitment"):
                export(self.run, rubric, freeze, path)
            self.assertFalse(path.exists())

    def test_resealed_reference_mismatch_cannot_enter_the_reviewer_packet(self):
        key = next(iter(self.cells))
        path = self.run / f"{key[0]}.{key[1]}.json"
        cell = json.loads(path.read_bytes())
        cell["result"]["answer"]["references"][0]["url"] = "https://example.org/different"
        raw = json_bytes(cell)
        path.write_bytes(raw)
        self.cells[key] = hash_bytes(raw)
        run = (self.run / "run.json").read_bytes()
        summary = (self.run / "summary.json").read_bytes()
        (self.run / FILE).write_bytes(json_bytes(result_manifest(run, summary, self.cells)))
        with self.assertRaisesRegex(ValueError, "references differ from the cited tool sources"):
            self.issue("blind")
        self.assertFalse((self.root / "blind").exists())

    def test_custody_binds_reviewer_id_and_origin_without_revealing_either(self):
        target = self.root / "assigned"
        export(self.run, self.rubric, self.freeze, target, reviewer_id="private-rater-2", reviewer_origin="model")
        for file in (target / "share").iterdir():
            self.assertNotIn(b"private-rater-2", file.read_bytes())
        ratings = json_bytes(self.grades(target))
        self.assertEqual(attach(self.run, target, ratings, "model").reviewer_id, "private-rater-2")
        with self.assertRaisesRegex(ValueError, "origin differs"):
            attach(self.run, target, ratings, "independent_human")
        custody = target / "private/key.json"
        key = json.loads(custody.read_bytes())
        key["reviewer_id"] = "different-rater"
        custody.write_bytes(json_bytes(key))
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            attach(self.run, target, ratings, "model")
