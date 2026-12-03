from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent.assemble_development import write_json
from agent.blind_review import export, json_bytes, sealed_packet
from agent.eval_freeze import FreezeError, Label, commitment, hash_bytes, write_commitment
from agent.evaluate_answers import BUDGET, EVAL_VERSION, RELEASE_AGENT, score, summarize
from agent.evaluation_results import FILE, result_manifest
from agent.release_evaluation import critical_evidence_failures, main, release_summary


ARMS = ["rag", "workflow_registered", "agent_trace_documents"]
REFUSAL_ONLY_BLOCKERS = ["registered_receipt_replay_pending", "answerable_holdout_cases_absent"]


class ReleaseEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.prepared = self.root / "public"
        development = self.prepared / "development"
        development.mkdir(parents=True)
        self.questions = self.root / "questions.json"
        self.labels = self.root / "labels.json"
        self.freeze = self.root / "freeze.json"
        self.config = self.prepared / "evaluation-config.json"
        self.rubric = self.prepared / "rubric.md"
        self.rubric.write_bytes(b"Pinned rubric\n")
        self.configuration = {"implementation": {}, "arms": ARMS, "budget": vars(BUDGET), "evaluator_version": EVAL_VERSION}
        write_json(self.config, self.configuration)
        dev_questions, dev_labels = development / "questions.json", development / "labels.json"
        write_json(dev_questions, [self.question("public")])
        write_json(dev_labels, [self.label("public")])
        write_json(self.questions, [self.question(f"private-{index:02}") for index in range(40)])
        write_json(self.labels, [self.label(f"private-{index:02}") for index in range(40)])
        frozen = commitment(dev_questions, dev_labels, self.questions, self.labels, self.config, self.rubric)
        write_commitment(self.freeze, frozen)
        manifest = self.root / "candidate.json"
        write_json(manifest, {"evaluation_config": self.config.name, "rubric": self.rubric.name,
                              "development_bundle": frozen["development"]})
        for override in (patch("agent.release_evaluation.MANIFEST", manifest),
                         patch("agent.release_evaluation.checked_file", side_effect=lambda name: (self.prepared / name).read_bytes())):
            override.start()
            self.addCleanup(override.stop)
        self.identity = {"split": "holdout", "bundle": frozen["holdout"], "arms": ARMS,
                         "configuration": self.configuration, "result_manifest_required": True,
                         "freeze_sha256": hash_bytes(self.freeze.read_bytes())}
        self.cells = {}
        for index in range(40):
            case = f"private-{index:02}"
            for i, arm in enumerate(ARMS):
                result = {"question": self.question(case)["question"], "cohort": None, "document_version": None,
                          "required_sources": [], "budget": self.configuration["budget"], "claim_verification": True,
                          "elapsed_seconds": (1 + index + i) / 1000, "tokens": {"input": 0, "output": 0},
                          "tool_calls": 0, "stop_reason": "insufficient_evidence", "trace": [],
                          "answer": {"status": "insufficient_evidence", "answer": "Fixture only.",
                                     "claims": [], "citations": [], "references": []}}
                self.cells[(case, arm)] = {"case_id": case, "arm": arm, "score": score(
                    Label(**self.label(case)), result, evaluator_version=EVAL_VERSION),
                                           "result": result}
        self.summary = {"split": "holdout", "arms": {arm: summarize(
            [row["score"] for (_, row_arm), row in self.cells.items() if arm == row_arm]) for arm in ARMS}}
        self.seal()

    @staticmethod
    def question(case):
        return {"id": case, "question": f"Fixture for {case}", "leakage_groups": [f"template:{case}", f"experiment:{case}"]}

    @staticmethod
    def label(case):
        label = {"id": case, "outcome": "insufficient_evidence", "reviewer_checks": ["Private assertion for the fixture."]}
        if case != "public":
            label["retrieval_ids"] = ["private-cohort/001-ffn-b1-s128-eager-w10-p0/metadata.json"]
        return label

    def seal(self):
        run, summary = json_bytes(self.identity), json_bytes(self.summary)
        (self.run / "run.json").write_bytes(run)
        (self.run / "summary.json").write_bytes(summary)
        hashes = {}
        for (case, arm), row in self.cells.items():
            raw = json_bytes(row)
            (self.run / f"{case}.{arm}.json").write_bytes(raw)
            hashes[case, arm] = hash_bytes(raw)
        (self.run / FILE).write_bytes(json_bytes(result_manifest(run, summary, hashes)))

    def publication(self, *assignments):
        return release_summary(self.run, self.prepared, self.questions, self.labels, self.freeze, assignments)

    def reviewer(self, name, *, fail=False, critical_arm=None, foreign_rubric=False, origin="independent_human"):
        directory = self.root / name
        freeze, rubric = self.freeze.read_bytes(), self.rubric.read_bytes()
        if foreign_rubric:
            # Create a self-consistent custody package directly to exercise the publication check.
            rubric = b"Another rubric\n"
            packet, key, mapping = sealed_packet(self.run, rubric, bytes(32), name, origin)
            (directory / "private").mkdir(parents=True)
            (directory / "share").mkdir()
            (directory / "private/key.json").write_bytes(json_bytes(key.model_dump()))
            (directory / "share/rubric.md").write_bytes(rubric)
            (directory / "share/packet.json").write_bytes(packet)
            returned = {"format": key.format, "packet_sha256": key.packet_sha256,
                        "grades": [{"item_id": item} for item in mapping]}
        else:
            export(self.run, rubric, freeze, directory, reviewer_id=name, reviewer_origin=origin)
            returned = json.loads((directory / "share/grades-template.json").read_bytes())
            key = json.loads((directory / "private/key.json").read_bytes())
            _, _, mapping = sealed_packet(self.run, rubric, bytes.fromhex(key["secret"]), name, origin)
        returned["reviewer"] = f"Private name {name}"
        for grade in returned["grades"]:
            target = mapping[grade["item_id"]]
            critical = (target["case_id"], target["arm"]) == ("private-00", critical_arm)
            grade.update(citations_support=not critical, attribution="fail" if critical else "not_applicable",
                         note="Private review note.",
                         completeness=not (fail and (target["case_id"], target["arm"]) == ("private-00", "rag")))
        path = directory / "returned.json"
        write_json(path, returned)
        return directory, path, origin

    def test_replays_balanced_arms_and_preserves_consensus_failures(self):
        first = self.reviewer("review-a", fail=True)
        second = self.reviewer("review-b", fail=True)
        model = self.reviewer("review-model", origin="model")
        self.assertEqual(self.publication(first, model)["blockers"], ["independent_consensus_pending"])
        report = self.publication(first, second, model)
        self.assertTrue(report["release_ready"])
        self.assertFalse(report["candidate_release_ready"])
        self.assertEqual(report["candidate_release_blockers"], REFUSAL_ONLY_BLOCKERS)
        self.assertEqual(report["candidate_task_evidence"],
                         {"status": "answerable_cases_absent", "answerable_cases": 0, "passed": 0})
        self.assertEqual(report["replayed_cells"], 120)
        self.assertEqual(report["holdout_evidence_coverage"], {"cases_with_registered_evidence": 40,
                         "cases_without_registered_evidence": 0,
                         "by_kind": {kind: {"cases": 40, "distinct_keys": 1, "largest_cases_per_key": 40}
                                     for kind in ("experiment_family", "registered_run")}})
        self.assertEqual(report["arm_metrics"]["rag"]["deterministic_gate"], {"passed": 40, "total": 40})
        pairs = report["review"]["holdout_pairwise_comparison"]
        self.assertEqual([(row["cases"], row["both_pass"], row["right_only"]) for row in pairs],
                         [(40, 39, 1), (40, 39, 1), (40, 40, 0)])
        slices = report["evidence_quality"]["deterministic_pairs_by_expected_outcome"]
        self.assertEqual(list(slices), ["insufficient_evidence"])
        self.assertEqual([(row["cases"], row["both_pass"]) for row in slices["insufficient_evidence"]], [(40, 40)] * 3)
        independent = report["review"]["holdout_pairwise_by_expected_outcome"]["insufficient_evidence"]
        self.assertEqual(independent["passes"], {"rag": 39, "workflow_registered": 40, RELEASE_AGENT: 40})
        first_pair = independent["pairs"][0]
        self.assertEqual(first_pair["both_pass"], 39)
        self.assertEqual(first_pair["resources_on_joint_passes"]["rag"]["latency_ms"], {"p50": 21, "p95_nearest_rank": 39})
        with patch("agent.release_evaluation.PLANNED_CASES", 41):
            pending = self.publication(first, second, model)
            self.assertEqual(pending["blockers"], ["below_planned_holdout_size"])
            self.assertFalse(pending["release_ready"])
        for private in ("private-00", "private-cohort", "Private assertion", "Private name", "Private review note", "review-a"):
            self.assertNotIn(private, json.dumps(report))

    def test_all_answerable_failures_are_visible_after_consensus(self):
        case_id = "private-00"
        labels = json.loads(self.labels.read_bytes())
        labels[0].update(outcome="answered", source_ids=["registered-answer-evidence"])
        self.labels = self.root / "mixed-labels.json"
        write_json(self.labels, labels)
        self.freeze = self.root / "mixed-freeze.json"
        dev = self.prepared / "development"
        frozen = commitment(dev / "questions.json", dev / "labels.json", self.questions, self.labels, self.config, self.rubric)
        write_commitment(self.freeze, frozen)
        self.identity.update(bundle=frozen["holdout"], freeze_sha256=hash_bytes(self.freeze.read_bytes()))
        for arm in ARMS:
            cell = self.cells[case_id, arm]
            cell["score"] = score(Label(**labels[0]), cell["result"], evaluator_version=EVAL_VERSION)
            self.summary["arms"][arm] = summarize([row["score"] for (_, row_arm), row in self.cells.items() if row_arm == arm])
        self.seal()
        first = self.reviewer("review-a")
        waiting = self.publication(first)
        self.assertEqual(waiting["candidate_task_evidence"],
                         {"status": "independent_consensus_pending", "answerable_cases": 1, "passed": None})
        self.assertIsNone(waiting["review"]["holdout_pairwise_by_expected_outcome"])

        finished = self.publication(first, self.reviewer("review-b"))
        self.assertTrue(finished["release_ready"])
        self.assertFalse(finished["candidate_release_ready"])
        self.assertEqual(finished["candidate_release_blockers"],
                         ["registered_receipt_replay_pending", "verified_answerable_results_absent"])
        self.assertEqual(finished["candidate_task_evidence"],
                         {"status": "no_verified_answers_observed", "answerable_cases": 1, "passed": 0})
        answered = finished["review"]["holdout_pairwise_by_expected_outcome"]["answered"]
        self.assertEqual(answered["passes"], dict.fromkeys(ARMS, 0))
        for pair in answered["pairs"]:
            self.assertEqual(pair["neither_pass"], 1)
            self.assertIsNone(pair["resources_on_joint_passes"])

    def test_rejects_rehashed_metrics_changed_scope_and_changed_run(self):
        cell = self.cells["private-00", "rag"]
        for target, key, value, error in (
            (cell["score"], "deterministic_gate", False, "score differs"),
            (self.summary["arms"]["rag"], "questions", 39, "summary differs"),
            (cell["result"], "cohort", "another-cohort", "scope or budget"),
            (self.identity, "arms", ["rag"], "Run identity differs"),
        ):
            with self.subTest(key=key):
                previous, target[key] = target[key], value
                self.seal()
                with self.assertRaisesRegex(FreezeError, error):
                    self.publication()
                target[key] = previous

    def test_rejects_a_self_consistent_review_sealed_with_a_different_rubric(self):
        with self.assertRaisesRegex(ValueError, "different rubric"):
            self.publication(self.reviewer("wrong-rubric", foreign_rubric=True))

    def test_resumed_reviews_merge_overlapping_exports_without_creating_quorum(self):
        directory, complete, origin = self.reviewer("review-a")
        returned = json.loads(complete.read_bytes())
        first, second = directory / "first.json", directory / "second.json"
        write_json(first, {**returned, "grades": returned["grades"][:72]})
        write_json(second, {**returned, "grades": returned["grades"][48:]})
        resumed = [(directory, first, origin), (directory, second, origin)]

        self.assertEqual(self.publication(*resumed), self.publication((directory, complete, origin)))
        self.assertEqual(self.publication(*resumed)["blockers"], ["independent_consensus_pending"])
        other = self.reviewer("review-b")
        expected = self.publication((directory, complete, origin), other)
        self.assertTrue(expected["release_ready"])
        self.assertEqual(self.publication(*resumed, other), expected)
        self.assertEqual(self.publication(*reversed(resumed), other), expected)

        with self.assertRaisesRegex(ValueError, "different review export"):
            self.publication(resumed[0], (directory, other[1], origin))
        second.write_bytes(json_bytes({**returned, "reviewer": "Changed name", "grades": returned["grades"][48:]}))
        with self.assertRaisesRegex(ValueError, "different reviewers"):
            self.publication(*resumed, other)
        amended = returned["grades"][48:]
        amended[0]["completeness"] = False
        second.write_bytes(json_bytes({**returned, "grades": amended}))
        with self.assertRaisesRegex(ValueError, "Conflicting ratings"):
            self.publication(*resumed, other)

    def test_duplicate_review_identity_remains_pending_and_private(self):
        first = self.reviewer("review-a")
        second = self.reviewer("review-b")
        first_return = json.loads(first[1].read_bytes())
        second_return = json.loads(second[1].read_bytes())
        second_return["reviewer"] = first_return["reviewer"].upper().replace(" ", "\u3000")
        second[1].write_bytes(json_bytes(second_return))

        pending = self.publication(first, second)
        self.assertFalse(pending["release_ready"])
        self.assertFalse(pending["candidate_release_ready"])
        self.assertEqual(pending["blockers"], ["independent_consensus_pending", "independent_reviewer_identity_conflict"])
        self.assertEqual(pending["review"]["independent_identity_conflicts"],
                         {"reviewer_ids": 2, "excluded_ratings": 240, "affected_cells": 120})
        self.assertIsNone(pending["review"]["holdout_pairwise_comparison"])
        for private in ("review-a", "review-b", first_return["reviewer"], second_return["reviewer"]):
            self.assertNotIn(private, json.dumps(pending, ensure_ascii=False))

        repaired = self.publication(first, second, self.reviewer("review-c"), self.reviewer("review-d"))
        self.assertTrue(repaired["release_ready"])
        self.assertEqual(repaired["review"]["independent_identity_conflicts"],
                         pending["review"]["independent_identity_conflicts"])
        self.assertEqual([row["cases"] for row in repaired["review"]["holdout_pairwise_comparison"]], [40] * 3)

    def test_operational_failure_stays_in_the_paired_denominator(self):
        cell = self.cells["private-00", "rag"]
        cell["result"]["stop_reason"] = "invalid_final_response"
        cell["score"] = score(Label(**self.label("private-00")), cell["result"], evaluator_version=EVAL_VERSION)
        self.summary["arms"]["rag"] = summarize([row["score"] for (_, arm), row in self.cells.items() if arm == "rag"])
        self.seal()
        result = self.publication(self.reviewer("review-a"), self.reviewer("review-b"))
        self.assertTrue(result["release_ready"])
        self.assertEqual(result["arm_metrics"]["rag"]["refusal_terminal_failures"], {"invalid_final_response": 1})
        pair = result["review"]["holdout_pairwise_comparison"][0]
        self.assertEqual((pair["cases"], pair["both_pass"], pair["right_only"]), (40, 39, 1))

    def test_critical_consensus_blocks_candidate_only_when_in_candidate_arm(self):
        for arm in ("rag", RELEASE_AGENT):
            with self.subTest(arm=arm):
                result = self.publication(self.reviewer(f"{arm}-a", critical_arm=arm),
                                          self.reviewer(f"{arm}-b", critical_arm=arm))
                self.assertTrue(result["release_ready"])
                self.assertEqual(result["candidate_release_blockers"],
                                 REFUSAL_ONLY_BLOCKERS + (["critical_independent_evidence_failures"]
                                                          if arm == RELEASE_AGENT else []))
                self.assertEqual(result["review"]["independent_coverage"][arm]["critical_consensus_failures"],
                                 {"citations_do_not_support_claims": 1, "unsupported_causal_attribution": 1})

    def test_critical_automated_findings_distinguish_cautious_refusal_from_unsupported_answers(self):
        refusal = Label(**self.label("private-00"))
        answered = Label(id="private-01", outcome="answered", source_ids=["correct"], reviewer_checks=["fixture"])
        self.assertEqual(list(critical_evidence_failures(refusal, {"status": "partial_answer", "references": []})),
                         ["answer_where_evidence_required_refusal"])
        self.assertEqual(list(critical_evidence_failures(answered, {"status": "insufficient_evidence", "references": []})), [])
        self.assertEqual(list(critical_evidence_failures(answered, {"status": "answered", "references": [
            {"source_id": "correct"}, {"source_id": "other"}]})), ["citation_outside_frozen_scope"])

    def test_critical_automated_findings_block_candidate_with_completed_review(self):
        first, second = self.reviewer("review-a"), self.reviewer("review-b")
        classification = [(), (), ("answer_where_evidence_required_refusal",)] + [()] * 117
        with patch("agent.release_evaluation.critical_evidence_failures", side_effect=classification) as classify:
            result = self.publication(first, second)
        self.assertEqual(classify.call_count, 120)
        self.assertTrue(result["release_ready"])
        self.assertFalse(result["candidate_release_ready"])
        self.assertEqual(result["candidate_release_blockers"],
                         [*REFUSAL_ONLY_BLOCKERS, "critical_automated_evidence_failures"])
        self.assertEqual(result["evidence_quality"]["critical_automated_failures"][RELEASE_AGENT],
                         {"answer_where_evidence_required_refusal": 1})

    def test_numeric_gate_blocks_mismatch_but_keeps_missing_targets_in_the_report(self):
        first, second = self.reviewer("review-a"), self.reviewer("review-b")
        for missing, mismatch in ((1, 0), (0, 1)):
            with self.subTest(missing=missing, mismatch=mismatch):
                candidate = {"comparison": {"missing": missing, "mismatch": mismatch}}
                with patch("agent.release_evaluation.NumericEvidenceAudit.summary", return_value={RELEASE_AGENT: candidate}):
                    result = self.publication(first, second)
                self.assertTrue(result["release_ready"])
                self.assertEqual(result["candidate_release_blockers"],
                                 REFUSAL_ONLY_BLOCKERS + (["critical_numeric_evidence_failures"] if mismatch else []))

    def test_cli_binds_a_separate_private_numeric_file_even_when_publication_pending(self):
        public, private = self.root / "public.json", self.root / "private-numeric.json"
        args = ["release_evaluation", "--run", str(self.run), "--prepared", str(self.prepared),
                "--questions", str(self.questions), "--labels", str(self.labels), "--freeze", str(self.freeze),
                "--output", str(public), "--private-numeric-details", str(private), "--require-candidate-ready"]
        with patch("sys.argv", args), redirect_stdout(StringIO()), self.assertRaises(SystemExit) as status:
            main()
        self.assertEqual(status.exception.code, 3)
        public_report, private_report = (json.loads(path.read_bytes()) for path in (public, private))
        self.assertEqual(private_report["freeze_sha256"], public_report["freeze_sha256"])
        self.assertEqual(private_report["result_manifest_sha256"], public_report["result_manifest_sha256"])
        self.assertEqual(private_report["failures"], [])
        self.assertEqual(public_report["registered_receipt_verification"], "not_requested")
        self.assertIn("registered_receipt_replay_pending", public_report["candidate_release_blockers"])
        self.assertNotIn("registered_receipt_replay_pending", public_report["blockers"])
        self.assertNotIn("failures", public_report)


if __name__ == "__main__":
    unittest.main()
