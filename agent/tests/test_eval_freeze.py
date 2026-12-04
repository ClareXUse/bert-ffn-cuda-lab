import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.assemble_development import assemble
from agent.claim_verification import official_document_sections, official_facts
from agent.eval_freeze import FreezeError, commitment, verify_commitment
from agent.eval_overlap import registered_coverage, run_keys
from agent.inspect_eval_overlap import inspect


class FreezeTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dev = {"id": "dev", "question": "How does Graph replay work?",
                    "leakage_groups": ["template:graph-launch", "document:cuda-graphs"]}
        self.held = {"id": "holdout", "question": "Which time fields can we recompute?",
                     "leakage_groups": ["template:percentile-recompute", "experiment:sample-timing"]}
        self.paths = [self.root / name for name in ("dev-q", "dev-l", "held-q", "held-l", "config", "rubric")]
        self.labeled()

    def labeled(self):
        for offset, case in ((0, self.dev), (2, self.held)):
            label = {"id": case["id"], "outcome": "answered", "source_ids": ["public-source-id"],
                     "reviewer_checks": ["Contains private test rubric text"]}
            for position, row in ((offset, case), (offset + 1, label)):
                self.paths[position].write_text(json.dumps([row]), encoding="utf-8")
        self.paths[-2].write_text("pinned config example", encoding="utf-8")
        self.paths[-1].write_text("fixed grading example", encoding="utf-8")

    def test_commitment_keeps_question_and_label_text_private(self):
        first = commitment(*self.paths)
        self.assertEqual(first["holdout"]["count"], 1)
        self.assertNotIn(self.held["question"], json.dumps(first))
        self.assertNotIn("private test rubric text", json.dumps(first))
        with self.paths[3].open("a", encoding="utf-8") as labels:
            labels.write("\n")
        self.assertNotEqual(first["holdout"]["labels_sha256"], commitment(*self.paths)["holdout"]["labels_sha256"])

    def test_frozen_commitment_needs_dates_and_binds_development_hashes(self):
        expected = commitment(*self.paths)
        for timestamp in ("", "now", "2000-01-01T00:00:00"):
            with self.subTest(timestamp=timestamp), self.assertRaises(FreezeError):
                verify_commitment(json.dumps({**expected, "frozen_utc": timestamp}), expected)
        frozen = json.dumps({**expected, "frozen_utc": "2000-01-01T00:00:00+00:00"})
        verify_commitment(frozen, expected)
        self.paths[0].write_bytes(self.paths[0].read_bytes() + b" ")
        with self.assertRaises(FreezeError):
            verify_commitment(frozen, commitment(*self.paths))

    def test_group_leakage_is_rejected_even_for_different_words(self):
        self.held["leakage_groups"].append("document:cuda-graphs")
        self.labeled()
        with self.assertRaisesRegex(FreezeError, "share a case ID, leakage group"):
            commitment(*self.paths)

    def test_normalized_duplicate_is_rejected_even_with_different_groups(self):
        self.held["question"] = "  Ｈow Does Graph-REPLAY Work ！"
        self.labeled()
        with self.assertRaisesRegex(FreezeError, "exact normalized question"):
            commitment(*self.paths)

    def set_labels(self, development=None, holdout=None):
        for path, additions in ((self.paths[1], development), (self.paths[3], holdout)):
            if additions:
                label, = json.loads(path.read_bytes())
                label.update(additions)
                path.write_text(json.dumps([label]), encoding="utf-8")

    def assert_evidence_blockers(self, *expected):
        report = inspect(*self.paths[:4])
        self.assertEqual(report["blocked_pairs"], 1)
        self.assertEqual(set(report["flags"][0]["freeze_blockers"]), set(expected))
        self.assertNotIn(self.held["question"], json.dumps(report, ensure_ascii=False))
        with self.assertRaisesRegex(FreezeError, "reuse a registered evidence identity"):
            commitment(*self.paths)

    def test_trace_refusal_without_sources_cannot_reuse_the_registered_run(self):
        run = "round02/046-encoder-b1-s512-profile-w100-p0"
        self.held["question"] = "这个跟踪有没有记录显存峰值？"
        self.labeled()
        self.set_labels({"source_ids": [run + "/kernels.json"]}, {"source_ids": [], "outcome": "insufficient_evidence",
            "trace_refusal": {"run_id": run, "missing_metrics": ["peak_gpu_memory"], "original_trace_sha256": "a" * 64}})
        self.assert_evidence_blockers("registered_run", "experiment_family")

    def test_renamed_experiment_cannot_reuse_the_same_shape_through_another_mode(self):
        shape = "ffn-b8-s512"
        self.set_labels({"numbers": [{"field":"baseline_p95", "cohort":"registered-cohort", "case":shape,
            "warmup":100, "value":"4.810000", "unit":"ms"}]},
            {"source_ids": [f"registered-cohort/008-{shape}-graph-w10-p1/metadata.json"]})
        self.assert_evidence_blockers("experiment_family")

    def test_two_registered_names_for_one_original_trace_cannot_cross_splits(self):
        digest = "b" * 64
        for path, cohort in ((self.paths[1], "cohort-a"), (self.paths[3], "cohort-b")):
            label, = json.loads(path.read_bytes())
            label.update(outcome="insufficient_evidence", source_ids=[], trace_refusal={
                "run_id": f"{cohort}/005-encoder-b8-s32-profile-w100-p0", "missing_metrics":["sm_occupancy"],
                "original_trace_sha256": digest})
            path.write_text(json.dumps([label]), encoding="utf-8")
        self.assert_evidence_blockers("original_trace_digest")

    def test_same_pinned_document_fact_blocks_a_translated_question(self):
        self.held["question"] = "用一条命令提交图回放的机制是什么？"
        self.labeled()
        self.set_labels({"facts":["cuda_graph_launch"],"source_ids":["dev-passage"]},
                        {"facts":["cuda_graph_launch"],"source_ids":["held-passage"]})
        self.assert_evidence_blockers("registered_document_fact", "registered_document_section")

    def test_retrieval_target_from_a_different_chunk_of_the_same_section_is_blocked(self):
        fact = official_facts()["profiler_activity_selection"]
        proof = fact["proofs"][0]
        siblings = official_document_sections()[proof["url"]]
        sibling = next(source for source in siblings if source not in {row["id"] for row in fact["proofs"]})
        self.set_labels({"source_ids": [proof["id"]], "facts": ["profiler_activity_selection"]},
                        {"source_ids": ["non-overlapping-source"], "retrieval_ids": [sibling]})
        self.assert_evidence_blockers("registered_document_section")

    def test_a_different_official_anchor_on_the_same_page_remains_eligible(self):
        facts = official_facts()
        for label, fact in (("development", "profiler_export_trace"), ("holdout", "profiler_schedule_steps")):
            self.set_labels(**{label: {"source_ids": [facts[fact]["proofs"][0]["id"]], "facts": [fact]}})
        self.assertEqual(inspect(*self.paths[:4])["blocked_pairs"], 0)
        self.assertEqual(commitment(*self.paths)["holdout"]["count"], 1)

    def test_untyped_shared_source_and_similar_wording_remain_review_flags(self):
        self.dev["question"] = "Explain the synchronization operation after completion of a registered kernel invocation."
        self.held["question"] = "Explain the synchronization operation after completion of a registered host invocation."
        self.labeled()
        self.set_labels({"source_ids":["cohort-a/001-ffn-b1-s128-eager-w100-p0/raw.csv", "shared-code"]},
                        {"source_ids":["cohort-a/007-ffn-b8-s512-eager-w100-p0/raw.csv", "shared-code"]})
        report = inspect(*self.paths[:4])
        self.assertEqual(report["blocked_pairs"], 0)
        self.assertEqual(report["flags"][0]["shared_source_count"], 1)
        self.assertGreaterEqual(report["flags"][0]["lexical_similarity"], report["lexical_threshold"])
        self.assertEqual(commitment(*self.paths)["holdout"]["count"], 1)

    def test_within_holdout_flags_different_shapes_from_the_same_raw_publication(self):
        cohort = "3090-windows-20261201-01"
        first = f"{cohort}/001-ffn-b1-s128-fp16-eager-w10-p0"
        second = f"{cohort}/005-encoder-b8-s512-fp16-eager-w10-p0"
        label = {"outcome": "answered", "reviewer_checks": ["privately inspect values and timing scope"]}
        self.paths[2].write_text(json.dumps([
            self.held, {"id": "second", "question": "另一轮编码器的同步主机时钟是多少？",
                        "leakage_groups": ["template:encoder-clock", "experiment:encoder-shape"]},
            {"id": "untyped", "question": "Describe source-level setup.",
             "leakage_groups": ["template:code-review", "document:setup"]},
        ]), encoding="utf-8")
        self.paths[3].write_text(json.dumps([
            {**label, "id": self.held["id"], "source_ids": [first + "/raw.csv"]},
            {**label, "id": "second", "source_ids": [second + "/metadata.json"]},
            {**label, "id": "untyped", "source_ids": ["unregistered-code"]},
        ]), encoding="utf-8")
        report = inspect(*self.paths[:4])
        self.assertEqual(report["blocked_pairs"], 0)
        private = report["within_holdout"]
        self.assertEqual(private["flags"], [{"private_case_ids": ["holdout", "second"], "shared_group": False,
                                           "shared_source_count": 0, "lexical_similarity": 0.0,
                                           "shared_registered_evidence": ["native_publication_slice"]}])
        coverage = private["registered_evidence_coverage"]
        self.assertEqual(coverage["cases_with_registered_evidence"], 2)
        self.assertEqual(coverage["cases_without_registered_evidence"], 1)
        self.assertEqual(coverage["by_kind"]["native_publication_slice"],
                         {"cases": 2, "distinct_keys": 1, "largest_cases_per_key": 2})
        for value in (first, second, "untyped", self.held["question"]):
            self.assertNotIn(value, json.dumps(coverage))
        self.assertEqual(commitment(*self.paths)["holdout"]["count"], 3)

    def test_native_slices_from_the_same_precision_csv_share_an_evidence_group(self):
        cohort = "3090-windows-20261201-01"
        self.set_labels({"source_ids":[f"{cohort}/001-ffn-b1-s128-fp32-eager-w10-p0/raw.csv"]},
                        {"source_ids":[f"{cohort}/005-encoder-b8-s512-fp32-eager-w10-p0/summary.csv"]})
        self.assert_evidence_blockers("native_publication_slice")

    def test_retrieval_gold_cannot_reuse_a_registered_experiment_family(self):
        run = "round02/046-encoder-b1-s512-profile-w100-p0"
        changed_mode = "round02/007-encoder-b1-s512-eager-w100-p0"
        self.set_labels({"source_ids": [run + "/kernels.json"]},
                        {"retrieval_ids": [changed_mode + "/metadata.json"]})
        self.assert_evidence_blockers("experiment_family")

    def test_inventory_excludes_other_input_shapes_in_the_same_native_file(self):
        cohort = "3090-wsl-20261201-01"
        runs = [{"id": f"{cohort}/{index:03}-{shape}-eager-w10-p0",
                 "cohort": cohort, "case": shape, "mode": "eager"} for index, shape in enumerate((
            "encoder-b1-s128-fp32", "encoder-b8-s512-fp32", "encoder-b1-s128-fp16", "encoder-b8-s512-fp16",
        ))]
        coverage = registered_coverage(runs, {"dev": run_keys(runs[0]["id"])}, {})
        self.assertEqual(coverage["experiment_families"], {
            "total": 4, "used_in_development": 1, "blocked_by_split": 2,
            "outside_development": [[cohort, row["case"]] for row in runs[2:]],
        })
        self.assertEqual(coverage["runs_outside_development"], 2)
        self.assertEqual(coverage["authoring_groups"], [
            {"group_type": "native_publication_slice", "cohort": cohort, "scope": "fp16",
             "run_ids": [row["id"] for row in runs[2:]], "modes": ["eager"]},
        ])

    def test_development_merge_deduplicates_identical_members_and_preserves_held_group_checks(self):
        dev_pair, held_pair = self.paths[:2], self.paths[2:4]
        out = self.root / "assembled"
        self.assertEqual(assemble([dev_pair, dev_pair, held_pair], out)["count"], 2)
        with self.assertRaisesRegex(FreezeError, "share a case ID, leakage group"):
            commitment(out / "questions.json", out / "labels.json", *held_pair, *self.paths[4:])

    def test_development_merge_rejects_conflicts_before_writing_output(self):
        changed = {**self.dev, "question": "Explain the launch mechanism."}
        conflict = self.root / "conflicting-question.json"
        conflict.write_text(json.dumps([changed]), encoding="utf-8")
        before, labels = self.paths[:2]
        output = self.root / "unwritten"
        with self.assertRaisesRegex(FreezeError, "Conflicting development questions"):
            assemble([(before, labels), (conflict, labels)], output)
        self.assertFalse(output.exists())
