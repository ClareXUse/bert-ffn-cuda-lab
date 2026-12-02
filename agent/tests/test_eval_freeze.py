import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.assemble_development import assemble
from agent.eval_freeze import FreezeError, commitment, verify_commitment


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
