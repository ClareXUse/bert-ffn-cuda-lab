import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.eval_freeze import FreezeError, commitment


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
