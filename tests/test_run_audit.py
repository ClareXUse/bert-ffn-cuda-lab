import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from check_run import audit


class RunAuditTests(unittest.TestCase):
    def setUp(self):
        self.meta = {"status": "completed", "args": {"scopes": ["ffn"], "dtype": "float32", "batches": [1],
                     "lengths": [32], "rounds": 1, "samples": 1}}
        self.row = dict(scope="ffn", dtype="float32", batch="1", sequence="32", round="0", trial="0",
                        gpu_ms="2", wall_ms="1", repeat_max_abs="0")

    def test_clock_disagreement_is_preserved(self):
        self.assertEqual(audit(self.meta, [self.row])["timing_status"], "needs_review")

    def test_missing_and_duplicate_samples_rejected(self):
        for rows in ([], [self.row, self.row]):
            with self.assertRaises(ValueError):
                audit(self.meta, rows)


if __name__ == "__main__":
    unittest.main()
