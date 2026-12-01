import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from summarize_coursework import summarize_files


class CourseworkSummaryTests(unittest.TestCase):
    def run_fixture(self, trials):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raw.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["case", "mode", "trial", "us", "max_abs"])
                writer.writeheader()
                writer.writerows(dict(case="tail", mode="base", trial=i, us=10, max_abs=0) for i in trials)
            return summarize_files([path], {"tail": (7, 769)})

    def test_units_and_valid_count(self):
        result = self.run_fixture(range(50))[0]
        self.assertEqual(result["tokens_per_s"], 700000)
        self.assertEqual(result["samples"], 50)

    def test_duplicate_trial_rejected(self):
        with self.assertRaises(ValueError):
            self.run_fixture([0] * 50)


if __name__ == "__main__":
    unittest.main()
