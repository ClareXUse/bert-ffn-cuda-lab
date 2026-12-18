"""Reject plausible but invalid measurement records, beyond file checksums."""
import copy
import json
from pathlib import Path
import unittest

from coursework.week04.lab import summary


class MeasurementValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path(__file__).resolve().parents[1] / "reports/week04/data"
        cls.meta = json.loads((data / "metadata.json").read_bytes())
        cls.rows = json.loads((data / "raw.json").read_bytes())
        cls.expected = json.loads((data / "summary.json").read_bytes())

    def test_original_records_reproduce_the_report(self):
        self.assertEqual(summary(self.rows, self.meta), self.expected)

    def test_missing_or_duplicate_request_is_rejected(self):
        for rows in [self.rows[:-1], self.rows + [self.rows[0]]]:
            with self.subTest(count=len(rows)), self.assertRaises(ValueError):
                summary(rows, self.meta)

    def test_wrong_shard_offset_is_rejected(self):
        rows = copy.deepcopy(self.rows)
        row = next(row for row in rows if len(row["workers"]) == 2)
        row["workers"][1]["start_token"] += 1
        with self.assertRaisesRegex(ValueError, "offsets or sizes"):
            summary(rows, self.meta)

    def test_transport_cannot_substitute_computed_output(self):
        rows = copy.deepcopy(self.rows)
        row = next(row for row in rows if row["path"] == "transport")
        computed = next(item for item in rows if item["case"] == row["case"] and item["path"] == "serial")
        row["output_sha256"] = computed["output_sha256"]
        with self.assertRaisesRegex(ValueError, "output hash"):
            summary(rows, self.meta)

    def test_unknown_pid_or_nonzero_transport_compute_is_rejected(self):
        for field, value in [("pid", -1), ("kernel_ns", 1)]:
            rows = copy.deepcopy(self.rows)
            row = next(row for row in rows if row["path"] == "transport")
            row["workers"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                summary(rows, self.meta)

    def test_changed_measurement_unit_is_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["unit"] = "us"
        with self.assertRaisesRegex(ValueError, "wall time or unit"):
            summary(rows, self.meta)


if __name__ == "__main__":
    unittest.main()
