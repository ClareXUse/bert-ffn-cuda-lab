import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize import summarize
from validate_run import validate


class RunValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.meta = {"status": "completed", "source_commit": "source", "model_commit": "model",
                     "environment": {"cuda_available": True},
                     "args": {"scopes": ["ffn"], "dtype": "float32", "batches": [1],
                              "lengths": [32], "rounds": 1, "samples": 2, "profile": False}}
        self.rows = [dict(scope="ffn", dtype="float32", batch="1", sequence="32", round="0",
                          trial=str(i), gpu_ms=str(i+1), wall_ms=str(i+2), repeat_max_abs="0") for i in range(2)]

    def write(self):
        (self.root / "metadata.json").write_text(json.dumps(self.meta), encoding="utf-8")
        for name, rows in [("raw.csv", self.rows), ("summary.csv", summarize(self.rows))]:
            with (self.root / name).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    def test_complete_run(self):
        self.write()
        self.assertEqual(validate(self.root)["samples"], 2)

    def test_duplicate_replacing_missing_trial(self):
        self.rows[1] = self.rows[0].copy()
        self.write()
        with self.assertRaisesRegex(ValueError, "Duplicate sample"):
            validate(self.root)

    def test_missing_sample(self):
        self.rows.pop()
        self.write()
        with self.assertRaisesRegex(ValueError, "grid mismatch"):
            validate(self.root)

    def test_tampered_summary(self):
        self.write()
        path = self.root / "summary.csv"
        path.write_text(path.read_text().replace("32000.0", "999.0"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Summary mismatch"):
            validate(self.root)

    def test_failed_profile_not_accepted(self):
        self.meta["status"] = "failed"
        self.write()
        with self.assertRaisesRegex(ValueError, "not completed"):
            validate(self.root)

    def test_nonfinite_repeat_error(self):
        self.rows[0]["repeat_max_abs"] = "nan"
        self.write()
        with self.assertRaisesRegex(ValueError, "repeat error"):
            validate(self.root)

    def test_cpu_only_trace_rejected_even_if_marked_completed(self):
        self.meta["args"]["profile"] = True
        self.meta["profile_cuda_kernel_events"] = {"ffn-float32-b1-s32": 1}
        self.write()
        (self.root / "ffn-float32-b1-s32.trace.json").write_text(
            json.dumps({"traceEvents": [{"cat": "cpu_op"}]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing CPU/CUDA"):
            validate(self.root)

    def test_trace_count_must_match_metadata(self):
        self.meta["args"]["profile"] = True
        self.meta["profile_cuda_kernel_events"] = {"ffn-float32-b1-s32": 2}
        self.write()
        (self.root / "ffn-float32-b1-s32.trace.json").write_text(
            json.dumps({"traceEvents": [{"cat": "cpu_op"}, {"cat": "kernel"}]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "kernel count mismatch"):
            validate(self.root)


if __name__ == "__main__":
    unittest.main()
