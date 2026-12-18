"""Check the independent task oracle against real data and deliberate mutations."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import unittest

from coursework.week04 import audit_results as oracle, lab


class IndependentOracleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path(__file__).resolve().parents[1] / "reports/week04/protocol2-20261218/data"
        cls.records = [json.loads((data / name).read_bytes())
                       for name in ("raw.json", "warmups.json", "metadata.json", "summary.json")]

    def test_recorded_results_and_all_generated_buffers_match_task(self):
        oracle.audit_records(*self.records)
        self.assertEqual({case: (t, h) for case, t, h, *_ in lab.batches()}, oracle.SHAPES)
        for case, tokens, hidden, x, bias, y in lab.batches():
            with self.subTest(case=case):
                self.assertEqual((x, bias, y), oracle.reference_buffers(tokens, hidden, lab.sys.byteorder))
        # A hand-calculated point also catches an accidental change to both formula paths.
        for byteorder, prefix in (("little", "<"), ("big", ">")):
            x, b, y = oracle.reference_buffers(1, 97, byteorder)
            self.assertEqual(struct.unpack(prefix + "97f", x)[48], 0.0)
            self.assertEqual(struct.unpack(prefix + "97f", b)[48], 0.1875)
            self.assertEqual(struct.unpack(prefix + "97f", y)[48], 0.1875)

    def test_shifted_global_input_fingerprint_is_rejected(self):
        rows, warmups, meta, stats = copy.deepcopy(self.records)
        row = next(r for r in rows if r["path"] == "transport")
        x, _, _ = oracle.reference_buffers(row["tokens"], row["hidden"], meta["byteorder"])
        row["output_sha256"] = hashlib.sha256(x[4:] + x[:4]).hexdigest()
        with self.assertRaisesRegex(ValueError, "task-formula output"):
            oracle.audit_records(rows, warmups, meta, stats)

    def test_interpolated_median_cannot_replace_required_nearest_rank(self):
        rows, warmups, meta, stats = copy.deepcopy(self.records)
        selected = [r for r in rows if (r["case"], r["path"]) == ("decode", "serial")]
        for index, row in enumerate(selected, 1):
            row["wall_ns"] = index * 1000000
        stats["decode"]["serial"].update(wall_p50_ns=10000000, wall_p95_ns=19000000)
        oracle.audit_records(rows, warmups, meta, stats)
        stats["decode"]["serial"]["wall_p50_ns"] = 10500000
        with self.assertRaisesRegex(ValueError, "nearest-rank statistics"):
            oracle.audit_records(rows, warmups, meta, stats)


if __name__ == "__main__":
    unittest.main()
