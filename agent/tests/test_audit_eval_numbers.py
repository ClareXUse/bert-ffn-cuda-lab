import unittest

from agent.audit_eval_numbers import process_p50, process_percentiles


class TimingLabelTests(unittest.TestCase):
    def test_even_p50_uses_nearest_rank(self):
        raw = b"trial,gpu_ms,wall_ms\n0,5,6\n1,7,7\n2,2,4\n3,3,3\n"
        self.assertEqual(process_p50(raw, 4), 3)

    def test_duplicate_trial_is_rejected(self):
        raw = b"trial,gpu_ms,wall_ms\n0,1,1\n0,2,2\n"
        with self.assertRaisesRegex(ValueError, "duplicate trials"):
            process_p50(raw, 2)

    def test_p95_nearest_rank_is_neither_max_nor_interpolated(self):
        rows = "".join(f"{trial},{20-trial},{100+trial}\n" for trial in range(20))
        raw = ("trial,gpu_ms,wall_ms\n" + rows).encode()
        self.assertEqual(process_percentiles(raw, 20, (50, 95)), {"p50": 10.0, "p95": 19.0})
        self.assertEqual(process_percentiles(raw, 20, (50, 95), "wall_ms"), {"p50": 109.0, "p95": 118.0})
