import unittest

from agent.audit_eval_numbers import process_p50


class TimingLabelTests(unittest.TestCase):
    def test_even_p50_uses_nearest_rank(self):
        raw = b"trial,gpu_ms,wall_ms\n0,5,6\n1,7,7\n2,2,4\n3,3,3\n"
        self.assertEqual(process_p50(raw, 4), 3)

    def test_duplicate_trial_is_rejected(self):
        raw = b"trial,gpu_ms,wall_ms\n0,1,1\n0,2,2\n"
        with self.assertRaisesRegex(ValueError, "duplicate trials"):
            process_p50(raw, 2)
