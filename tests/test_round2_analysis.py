import unittest
from scripts.round2_analysis import timing_summary,trace_gaps


class Round2AnalysisTests(unittest.TestCase):
    def test_paired_clock_overhead_is_not_difference_of_marginal_medians(self):
        rows=[dict(trial=0,gpu_ms=1,wall_ms=101),dict(trial=1,gpu_ms=2,wall_ms=3),
              dict(trial=2,gpu_ms=100,wall_ms=102)]
        out=timing_summary(rows)
        self.assertEqual(out['paired_wall_minus_event_p50_ms'],2)
        self.assertNotEqual(out['wall_p50_ms']-out['gpu_p50_ms'],2)

    def test_missing_or_duplicate_trials_rejected(self):
        with self.assertRaises(ValueError):timing_summary([dict(trial=1,gpu_ms=1,wall_ms=2)])

    def test_signed_clock_anomalies_preserved(self):
        out=timing_summary([dict(trial=0,gpu_ms=2,wall_ms=1),dict(trial=1,gpu_ms=3,wall_ms=2)])
        self.assertEqual(out['paired_wall_minus_event_p50_ms'],-1)
        self.assertEqual(out['event_exceeds_wall_by_0_1ms'],2)

    def test_overlapping_kernels_counted_once(self):
        events=[dict(cat='kernel',ph='X',ts=t,dur=d,args={'device':0}) for t,d in [(0,10),(5,10),(20,5)]]
        out=trace_gaps({'traceEvents':events})
        self.assertEqual(out['kernel_span_us'],25)
        self.assertEqual(out['kernel_union_us'],20)
        self.assertEqual(out['gaps_within_kernel_span_us'],5)

    def test_cpu_only_trace_rejected(self):
        with self.assertRaises(ValueError):trace_gaps({'traceEvents':[dict(cat='cpu_op',ph='X',ts=0,dur=10)]})

    def test_multidevice_union_rejected(self):
        events=[dict(cat='kernel',ph='X',ts=0,dur=5,args={'device':i}) for i in [0,1]]
        with self.assertRaises(ValueError):trace_gaps({'traceEvents':events})
