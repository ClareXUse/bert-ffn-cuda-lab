import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from profile_utils import kernel_summary


class ProfileSummaryTests(unittest.TestCase):
    def test_only_kernel_durations_are_counted(self):
        trace = {"traceEvents": [
            {"name": "gemm", "cat": "kernel", "ph": "X", "dur": 10},
            {"name": "gemm", "cat": "kernel", "ph": "X", "dur": 20},
            {"name": "ffn", "cat": "gpu_user_annotation", "ph": "X", "dur": 1000},
            {"name": "aten::mm", "cat": "cpu_op", "ph": "X", "dur": 500}]}
        result = kernel_summary(trace)
        self.assertEqual(result["total_kernel_us"], 30)
        self.assertEqual(result["kernels"][0]["calls"], 2)


if __name__ == "__main__":
    unittest.main()
