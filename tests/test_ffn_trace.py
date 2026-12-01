import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_ffn_trace import analyze


class FFNTraceTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            dict(ph="X", cat="user_annotation", name="bert.layer.0.ffn", pid=1, tid=1, ts=10, dur=10),
            dict(ph="X", cat="cuda_runtime", name="cudaLaunchKernel", pid=1, tid=1, ts=12, dur=1,
                 args={"correlation": 7, "External id": 8}),
            # Asynchronous GPU execution is deliberately outside the CPU range.
            dict(ph="X", cat="kernel", name="gemm", pid=0, tid=7, ts=100, dur=4,
                 args={"correlation": 7, "External id": 8}),
        ]

    def check(self):
        return analyze({"traceEvents": self.events}, expected_layers=1, repeats=1)

    def test_async_kernel_attributed_by_launch(self):
        result = self.check()
        self.assertEqual(result["ffn_kernel_us"], 4)
        self.assertEqual(result["layers"][0]["kernel_count"], 1)

    def test_driver_launch_attributed_outside_cpu_range(self):
        self.events[1].update(cat="cuda_driver", name="cuLaunchKernel")
        result = self.check()
        self.assertEqual(result["ffn_kernel_us"], 4)
        self.assertEqual(result["layers"][0]["kernel_count"], 1)

    def test_runtime_driver_collision_rejected(self):
        driver = copy.deepcopy(self.events[1])
        driver.update(cat="cuda_driver", name="cuLaunchKernel")
        self.events.append(driver)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.check()

    def test_non_ffn_kernel_only_in_denominator(self):
        launch = copy.deepcopy(self.events[1]); launch["ts"] = 30
        launch["args"]["correlation"] = 9
        kernel = copy.deepcopy(self.events[2]); kernel["dur"] = 6
        kernel["args"]["correlation"] = 9
        self.events.extend([launch, kernel])
        self.assertEqual(self.check()["ffn_share_of_kernel_sum"], .4)

    def test_missing_correlation_rejected(self):
        self.events[2]["args"]["correlation"] = 99
        with self.assertRaisesRegex(ValueError, "correlation"):
            self.check()

    def test_wrong_thread_not_attributed(self):
        self.events[1]["tid"] = 2
        with self.assertRaisesRegex(ValueError, "Missing CUDA"):
            self.check()

    def test_missing_layer_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing layers"):
            analyze({"traceEvents": self.events}, expected_layers=2, repeats=1)

    def test_ambiguous_launch_rejected(self):
        self.events.append(copy.deepcopy(self.events[1]))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.check()


if __name__ == "__main__":
    unittest.main()
