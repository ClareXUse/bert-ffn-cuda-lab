import importlib.util
import math
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("summarize", Path(__file__).parents[1] / "scripts/summarize.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SummaryTests(unittest.TestCase):
    def test_nearest_rank_and_throughput(self):
        rows = [dict(scope="ffn", dtype="float32", batch="2", sequence="10", round="0",
                     gpu_ms=str(i), wall_ms=str(2*i), repeat_max_abs="0") for i in range(1, 51)]
        result = module.summarize(rows)[0]
        self.assertEqual(result["gpu_p50_ms"], 25)
        self.assertEqual(result["gpu_p95_ms"], 48)
        self.assertEqual(result["gpu_tokens_per_s"], 800)
        self.assertEqual(result["samples"], 50)

    def test_invalid_latency_rejected(self):
        for values in ([0], [-1], [math.nan], [math.inf], []):
            with self.assertRaises(ValueError):
                module.percentile(values, .5)


if __name__ == "__main__":
    unittest.main()
