"""CPU optimization correctness and statistics at the independent-run level."""
import ctypes
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from coursework.week04 import efficiency, lab
from coursework.week04.audit_results import reference_buffers


class EfficiencyStatisticsTest(unittest.TestCase):
    def test_aggregate_keeps_paired_runs_and_reports_regressions(self):
        runs = {}
        for i, (original, rows) in enumerate(((10, 20), (100, 50), (1000, 500)), 1):
            for variant, wall in (("original", original), ("rows", rows)):
                runs[(i, variant)] = {case: {path: {"wall_p50_ns": wall, "wall_p95_ns": wall * 2,
                                                    "max_shard_kernel_p50_ns": None if path == "transport" else wall / 2}
                                             for path in lab.PATHS} for case in ("decode", "prefill", "long", "tail")}
        result = efficiency.aggregate(runs)["decode"]["serial"]
        self.assertEqual(result["original"]["run_p50_ns"], [10, 100, 1000])
        self.assertEqual(result["original"]["median_run_p50_ns"], 100)
        self.assertEqual(result["paired_p50_original_over_rows"], [.5, 2, 2])
        self.assertEqual(result["improved_rounds"], 2)
        self.assertEqual(result["rows"]["equivalent_tokens_per_second"], 20000000)

    def test_schedule_has_one_fresh_run_per_variant_per_round(self):
        schedule = efficiency.order()
        self.assertEqual(len({item["directory"] for item in schedule}), 6)
        self.assertEqual(schedule, efficiency.order())
        for number in range(1, 4):
            self.assertEqual({r["variant"] for r in schedule if r["round"] == number}, {"original", "rows"})


@unittest.skipUnless(sys.platform in ("linux", "darwin") and shutil.which("c++"),
                     "native CPU optimization checks require Linux/macOS C++17; use WSL on Windows")
class RowLoopNativeTest(unittest.TestCase):
    def test_row_loop_matches_task_guards_and_invalid_abi(self):
        with tempfile.TemporaryDirectory(prefix="week04-rows-check-") as temp:
            library = Path(temp) / ("rows.dylib" if sys.platform == "darwin" else "rows.so")
            shared = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
            source = Path(efficiency.__file__).with_name("row_wrapper.cpp")
            subprocess.run(["c++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", *shared,
                            str(source), "-o", str(library)], check=True, capture_output=True, timeout=30)
            loaded = ctypes.CDLL(str(library))
            kernel = loaded.fused_bias_relu
            pointer = ctypes.POINTER(ctypes.c_float)
            kernel.argtypes = (pointer, pointer, pointer, ctypes.c_int, ctypes.c_int)
            kernel.restype = ctypes.c_int
            for tokens, hidden, workers in ((1, 768, 2), (64, 768, 2), (256, 1024, 2), (7, 769, 3)):
                x, bias, expected = reference_buffers(tokens, hidden, sys.byteorder)
                outputs = []
                for part in lab.shards(x, bias, tokens, hidden, workers):
                    n = part.tokens * hidden
                    values = (ctypes.c_float * n).from_buffer_copy(part.values)
                    b = (ctypes.c_float * hidden).from_buffer_copy(part.bias)
                    guarded = (ctypes.c_float * (n + 2))()
                    guarded[0], guarded[-1] = -12345, 12345
                    output = ctypes.cast(ctypes.byref(guarded, 4), pointer)
                    self.assertEqual(kernel(values, b, output, n, hidden), 0)
                    self.assertEqual((guarded[0], guarded[-1]), (-12345, 12345))
                    outputs.append(ctypes.string_at(output, n * 4))
                self.assertEqual(b"".join(outputs), expected)
            one, out = (ctypes.c_float * 1)(1), (ctypes.c_float * 1)(12345)
            for args in ((None, one, out, 1, 1), (one, None, out, 1, 1), (one, one, None, 1, 1),
                         (one, one, out, 0, 1), (one, one, out, -1, 1), (one, one, out, 1, 0),
                         (one, one, out, 1, -1), (one, one, out, 1, 2), (one, one, out, (1 << 31) - 127, 1)):
                self.assertEqual(kernel(*args), 1)
                self.assertEqual(out[0], 12345)


if __name__ == "__main__":
    unittest.main()
