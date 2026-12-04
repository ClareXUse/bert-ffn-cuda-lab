import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from agent.trace_window_audit import audit_trace, inspect_events


def event(category, name, start, duration, *, pid=1, tid=2, key=None):
    args = {} if key is None else {"correlation": key, "External id": key + 100}
    return {"ph": "X", "cat": category, "name": name, "ts": start, "dur": duration,
            "pid": pid, "tid": tid, "args": args}


class TraceWindowAuditTests(unittest.TestCase):
    def test_host_range_tracks_launches_instead_of_timestamp_overlap(self):
        rows = [
            event("Trace", "PyTorch Profiler (0)", 0, 22),
            event("user_annotation", "ProfilerStep#2", 1, 21),
            event("user_annotation", "selected", 2, 7),
            event("user_annotation", "selected", 4, 0),
            event("user_annotation", "selected", 2, 6, tid=6),
            event("cuda_runtime", "cudaLaunchKernel", 3, 1, key=1),
            event("cuda_driver", "cuLaunchKernel_ptsz", 4, 1, key=2),
            event("cuda_runtime", "cudaLaunchKernel", 9, 1, key=3),
            event("cuda_runtime", "cudaLaunchKernel", 5, 1, tid=5, key=4),
            event("kernel", "overlap", 6, 5, key=1),
            event("kernel", "after host range", 10, 13, key=2),
            event("kernel", "launch exactly on the host end", 17, 1, key=3),
            event("kernel", "different host thread", 18, 1, key=4),
        ]
        result = inspect_events({"traceEvents": rows}, "selected")
        self.assertEqual(result["recorded_events"]["profiler_step_markers"], 1)
        self.assertEqual(result["kernel_linkage"]["linked"], 4)
        self.assertEqual(result["host_range"], {
            "status": "observed", "name": "selected", "instances": 3, "zero_duration_instances": 1,
            "linked_kernels": 2, "linked_kernel_intervals_overlapping_host_range": 1,
            "linked_kernels_starting_at_or_after_host_range_end": 1, "linked_kernels_ending_after_host_range": 2,
        })
        self.assertEqual(result["capture_window"]["kernel_intervals_crossing_end"], 1)
        self.assertEqual(result["capture_window"]["kernel_window"], {
            "first_start_from_capture_start_us": 6, "last_end_from_capture_start_us": 23,
        })

    def test_unproved_links_and_ambiguous_ranges_are_explicit(self):
        rows = [
            event("Trace", "PyTorch Profiler (0)", 0, 12),
            event("Trace", "PyTorch Profiler (1)", 12, 12),
            event("user_annotation", "selected", 0, 9),
            event("user_annotation", "selected", 2, 6),
            event("cuda_runtime", "cudaLaunchKernel", 2, 1, key=1),
            event("cuda_runtime", "cudaLaunchKernel", 3, 1, tid=6, key=1),
            event("cuda_runtime", "cudaLaunchKernel", 8, 1, key=2),
            event("cuda_runtime", "cudaDeviceSynchronize", 2, 1, key=3),
            event("kernel", "ambiguous", 9, 1, key=1),
            event("kernel", "before launch", 7, 1, key=2),
            event("kernel", "not attached to a launch", 9, 1, key=3),
            event("kernel", "missing external ID", 10, 1),
        ]
        result = inspect_events({"traceEvents": rows}, "selected")
        self.assertEqual(result["capture_window"], {"status": "ambiguous", "markers": 2})
        self.assertEqual(result["recorded_events"]["recognized_launches"], 3)
        self.assertEqual(result["kernel_linkage"], {
            "linked": 0, "missing_identity": 1, "no_launch": 1, "ambiguous_launch": 1,
            "kernel_starts_before_launch": 1, "recognized_launches_without_linked_kernel": 3,
        })
        self.assertEqual(result["host_range"]["status"], "overlapping_ranges_on_host_thread")
        self.assertNotIn("linked_kernels", result["host_range"])

    def test_digest_is_of_the_exact_uncompressed_bytes(self):
        rows = [event("cpu_op", "cpu-only", 2, 3)]
        raw = json.dumps({"traceEvents": rows}).encode()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.gz"
            path.write_bytes(gzip.compress(raw))
            digest = sha256(raw).hexdigest()
            result = audit_trace(path, expected_sha256=digest)
            self.assertEqual(result["trace_sha256"], digest)
            self.assertNotEqual(result["trace_sha256"], result["input_sha256"])
            self.assertEqual(result["capture_window"], {"status": "missing", "markers": 0})
            self.assertEqual(result["recorded_events"]["cpu_ops"], 1)
            with self.assertRaisesRegex(ValueError, "differs from the expected digest"):
                audit_trace(path, expected_sha256="a" * 64)

    def test_rejects_malformed_selected_intervals(self):
        for value in (b"-1", b"true", b"NaN", b'"0"'):
            with self.subTest(duration=value), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "trace.json"
                path.write_bytes(b'{"traceEvents":[{"ph":"X","cat":"kernel","ts":10,"dur":' + value + b"}]}")
                with self.assertRaises(ValueError):
                    audit_trace(path)


if __name__ == "__main__":
    unittest.main()
