import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent.request_health import summarize
from agent.span_files import SegmentedSpans, segment_paths


def request_line(status=200):
    return json.dumps({"name": "service.request", "attributes": {"route": "/health", "http_status": status},
                       "ended_unix_ns": 1000000000, "duration_ms": 2}).encode() + b"\n"


class SegmentedSpansTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "spans.jsonl"
        self.line = request_line()

    def test_retention_and_restart_preserve_only_managed_segments(self):
        self.path.write_bytes(self.line)
        other = self.path.with_name(self.path.name + ".segment-not-managed")
        other.write_bytes(b"outside the managed set\n")
        with SegmentedSpans(self.path, len(self.line) * 2, 2) as output:
            for _ in range(7):
                output.append_record(self.line)
        before = segment_paths(self.path)
        self.assertEqual([path.stat().st_size for path in before], [len(self.line)*2, len(self.line)])
        with SegmentedSpans(self.path, len(self.line) * 2, 2) as output:
            output.append_record(self.line)
        self.assertEqual(segment_paths(self.path), before)
        self.assertEqual(summarize(self.path, segments=True)["request_spans"], 4)
        self.assertEqual(summarize(self.path)["request_spans"], 1)
        self.assertEqual(other.read_bytes(), b"outside the managed set\n")

    def test_incomplete_segment_is_not_appended_after_restart(self):
        with SegmentedSpans(self.path, len(self.line) * 3, 3) as output:
            output.append_record(self.line)
        first, = segment_paths(self.path)
        partial = self.line + b"{part"
        first.write_bytes(partial)
        with SegmentedSpans(self.path, len(self.line) * 3, 3) as output:
            output.append_record(request_line(503))
        self.assertEqual(first.read_bytes(), partial)
        report = summarize(self.path, segments=True)
        self.assertEqual(report["http_statuses"], {"200": 1, "503": 1})
        self.assertEqual(report["segments_read"], 2)
        self.assertTrue(report["incomplete_tail"])

    def test_oversize_and_locked_archive_preserve_size_bound(self):
        with SegmentedSpans(self.path, len(self.line), 1) as output:
            output.append_record(self.line)
            with self.assertRaisesRegex(ValueError, "span exceeds"):
                output.append_record(self.line * 2)
            original, = segment_paths(self.path)
            with patch.object(Path, "unlink", side_effect=PermissionError), self.assertRaises(PermissionError):
                output.append_record(self.line)
            self.assertEqual(original.read_bytes(), self.line)
            output.append_record(self.line)
        current, = segment_paths(self.path)
        self.assertNotEqual(current, original)
        self.assertEqual(current.read_bytes(), self.line)

    def test_report_marks_a_segment_deleted_after_listing(self):
        with SegmentedSpans(self.path, len(self.line), 2) as output:
            output.append_record(self.line)
            output.append_record(self.line)
        stale, active = segment_paths(self.path)
        stale.unlink()
        with patch("agent.request_health.segment_paths", return_value=[stale, active]):
            report = summarize(self.path, segments=True)
        self.assertEqual(report["segments_listed"], 2)
        self.assertEqual(report["segments_read"], 1)
        self.assertEqual(report["segments_missing_during_read"], 1)
        self.assertEqual(report["request_spans"], 1)

    def test_exporter_sink_discards_oversize_span_and_resumes_writes(self):
        target = SegmentedSpans(self.path, len(self.line), 2)
        with target.open("a", encoding="utf-8", newline="\n") as output:
            with self.assertLogs("agent.span_files", "WARNING") as logs:
                self.assertEqual(output.write("private over-size data" * 20), 0)
                self.assertEqual(output.write("private over-size data" * 20), 0)
            self.assertEqual(len(logs.output), 1)
            self.assertNotIn("private", logs.output[0])
            self.assertEqual(output.write(self.line.decode()), len(self.line))
        self.assertEqual(summarize(self.path, segments=True)["request_spans"], 1)
