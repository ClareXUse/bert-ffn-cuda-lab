import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.request_health import summarize


class RequestHealthTests(unittest.TestCase):
    def test_summary_handles_legacy_time_window_and_private_values(self):
        route = "/v1/tasks/{id}/resume"

        def span(attrs, **extra):
            return {"name": "service.request", "attributes": attrs, "duration_ms": 2, **extra}

        with TemporaryDirectory() as folder:
            path = Path(folder) / "spans.jsonl"
            rows = [
                span({"route": route, "http_status": 429}),
                span({"route": route, "http_status": 429, "failure_code": "session_queue_full", "response_start_ms": 0.8},
                     ended_unix_ns=3_000_000_000),
                span({"route": "private path", "http_status": 503, "failure_code": "private code"}, ended_unix_ns=4_000_000_000),
                span({"route": route, "response_start_ms": 300}, ended_unix_ns=5_000_000_000, duration_ms=-1),
                {"name": "agent.task", "attributes": {"task.id": "private marker"}},
            ]
            path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows) + b"{broken}\n{partial")
            all_rows = summarize(path)
            self.assertEqual(all_rows["request_spans"], 4)
            self.assertEqual(all_rows["http_statuses"], {"429": 2, "503": 1})
            self.assertEqual(all_rows["failure_codes"], {"unclassified": 1, "session_queue_full": 1, "other_failure": 1})
            self.assertEqual(all_rows["without_http_status"], 1)
            self.assertEqual(all_rows["undated_request_spans_seen"], 1)
            self.assertEqual(all_rows["invalid_rows"], 1)
            self.assertTrue(all_rows["incomplete_tail"])
            self.assertEqual(all_rows["routes"][route]["request_duration"], {"count": 2, "p50_ms": 2, "p95_ms": 2})
            self.assertEqual(all_rows["routes"][route]["response_start_duration"],
                             {"count": 1, "p50_ms": .8, "p95_ms": .8})
            self.assertEqual(all_rows["routes"]["unmatched"]["response_start_duration"],
                             {"count": 0, "p50_ms": None, "p95_ms": None})
            recent = summarize(path, since=3)
            self.assertEqual(recent["request_spans"], 3)
            self.assertEqual(recent["excluded_by_window"], 1)
            self.assertEqual(recent["routes"]["unmatched"]["failure_codes"], {"other_failure": 1})
            self.assertNotIn("private", json.dumps(recent))
