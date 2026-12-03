import unittest

from agent.http_metrics import RequestMetrics
from agent.http_metrics_probe import sample


class HttpMetricsTests(unittest.TestCase):
    def test_cumulative_buckets_and_a_request_ending_before_headers(self):
        metrics = RequestMetrics()
        route = "/v1/tools/{name}"
        metrics.begin(route)
        metrics.headers(route, "POST", "200", None, .005)
        metrics.finish(route, "POST", True, .015)
        metrics.begin(route)
        metrics.finish(route, "POST", False, .02)
        text = metrics.render()
        self.assertEqual(sample(text, "profiler_http_response_start_seconds_bucket", route=route, le="0.001"), 0)
        self.assertEqual(sample(text, "profiler_http_response_start_seconds_bucket", route=route, le="0.005"), 1)
        self.assertEqual(sample(text, "profiler_http_response_start_seconds_bucket", route=route, le="+Inf"), 1)
        self.assertEqual(sample(text, "profiler_http_request_duration_seconds_count", route=route), 2)
        self.assertAlmostEqual(sample(text, "profiler_http_request_duration_seconds_sum", route=route), .035)
        self.assertEqual(sample(text, "profiler_http_requests_total", route=route, method="POST", status="none"), 1)
        self.assertEqual(sample(text, "profiler_http_in_flight", route=route), 0)
