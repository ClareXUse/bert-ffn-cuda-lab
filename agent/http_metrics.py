"""Per-process Prometheus metrics for the bounded set of loopback HTTP routes."""

from bisect import bisect_left
from collections import Counter, defaultdict


SECONDS = (.001, .005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 15, 30)


class Histogram:
    def __init__(self):
        self.buckets = [0] * (len(SECONDS) + 1)
        self.seconds = 0.0

    def observe(self, seconds):
        self.buckets[bisect_left(SECONDS, seconds)] += 1
        self.seconds += seconds

    def samples(self, name, route):
        cumulative = 0
        for bound, count in zip((*SECONDS, "+Inf"), self.buckets):
            cumulative += count
            yield f'{name}_bucket{{route="{route}",le="{bound}"}} {cumulative}'
        yield f'{name}_count{{route="{route}"}} {cumulative}'
        yield f'{name}_sum{{route="{route}"}} {self.seconds:.9f}'


class RequestMetrics:
    def __init__(self):
        self.responses = Counter()
        self.failures = Counter()
        self.in_flight = Counter()
        self.response_start = defaultdict(Histogram)
        self.lifetime = defaultdict(Histogram)

    def begin(self, route):
        self.in_flight[route] += 1

    def headers(self, route, method, status, failure, seconds):
        self.responses[route, method, status] += 1
        if failure is not None:
            self.failures[route, failure] += 1
        self.response_start[route].observe(seconds)

    def finish(self, route, method, sent_headers, seconds):
        if not sent_headers:
            self.responses[route, method, "none"] += 1
        self.lifetime[route].observe(seconds)
        self.in_flight[route] -= 1

    def render(self):
        # The HTTP middleware supplies only fixed route/method values and allowlisted failure codes.
        lines = [
            "# HELP profiler_http_requests_total Requests that sent response headers or ended before headers.",
            "# TYPE profiler_http_requests_total counter",
        ]
        lines.extend(f'profiler_http_requests_total{{route="{route}",method="{method}",status="{status}"}} {count}'
                     for (route, method, status), count in sorted(self.responses.items()))
        lines.extend((
            "# HELP profiler_http_failures_total HTTP errors by classified service response.",
            "# TYPE profiler_http_failures_total counter",
        ))
        lines.extend(f'profiler_http_failures_total{{route="{route}",reason="{reason}"}} {count}'
                     for (route, reason), count in sorted(self.failures.items()))
        lines.extend((
            "# HELP profiler_http_in_flight Requests that have entered the service and have not ended.",
            "# TYPE profiler_http_in_flight gauge",
        ))
        lines.extend(f'profiler_http_in_flight{{route="{route}"}} {count}' for route, count in sorted(self.in_flight.items()))
        for name, help_text, values in (
            ("profiler_http_response_start_seconds", "Elapsed time in the service before response headers.", self.response_start),
            ("profiler_http_request_duration_seconds", "Full service lifetime of completed requests.", self.lifetime),
        ):
            lines.extend((f"# HELP {name} {help_text}", f"# TYPE {name} histogram"))
            for route, histogram in sorted(values.items()):
                lines.extend(histogram.samples(name, route))
        return "\n".join(lines) + "\n"
