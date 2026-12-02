"""Summarize HTTP request receipts from the local JSONL telemetry export."""

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path

from .assemble_development import write_json
from .task_health import parse_since, precise_stats, utc
from .telemetry import REQUEST_ROUTES, http_failure_code


def summarize(path, *, since=None):
    counts, statuses, failures = Counter(), Counter(), Counter()
    latency = defaultdict(list)
    failures_by_route = defaultdict(Counter)
    request_count = undated = excluded = invalid = without_status = 0
    incomplete_tail = False
    start_ns = round(since * 1_000_000_000) if since is not None else None

    with path.open("rb") as source:
        remaining = os.fstat(source.fileno()).st_size
        while remaining:
            line = source.readline(remaining)
            remaining -= len(line)
            if not line.endswith(b"\n"):
                incomplete_tail = True
                break
            try:
                row = json.loads(line)
            except ValueError:
                invalid += 1
                continue
            if not isinstance(row, dict) or row.get("name") != "service.request":
                continue
            ended = row.get("ended_unix_ns")
            dated = type(ended) is int and ended > 0
            undated += not dated
            if start_ns is not None and (not dated or ended < start_ns):
                excluded += 1
                continue
            attrs = row.get("attributes")
            if not isinstance(attrs, dict):
                invalid += 1
                continue
            request_count += 1
            candidate = attrs.get("route")
            route = candidate if isinstance(candidate, str) and candidate in REQUEST_ROUTES else "unmatched"
            counts[route] += 1
            duration = row.get("duration_ms")
            if type(duration) in {float, int} and math.isfinite(duration) and duration >= 0:
                latency[route].append(duration)
            status = attrs.get("http_status")
            if type(status) is not int or not 100 <= status < 600:
                without_status += 1
                continue
            statuses[str(status)] += 1
            if status >= 400:
                code = http_failure_code(attrs["failure_code"]) if "failure_code" in attrs else "unclassified"
                failures[code] += 1
                failures_by_route[route][code] += 1

    return {"since_utc": utc(since) if since is not None else None, "request_spans": request_count,
            "http_statuses": dict(statuses), "failure_codes": dict(failures), "without_http_status": without_status,
            "undated_request_spans_seen": undated, "excluded_by_window": excluded,
            "invalid_rows": invalid, "incomplete_tail": incomplete_tail,
            "routes": {route: {"request_spans": count, "failure_codes": dict(failures_by_route[route]),
                               "request_duration": precise_stats(latency[route])} for route, count in counts.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spans", required=True, type=Path)
    parser.add_argument("--since", type=parse_since, help="Earliest completed span time, including timezone")
    parser.add_argument("--output", type=Path, help="Write to a new file instead of standard output")
    args = parser.parse_args()
    try:
        report = summarize(args.spans, since=args.since)
        if args.output is not None:
            write_json(args.output, report)
        else:
            print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    except (OSError, ValueError):
        parser.exit(2, "Request health report failed. Check the local span file, observation window and output path.\n")


if __name__ == "__main__":
    main()
