"""Summarize queue, outcome and wall-clock evidence from a local task store."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from itertools import groupby
import json
import math
from pathlib import Path
import sqlite3
from statistics import median
import time

from .assemble_development import write_json
from .observability import OUTCOMES, error_code
from .task_store import QUEUE_WAIT_TIMEOUT, TERMINAL


TERMINAL_EVENTS = {"finished", "cancelled", "source_changed", QUEUE_WAIT_TIMEOUT}
EVENTS = ("dispatch_requested", "started", "resumed", "worker_error", "model_retry_scheduled", *sorted(TERMINAL_EVENTS))
TIMINGS = ("dispatch_to_first_start", "dispatch_to_queue_timeout", "first_start_to_terminal", "created_to_terminal")


def precise_stats(values):
    values = sorted(values)
    return {"count": len(values), "p50_ms": round(median(values), 3) if values else None,
            "p95_ms": round(values[math.ceil(.95 * len(values)) - 1], 3) if values else None}


def safe_reason(value):
    return value if isinstance(value, str) and value in OUTCOMES | {QUEUE_WAIT_TIMEOUT} else error_code(value)


def observe(db_path, *, since=None, clock=time.time):
    states, reasons, worker_errors = Counter(), Counter(), Counter()
    measurements = {name: [] for name in TIMINGS}
    invalid_intervals = 0
    resumed_tasks = resume_attempts = terminal_without_event = 0
    scheduled_retries = waiting_retries = 0

    def interval(name, begin, end):
        nonlocal invalid_intervals
        if begin is not None and end is not None:
            duration = (end - begin) * 1000
            if math.isfinite(duration) and duration >= 0:
                measurements[name].append(duration)
            else:
                invalid_intervals += 1

    uri = db_path.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        has_queue = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_queue'").fetchone() is not None
        snapshot = clock()
        start = snapshot - 3600 if since is None else since
        if not math.isfinite(start) or start > snapshot:
            raise ValueError("The observation start must be at or before the snapshot")
        queue_depth = db.execute("SELECT count(*) FROM task_queue").fetchone()[0] if has_queue else None
        queue_column = "q.task IS NOT NULL" if has_queue else "NULL"
        queue_join = "LEFT JOIN task_queue q ON q.task=t.id" if has_queue else ""
        event_params = ",".join("?" for _ in EVENTS)
        rows = db.execute(f"""
            WITH registration AS (
                SELECT task, min(at) AS created FROM task_events WHERE kind='created' GROUP BY task
            )
            SELECT t.id, t.status, r.created, {queue_column} AS enqueued, e.at, e.kind, e.detail
            FROM registration r JOIN tasks t ON t.id=r.task
            {queue_join}
            LEFT JOIN task_events e ON e.task=t.id AND e.kind IN ({event_params})
            WHERE r.created BETWEEN ? AND ?
            ORDER BY t.id, e.seq
            """, (*EVENTS, start, snapshot))
        for _, group in groupby(rows, key=lambda row: row["id"]):
            history = list(group)
            task = history[0]
            dispatch = first_start = terminal_time = None
            terminal_reason = None
            resumes = 0
            had_attempt = False
            waiting_for_model_retry = False
            for event in history:
                kind, timestamp = event["kind"], event["at"]
                if kind == "dispatch_requested":
                    dispatch = timestamp
                    had_attempt = True
                elif kind == "started" and first_start is None:
                    first_start = timestamp
                    had_attempt = True
                    interval("dispatch_to_first_start", dispatch, first_start)
                elif kind == "resumed":
                    resumes += 1
                    had_attempt = True
                    waiting_for_model_retry = False
                elif kind == "model_retry_scheduled":
                    scheduled_retries += 1
                    waiting_for_model_retry = True
                elif kind == "worker_error":
                    worker_errors[error_code(json.loads(event["detail"]).get("code"))] += 1
                    had_attempt = True
                elif kind in TERMINAL_EVENTS:
                    terminal_time = timestamp
                    terminal_reason = safe_reason(json.loads(event["detail"]).get("reason")) if kind == "finished" else kind
            status = task["status"]
            if status == "queued" and task["enqueued"] and waiting_for_model_retry:
                waiting_retries += 1
            if status in TERMINAL:
                reasons[terminal_reason or "unknown"] += 1
                terminal_without_event += terminal_time is None
                interval("created_to_terminal", task["created"], terminal_time)
                interval("first_start_to_terminal", first_start, terminal_time)
                if terminal_reason == QUEUE_WAIT_TIMEOUT:
                    interval("dispatch_to_queue_timeout", dispatch, terminal_time)
            if status == "queued" and not task["enqueued"]:
                status = "waiting_for_retry" if had_attempt else "registered"
            states[status if status in TERMINAL | {"registered", "queued", "running", "waiting_for_retry"} else "unknown"] += 1
            resumed_tasks += resumes > 0
            resume_attempts += resumes
    return {"since_utc": utc(start), "snapshot_utc": utc(snapshot), "registered_tasks": sum(states.values()),
            "queue_depth_all_tasks": queue_depth, "states": dict(states), "terminal_reasons": dict(reasons),
            "worker_errors": dict(worker_errors), "resumed_tasks": resumed_tasks, "resume_attempts": resume_attempts,
            "automatic_model_retries_scheduled": scheduled_retries, "automatic_model_retries_waiting": waiting_retries,
            "terminal_without_event": terminal_without_event, "invalid_clock_intervals": invalid_intervals,
            "timings": {name: precise_stats(values) for name, values in measurements.items()}}


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def parse_since(value):
    try:
        date = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise argparse.ArgumentTypeError("Use an ISO 8601 timestamp with a timezone") from None
    if date.utcoffset() is None:
        raise argparse.ArgumentTypeError("Include a timezone in the observation start")
    return date.timestamp()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--since", type=parse_since, help="Earliest task creation time (default: one hour ago)")
    parser.add_argument("--output", type=Path, help="Write to a new file instead of standard output")
    args = parser.parse_args()
    try:
        report = observe(args.store, since=args.since)
        if args.output:
            write_json(args.output, report)
        else:
            print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    except (sqlite3.Error, OSError, ValueError):
        parser.exit(2, "Task health report failed. Check the local store, observation window and output path.\n")


if __name__ == "__main__":
    main()
