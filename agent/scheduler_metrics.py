"""Scrape bounded scheduler state from one read-only task-store snapshot."""

from contextlib import closing
from dataclasses import dataclass
import sqlite3

from .task_backup import readonly


STATES = ("waiting", "running", "model_backoff", "recoverable", "expired")


@dataclass(frozen=True)
class QueueSnapshot:
    counts: dict[str, int]
    oldest_wait_seconds: float
    admission_paused: bool


def classify(row, now):
    if row["lease_until"] is not None and row["lease_until"] > now:
        return "running"
    if any(deadline is not None and deadline <= now for deadline in (row["queue_deadline"], row["retry_deadline"])):
        return "expired"
    if row["status"] == "running":
        return "recoverable"
    if row["not_before"] is not None and row["not_before"] > now:
        return "model_backoff"
    return "waiting"


def read_queue(path, clock):
    try:
        with closing(readonly(path.resolve(strict=True))) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            paused = db.execute("SELECT 1 FROM task_admission WHERE singleton=1").fetchone() is not None
            now = clock()
            rows = db.execute("""
                SELECT t.status, t.lease_until, d.deadline AS queue_deadline,
                       r.not_before, r.deadline AS retry_deadline,
                       (SELECT e.at FROM task_events e WHERE e.task=q.task AND e.kind='dispatch_requested'
                        ORDER BY e.seq DESC LIMIT 1) AS dispatched_at
                FROM task_queue q JOIN tasks t ON t.id=q.task
                LEFT JOIN task_queue_deadlines d ON d.task=q.task
                LEFT JOIN task_model_retries r ON r.task=q.task
            """).fetchall()
    except (OSError, sqlite3.Error):
        return None

    counts = dict.fromkeys(STATES, 0)
    oldest = 0.
    for row in rows:
        state = classify(row, now)
        counts[state] += 1
        if state != "running" and row["dispatched_at"] is not None:
            oldest = max(oldest, now - row["dispatched_at"])
    return QueueSnapshot(counts, oldest, paused)


def render_scheduler(snapshot, *, dispatcher_running, lanes, capacity):
    prefix = "profiler_scheduler_"
    lines = []

    def gauge(name, help_text, values):
        qualified = prefix + name
        lines.extend((f"# HELP {qualified} {help_text}", f"# TYPE {qualified} gauge"))
        lines.extend(f"{qualified}{labels} {value}" for labels, value in values)

    gauge("running", "Whether this process has a live scheduler loop.", [("", int(dispatcher_running))])
    gauge("lane_in_use", "Whether this local scheduler assigned each execution lane.",
          [(f'{{lane="{lane}"}}', int(lane in lanes)) for lane in ("model", "evidence")])
    gauge("queue_capacity", "Maximum durable queue entries accepted by the local dispatcher.", [("", capacity)])
    gauge("queue_snapshot_available", "Whether the scheduler queue snapshot was read successfully.",
          [("", int(snapshot is not None))])
    if snapshot is not None:
        gauge("queue_tasks", "Durable queue entries by state, including active leases.",
              [(f'{{state="{state}"}}', snapshot.counts[state]) for state in STATES])
        gauge("oldest_wait_seconds", "Time since dispatch was requested for the oldest entry without an active lease.",
              [("", f"{snapshot.oldest_wait_seconds:.6f}")])
        gauge("admission_paused", "Whether the durable task-store admission gate is closed.",
              [("", int(snapshot.admission_paused))])
    return "\n".join(lines) + "\n"
