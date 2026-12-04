"""Pause and drain a local task store before deploying a new service version."""

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import time

from .task_backup import readonly
from .task_store import BUSY_WAIT_SECONDS


def supported(db):
    return db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='task_admission'").fetchone() is not None


def set_paused(path, paused):
    uri = path.resolve(strict=True).as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True, timeout=BUSY_WAIT_SECONDS)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if not supported(db):
            raise ValueError("The task store does not support admission control")
        if paused:
            db.execute("INSERT OR IGNORE INTO task_admission VALUES (1, ?)", (time.time(),))
        else:
            db.execute("DELETE FROM task_admission WHERE singleton=1")


def status(path):
    with closing(readonly(path.resolve(strict=True))) as db:
        db.execute("BEGIN")
        if not supported(db):
            raise ValueError("The task store does not support admission control")
        paused = db.execute("SELECT 1 FROM task_admission WHERE singleton=1").fetchone() is not None
        queue = db.execute("SELECT COUNT(*) FROM task_queue").fetchone()[0]
        now = time.time()
        active = db.execute("SELECT COUNT(*) FROM tasks WHERE status='running' AND lease_until>?", (now,)).fetchone()[0]
        manual = db.execute("""
            SELECT COUNT(*) FROM tasks t LEFT JOIN task_queue q ON q.task=t.id
            WHERE q.task IS NULL AND t.status IN ('queued','running')
            AND (t.status='queued' OR t.lease_until IS NULL OR t.lease_until<=?)
        """, (now,)).fetchone()[0]
    return {"paused": paused, "queue_depth": queue, "active_leases": active, "manual_tasks": manual,
            "drained": paused and queue == 0 and active == 0}


def wait_for_drain(path, seconds):
    deadline = time.monotonic() + seconds
    while True:
        report = status(path)
        remaining = deadline - time.monotonic()
        if report["drained"] or remaining <= 0:
            return report
        time.sleep(min(.2, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("operation", choices=("close", "status", "open"))
    parser.add_argument("--wait-seconds", type=float, default=0, help="Wait up to this duration after closing admission")
    args = parser.parse_args()
    if (not math.isfinite(args.wait_seconds) or args.wait_seconds < 0
        or (args.wait_seconds and args.operation != "close")):
        parser.error("Use a finite nonnegative wait only with close.")
    try:
        if args.operation != "status":
            set_paused(args.store, args.operation == "close")
        report = wait_for_drain(args.store, args.wait_seconds) if args.wait_seconds else status(args.store)
    except (OSError, ValueError, sqlite3.Error):
        parser.exit(2, "Check the existing task store and its admission-control schema.\n")
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 3 if args.wait_seconds and not report["drained"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
