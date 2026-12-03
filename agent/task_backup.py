"""Create, verify and restore a consistent SQLite task-store snapshot."""

import argparse
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import time


DATABASE = "tasks.sqlite"
MANIFEST = "manifest.json"
FORMAT = "profiler-task-store-backup/1"
COUNTS = ("sessions", "tasks", "task_events", "task_queue", "task_models",
          "task_evidence_queue", "task_queue_deadlines", "task_model_retries", "task_admission")
COLUMNS = {
    "sessions": {"id", "token_hash"},
    "tasks": {"id", "owner", "idempotency_key", "request", "status", "started", "elapsed", "cancelled",
              "lease", "lease_until", "snapshot", "checkpoint", "result"},
    "task_events": {"seq", "task", "at", "kind", "detail"},
}


class BackupError(ValueError):
    pass


def readonly(path, *, immutable=False):
    suffix = "&immutable=1" if immutable else ""
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro" + suffix, uri=True, timeout=.2)


def private_file(path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")


def database_record(path):
    with closing(readonly(path, immutable=True)) as db:
        if db.execute("PRAGMA integrity_check(1)").fetchone() != ("ok",) or db.execute("PRAGMA foreign_key_check").fetchone():
            raise BackupError("Task snapshot failed SQLite integrity checks")
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        if any(not required <= {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
               for table, required in COLUMNS.items()):
            raise BackupError("The database does not contain the task store schema")
        counts = {table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in COUNTS if table in tables}
    digest = sha256()
    size = 0
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {"format": FORMAT, "bytes": size, "sha256": digest.hexdigest(), "counts": counts}


@contextmanager
def staging_snapshot(output):
    output.mkdir(mode=0o700)
    try:
        with TemporaryDirectory(prefix=".build-", dir=output) as staging:
            yield Path(staging) / DATABASE
    except Exception:
        (output / MANIFEST).unlink(missing_ok=True)
        (output / DATABASE).unlink(missing_ok=True)
        output.rmdir()
        raise


def publish_snapshot(staged, output, record):
    manifest = staged.with_name(MANIFEST)
    with private_file(manifest) as file:
        file.write((json.dumps(record, indent=2) + "\n").encode("utf-8"))
        file.flush()
        os.fsync(file.fileno())
    os.replace(staged, output / DATABASE)
    os.replace(manifest, output / MANIFEST)


def backup(database, output, *, timeout=30):
    if not math.isfinite(timeout) or not .1 <= timeout <= 300:
        raise BackupError("Snapshot timeout must be between 0.1 and 300 seconds")
    with staging_snapshot(output) as staged:
        with private_file(staged):
            pass
        deadline = time.monotonic() + timeout

        def progress(status, remaining, total):
            if remaining and time.monotonic() >= deadline:
                raise BackupError("Timed out while copying the task snapshot")

        with closing(readonly(database)) as source, closing(sqlite3.connect(staged)) as target:
            # Pin one WAL read snapshot so concurrent commits cannot restart or change the copy.
            source.execute("BEGIN")
            source.execute("SELECT count(*) FROM sqlite_schema").fetchone()
            source.backup(target, pages=128, progress=progress, sleep=.03)
            if target.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
                raise BackupError("Could not create a standalone task snapshot")
        record = database_record(staged)
        publish_snapshot(staged, output, record)
        return record


def verify(package, *, database=None):
    expected = json.loads((package / MANIFEST).read_bytes())
    actual = database_record(package / DATABASE if database is None else database)
    if expected != actual:
        raise BackupError("Task snapshot differs from its manifest")
    return actual


def restore(package, output):
    siblings = (output, *(output.with_name(output.name + suffix) for suffix in ("-wal", "-shm", "-journal")))
    if any(os.path.lexists(path) for path in siblings):
        raise BackupError("Choose a new restore path without SQLite sidecar files")
    with TemporaryDirectory(prefix=".task-restore-", dir=output.parent) as directory:
        staged = Path(directory) / DATABASE
        with (package / DATABASE).open("rb") as source, private_file(staged) as target:
            shutil.copyfileobj(source, target)
            target.flush()
            os.fsync(target.fileno())
        record = verify(package, database=staged)
        # A hard link publishes the checked file without replacing an existing task store.
        os.link(staged, output)
        return record


def covered_checkpoint(checkpoint, result, status):
    if not isinstance(checkpoint, str) or not isinstance(result, str):
        return False
    try:
        pending, finished = json.loads(checkpoint), json.loads(result)
    except (ValueError, RecursionError):
        return False
    if not isinstance(pending, dict) or not isinstance(finished, dict):
        return False
    answer = finished.get("answer")
    return (isinstance(answer, dict) and answer.get("status") == status
            and pending.get("next_node") == "__end__" and pending.get("stop_reason") == finished.get("stop_reason") == status
            and isinstance(pending.get("trace"), list) and pending["trace"] == finished.get("trace")
            and type(pending.get("tool_calls")) is int and pending["tool_calls"] == finished.get("tool_calls"))


def prune_covered_checkpoints(staged):
    from .task_store import REUSABLE_RESULTS

    counts = {"examined_terminal_checkpoints": 0, "cleared_terminal_checkpoints": 0,
              "retained_mismatched_checkpoints": 0, "checkpoint_payload_bytes_removed": 0}
    statuses = sorted(REUSABLE_RESULTS)
    slots = ",".join("?" for _ in statuses)
    with closing(sqlite3.connect(staged)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        has_queue = db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='task_queue'").fetchone()
        queue_guard = "AND NOT EXISTS (SELECT 1 FROM task_queue q WHERE q.task=t.id)" if has_queue else ""
        query = f"""SELECT id,status,checkpoint,result FROM tasks t WHERE id>? AND status IN ({slots})
                    AND checkpoint IS NOT NULL AND result IS NOT NULL AND lease IS NULL AND lease_until IS NULL
                    {queue_guard} ORDER BY id LIMIT 64"""
        last = ""
        with db:
            db.execute("BEGIN IMMEDIATE")
            while rows := db.execute(query, (last, *statuses)).fetchall():
                for task, status, checkpoint, result in rows:
                    counts["examined_terminal_checkpoints"] += 1
                    if not covered_checkpoint(checkpoint, result, status):
                        counts["retained_mismatched_checkpoints"] += 1
                        continue
                    db.execute("UPDATE tasks SET checkpoint=NULL WHERE id=?", (task,))
                    counts["cleared_terminal_checkpoints"] += 1
                    counts["checkpoint_payload_bytes_removed"] += len(checkpoint.encode("utf-8"))
                last = rows[-1][0]
            if db.total_changes != counts["cleared_terminal_checkpoints"]:
                raise BackupError("Task snapshot contains changes outside the checkpoint update")
        # This file is a private copy of a verified backup. SQLite reclaims its freed pages here.
        if counts["cleared_terminal_checkpoints"] or db.execute("PRAGMA freelist_count").fetchone()[0]:
            db.execute("VACUUM")
    return counts


def compact(package, output):
    with staging_snapshot(output) as staged:
        before = restore(package, staged)
        removed = prune_covered_checkpoints(staged)
        after = database_record(staged)
        if after["counts"] != before["counts"]:
            raise BackupError("Compaction changed the task snapshot row counts")
        publish_snapshot(staged, output, after)
        return {"snapshot": after, "source_sha256": before["sha256"], "source_bytes": before["bytes"],
                "compacted_bytes": after["bytes"], **removed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("backup")
    create.add_argument("--store", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True, help="New private snapshot directory")
    create.add_argument("--timeout", type=float, default=30, help="Maximum seconds spent copying SQLite pages")
    for action in ("verify", "restore", "compact"):
        command = sub.add_parser(action)
        command.add_argument("--snapshot", type=Path, required=True)
        if action == "restore":
            command.add_argument("--output", type=Path, required=True, help="Unused destination database path")
        elif action == "compact":
            command.add_argument("--output", type=Path, required=True, help="New private compacted snapshot directory")
    args = parser.parse_args()
    try:
        if args.action == "backup":
            manifest = backup(args.store, args.output, timeout=args.timeout)
        elif args.action == "restore":
            manifest = restore(args.snapshot, args.output)
        elif args.action == "compact":
            manifest = compact(args.snapshot, args.output)
        else:
            manifest = verify(args.snapshot)
    except BackupError as exc:
        parser.exit(2, f"{exc}\n")
    except (OSError, sqlite3.Error, ValueError):
        parser.exit(2, "Could not read, validate or publish the task snapshot. Check paths and permissions.\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
