"""Create, verify and restore a consistent SQLite task-store snapshot."""

import argparse
from contextlib import closing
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
          "task_evidence_queue", "task_queue_deadlines", "task_model_retries")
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


def backup(database, output, *, timeout=30):
    if not math.isfinite(timeout) or not .1 <= timeout <= 300:
        raise BackupError("Snapshot timeout must be between 0.1 and 300 seconds")
    output.mkdir(mode=0o700)
    try:
        with TemporaryDirectory(prefix=".build-", dir=output) as staging:
            staged = Path(staging) / DATABASE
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
            manifest = Path(staging) / MANIFEST
            with private_file(manifest) as file:
                file.write((json.dumps(record, indent=2) + "\n").encode("utf-8"))
                file.flush()
                os.fsync(file.fileno())
            os.replace(staged, output / DATABASE)
            os.replace(manifest, output / MANIFEST)
            return record
    except Exception:
        (output / MANIFEST).unlink(missing_ok=True)
        (output / DATABASE).unlink(missing_ok=True)
        output.rmdir()
        raise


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("backup")
    create.add_argument("--store", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True, help="New private snapshot directory")
    create.add_argument("--timeout", type=float, default=30, help="Maximum seconds spent copying SQLite pages")
    for action in ("verify", "restore"):
        command = sub.add_parser(action)
        command.add_argument("--snapshot", type=Path, required=True)
        if action == "restore":
            command.add_argument("--output", type=Path, required=True, help="Unused destination database path")
    args = parser.parse_args()
    try:
        if args.action == "backup":
            manifest = backup(args.store, args.output, timeout=args.timeout)
        elif args.action == "restore":
            manifest = restore(args.snapshot, args.output)
        else:
            manifest = verify(args.snapshot)
    except BackupError as exc:
        parser.exit(2, f"{exc}\n")
    except (OSError, sqlite3.Error, ValueError):
        parser.exit(2, "Could not read, validate or publish the task snapshot. Check paths and permissions.\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
