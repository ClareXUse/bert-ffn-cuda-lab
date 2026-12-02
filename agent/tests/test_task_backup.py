from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from agent.task_backup import DATABASE, BackupError, backup, readonly, restore, verify
from agent.task_store import TaskError, TaskSpec, TaskStore


class TaskBackupTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source.sqlite"
        self.package = self.root / "backup"
        self.output = self.root / "restored.sqlite"
        self.time = 100.0
        self.store = TaskStore(self.source, lease_seconds=5, clock=lambda: self.time)

    def test_backup_includes_committed_wal_and_leaves_the_source_running(self):
        with closing(sqlite3.connect(self.source)) as hold:
            hold.execute("BEGIN")
            self.assertEqual(hold.execute("SELECT count(*) FROM tasks").fetchone(), (0,))
            bearer = self.store.new_session()
            spec = TaskSpec(question="Question for the copied task")
            task = self.store.create(bearer, spec, "original")["task_id"]
            # A plain copy could only see rows checkpointed before the live reader.
            with closing(readonly(self.source, immutable=True)) as bare:
                self.assertEqual(bare.execute("SELECT count(*) FROM tasks").fetchone(), (0,))
            manifest = backup(self.source, self.package)
            self.assertEqual(manifest["counts"]["tasks"], 1)
            self.store.create(bearer, spec, "later")
            self.assertEqual(restore(self.package, self.output), verify(self.package))
            recovered = TaskStore(self.output)
            self.assertEqual(recovered.create(bearer, spec, "original")["task_id"], task)
            self.assertEqual(recovered.status(bearer, task)["status"], "queued")
            with closing(readonly(self.output)) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM tasks").fetchone(), (1,))

    def test_restore_respects_lease_and_preserves_checkpoint_and_event_cursor(self):
        token = self.store.new_session()
        task = self.store.create(token, TaskSpec(question="Resume recorded state"), "checkpoint")["task_id"]
        self.store.enqueue(token, task, limit=16)
        lease = self.store.acquire(token, task, "same sources")
        state = {"tool_calls": 1, "seen_calls": {("list_runs", "{}")}, "next_node": "tools",
                 "trace": [{"event": "tool", "name": "list_runs", "result": {"status": "ok"}}]}
        self.store.checkpoint(lease, state, 1.0)
        _, events = self.store.event_page(token, task, 0)
        cursor = events[-1]["id"]
        backup(self.source, self.package)
        restore(self.package, self.output)
        recovered = TaskStore(self.output, lease_seconds=5, clock=lambda: self.time)
        with self.assertRaises(TaskError) as busy:
            recovered.acquire(token, task, "same sources")
        self.assertEqual(busy.exception.code, "already_running")
        self.time += 6
        resumed = recovered.acquire(token, task, "same sources")
        self.assertEqual(resumed.resume_state, state)
        status, new_events = recovered.event_page(token, task, cursor)
        self.assertEqual(status, "running")
        self.assertEqual([event["kind"] for event in new_events], ["resumed"])
        self.assertGreater(new_events[0]["id"], cursor)
        with self.assertRaises(TaskError) as denied:
            recovered.status(recovered.new_session(), task)
        self.assertEqual(denied.exception.code, "not_found")

    def test_rejects_existing_or_corrupt_destination_and_unrelated_database(self):
        backup(self.source, self.package)
        with self.assertRaises(FileExistsError):
            backup(self.source, self.package)
        sibling = self.output.with_name(self.output.name + "-wal")
        sibling.write_bytes(b"")
        with self.assertRaises(BackupError):
            restore(self.package, self.output)
        sibling.unlink()
        with (self.package / DATABASE).open("ab") as data:
            data.write(b"extra bytes")
        with self.assertRaises(BackupError):
            restore(self.package, self.output)
        self.assertFalse(self.output.exists())
        other = self.root / "unrelated.sqlite"
        with closing(sqlite3.connect(other)) as db:
            db.execute("CREATE TABLE unrelated (id INTEGER)")
        unmatched = self.root / "bad-backup"
        with self.assertRaises(BackupError):
            backup(other, unmatched)
        self.assertFalse(unmatched.exists())
