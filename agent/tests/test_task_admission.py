from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from agent.task_admission import set_paused, status
from agent.task_backup import backup, restore
from agent.task_store import ADMISSION_PAUSED, TaskError, TaskSpec, TaskStore


class TaskAdmissionTests(unittest.TestCase):
    def test_a_restored_snapshot_keeps_the_pause_and_existing_manifest_fields(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "tasks.sqlite"
            package = root / "backup"
            restored = root / "restored.sqlite"
            TaskStore(source)
            set_paused(source, True)
            manifest = backup(source, package)
            self.assertNotIn("task_admission", manifest["counts"])
            restore(package, restored)
            self.assertTrue(status(restored)["drained"])

    def test_a_store_from_before_admission_control_is_not_marked_closed(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "old.sqlite"
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE tasks(id TEXT)")
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "does not support admission control"):
                set_paused(path, True)
            self.assertEqual(path.read_bytes(), before)

    def test_a_closed_store_keeps_existing_dispatch_and_rejects_new_leases(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.sqlite"
            store = TaskStore(path)
            token = store.new_session()
            spec = TaskSpec(question="Drain admission")
            enqueued = store.create(token, spec, "queued")["task_id"]
            manual = store.create(token, spec, "manual")["task_id"]
            store.enqueue(token, enqueued, 16)
            set_paused(path, True)
            reopened = TaskStore(path)
            self.assertTrue(status(path)["paused"])
            self.assertEqual(reopened.create(token, spec, "queued")["task_id"], enqueued)
            self.assertEqual(reopened.enqueue(token, enqueued, 16), ("queued", True))
            for operation in (lambda: reopened.create(token, spec, "new"),
                              lambda: reopened.enqueue(token, manual, 16),
                              lambda: reopened.acquire(token, manual, "snapshot")):
                with self.assertRaises(TaskError) as exc:
                    operation()
                self.assertEqual(exc.exception.code, ADMISSION_PAUSED)
            lease = reopened.acquire(token, enqueued, "snapshot")
            self.assertEqual(status(path)["active_leases"], 1)
            reopened.finish(lease, {"stop_reason": "answered", "answer": {"status": "answered"}}, "snapshot")
            self.assertTrue(status(path)["drained"])
            self.assertEqual(status(path)["manual_tasks"], 1)
            set_paused(path, False)
            self.assertEqual(reopened.acquire(token, manual, "snapshot").task_id, manual)
            self.assertFalse(status(path)["paused"])
