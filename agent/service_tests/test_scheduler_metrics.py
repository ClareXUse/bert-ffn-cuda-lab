from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.scheduler_metrics import read_queue
from agent.task_store import TaskSpec, TaskStore


class SchedulerMetricsTests(unittest.TestCase):
    def test_classifies_unexpired_leases_recovery_backoff_and_unswept_deadlines(self):
        with TemporaryDirectory() as directory:
            now = 100.0
            clock = lambda: now
            store = TaskStore(Path(directory) / "tasks.sqlite", clock=clock, lease_seconds=4)
            owner = store.new_session()
            spec = TaskSpec(question="Registered fixture evidence")

            def enqueue(key, **options):
                task = store.create(owner, spec, key)["task_id"]
                store.enqueue(owner, task, 16, **options)
                return task

            recovering = enqueue("lost-lease")
            store.acquire(owner, recovering, "pinned-fixture")
            now = 101.0
            enqueue("ready")
            now = 103.0
            active = enqueue("running")
            store.acquire(owner, active, "pinned-fixture")
            backoff = enqueue("retrying", retry_model=True)
            retrying = store.acquire(owner, backoff, "pinned-fixture")
            expired = enqueue("due-to-expire", queue_wait_seconds=1)
            store.create(owner, spec, "never-enqueued")
            now = 105.0
            store.defer_model(retrying, "model_unavailable")

            snapshot = read_queue(store.path, clock)
            self.assertEqual(snapshot.counts, {"waiting": 1, "running": 1, "model_backoff": 1,
                                               "recoverable": 1, "expired": 1})
            self.assertEqual(snapshot.oldest_wait_seconds, 5.)
            self.assertFalse(snapshot.admission_paused)
            self.assertEqual(store.status(owner, expired)["status"], "queued")
            self.assertEqual(store.status(owner, recovering)["status"], "running")
