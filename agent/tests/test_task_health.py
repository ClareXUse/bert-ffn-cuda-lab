import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.task_health import observe
from agent.task_store import TaskSpec, TaskStore


class TaskHealthTests(unittest.TestCase):
    def test_cohort_distinguishes_queue_timeout_retry_and_direct_execution(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "store.sqlite"
            now = [100.0]
            store = TaskStore(path, clock=lambda: now[0])
            owner = store.new_session()
            spec = TaskSpec(question="private question marker")
            old = store.create(owner, spec, "old")
            store.enqueue(owner, old["task_id"], 16)
            now[0] = 110.0
            ids = {key: store.create(owner, spec, key)["task_id"]
                   for key in ("registered", "expired", "answered", "parked", "cancelled", "direct")}
            store.cancel(owner, ids["cancelled"])
            now[0] += 1
            store.enqueue(owner, ids["expired"], 16, queue_wait_seconds=1)
            store.enqueue(owner, ids["answered"], 16)
            now[0] += 1
            self.assertEqual(store.expire_queued(), 1)
            answered = store.acquire(owner, ids["answered"], "snapshot")
            parked = store.acquire(owner, ids["parked"], "snapshot")
            direct = store.acquire(owner, ids["direct"], "snapshot")
            store.defer_model(parked, "model_unavailable")
            now[0] += 3
            result = {"stop_reason": "answered", "answer": {"status": "answered", "answer": "private answer marker"}}
            store.finish(answered, result, "snapshot")
            store.finish(direct, {**result, "stop_reason": "model_timeout"}, "snapshot")
            report = observe(path, since=109, clock=lambda: now[0])
            self.assertEqual(report["registered_tasks"], 6)
            self.assertEqual(report["queue_depth_all_tasks"], 1)
            self.assertEqual(report["states"], {"registered": 1, "waiting_for_retry": 1, "answered": 1,
                                                "cancelled": 1, "failed": 2})
            self.assertEqual(report["terminal_reasons"], {"queue_wait_timeout": 1, "answered": 1,
                                                          "cancelled": 1, "model_timeout": 1})
            self.assertEqual(report["worker_errors"], {"model_unavailable": 1})
            self.assertEqual(report["timings"]["dispatch_to_first_start"], {"count": 1, "p50_ms": 1000, "p95_ms": 1000})
            self.assertEqual(report["timings"]["dispatch_to_queue_timeout"]["count"], 1)
            self.assertEqual(report["timings"]["first_start_to_terminal"]["count"], 2)
            self.assertNotIn("private", json.dumps(report))
            self.assertNotIn(owner, json.dumps(report))
