from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from agent.ollama_local import ModelFailure
from agent.queue_preflight import assess
from agent.task_store import TaskSpec, TaskStore


class QueuePreflightTests(unittest.TestCase):
    def test_identity_check_distinguishes_queued_manual_and_unstarted_tasks(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tasks.sqlite"
            store = TaskStore(path)
            owner = store.new_session()
            spec = TaskSpec(question="Read-only upgrade preflight")

            def seed(name, *, queued, snapshot=None, model=None):
                task = store.create(owner, spec, name)["task_id"]
                if queued:
                    store.enqueue(owner, task, 16)
                if snapshot is not None:
                    lease = store.acquire(owner, task, snapshot)
                    if model is not None:
                        store.pin_model(lease, model)
                return task

            seed("unbound", queued=True)
            seed("matching", queued=True, snapshot="new", model="old-model")
            stale = seed("stale", queued=False, snapshot="old")
            finished = store.create(owner, spec, "history")["task_id"]
            lease = store.acquire(owner, finished, "old")
            store.finish(lease, {"stop_reason": "answered", "answer": {"status": "answered"}}, "old")
            before = store.inspect(owner, stale)
            report = assess(path, lambda: "new", model_identity=lambda: "new-model")
            self.assertEqual(report["queued"], {"unbound": 1, "matching": 1, "source_mismatch": 0})
            self.assertEqual(report["manual"], {"unbound": 0, "matching": 0, "source_mismatch": 1})
            self.assertEqual(report["blockers"], ["queued_model_mismatch"])
            self.assertEqual(report["model"]["queued_mismatches"], 1)
            fallback = assess(path, lambda: "other", model_identity=Mock(side_effect=AssertionError))
            self.assertEqual(fallback["blockers"], ["queued_source_mismatch"])
            self.assertEqual(fallback["model"]["status"], "not_applicable")
            unavailable = assess(path, lambda: "new",
                                 model_identity=Mock(side_effect=ModelFailure("model_unavailable", "fixture offline")))
            self.assertEqual(unavailable["blockers"], ["queued_model_check_unavailable"])
            self.assertEqual(unavailable["model"]["code"], "model_unavailable")
            self.assertEqual(store.inspect(owner, stale), before)

    def test_startup_need_not_hash_sources_for_only_unstarted_or_manual_tasks(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tasks.sqlite"
            store = TaskStore(path)
            owner = store.new_session()
            spec = TaskSpec(question="Read-only upgrade preflight")
            manual = store.create(owner, spec, "manual")["task_id"]
            store.acquire(owner, manual, "old")
            queued = store.create(owner, spec, "queued")["task_id"]
            store.enqueue(owner, queued, 16)
            fingerprint = Mock(side_effect=AssertionError)
            report = assess(path, fingerprint, queued_only=True)
            self.assertEqual(report["queued"], {"unbound": 1, "matching": 0, "source_mismatch": 0})
            self.assertFalse(report["blockers"])
            fingerprint.assert_not_called()

    def test_empty_precreated_store_does_not_require_source_hashing(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tasks.sqlite"
            path.touch()
            fingerprint = Mock(side_effect=AssertionError)
            report = assess(path, fingerprint, queued_only=True, model_identity=fingerprint)
            self.assertEqual(report["queued"], {"unbound": 0, "matching": 0, "source_mismatch": 0})
            self.assertEqual(report["model"]["status"], "not_applicable")
            self.assertFalse(report["blockers"])
            fingerprint.assert_not_called()
