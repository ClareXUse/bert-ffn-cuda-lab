from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from agent.ollama_local import ModelFailure
from agent.runtime import Budget
from agent.runtime_tools import ToolResult, failure
from agent.task_store import TaskError, TaskSpec, TaskStore, execute, model_fingerprint
from agent.tasks import source_snapshot
from agent.tests.test_trace_requests import RUN, TraceTransport
from agent.trace_requests import PARTIAL_ANSWER


FINAL = {"role": "assistant", "content": '{"status":"insufficient_evidence","answer":"No claim.","citations":[]}'}


def event(message):
    return {"message": message, "prompt_eval_count": 1, "eval_count": 1}


def tool(name, args):
    return {"function": {"name": name, "arguments": args}}


def requests():
    return [tool("list_runs", {}), tool("search_docs", {"query": "CUDA"})]


class Model:
    def __init__(self, *messages):
        self.messages = iter(messages)

    def chat(self, *args):
        return event(next(self.messages))


class GuardedModel:
    def __init__(self, version, *, unavailable=False, generation_error=False):
        self.version = version
        self.unavailable = unavailable
        self.generation_error = generation_error
        self.admissions = 0
        self.generations = 0

    def admit(self, timeout):
        self.admissions += 1
        if self.unavailable:
            raise ModelFailure("model_unavailable", "Private diagnostic")
        return {"ollama_version": self.version}

    def chat(self, *args, **kwargs):
        self.generations += 1
        if self.generation_error:
            raise ModelFailure("model_response_invalid", "Malformed generation")
        return event(FINAL)


CRASH_WORKER = """
import json, os, sys
from pathlib import Path
from agent.task_store import TaskStore, execute
from agent.runtime_tools import ToolResult

class Model:
    def chat(self,*args):
        return {"message":{"role":"assistant","tool_calls":[
            {"function":{"name":"list_runs","arguments":{}}},
            {"function":{"name":"search_docs","arguments":{"query":"CUDA"}}}]},
            "prompt_eval_count":1,"eval_count":1}

class Tools:
    def invoke(self,name,arguments,timeout):
        if name=="search_docs":
            os._exit(73)
        with Path(sys.argv[2]).open("a") as output:
            output.write(name+"\\n")
        return ToolResult(status="ok",data={"runs":[]})

execute(TaskStore(Path(sys.argv[1]),lease_seconds=5),sys.stdin.readline().strip(),
        sys.argv[3],Model(),Tools(),lambda:"snapshot-a")
"""


class DurableTaskTests(unittest.TestCase):
    def setUp(self):
        temp = self.enter_temp()
        self.path = temp / "tasks.sqlite"
        self.store = TaskStore(self.path)
        self.a, self.b = self.store.new_session(), self.store.new_session()
        self.spec = TaskSpec(question="Find evidence", verify_claims=False)
        self.task = self.store.create(self.a, self.spec, "request-1")["task_id"]

    def test_dispatch_trace_parent_survives_opening_an_older_queue_and_leaves_with_its_entry(self):
        with closing(sqlite3.connect(self.path)) as raw, raw:
            raw.execute("DROP TABLE task_queue_traces")
            raw.execute("INSERT INTO task_queue(task) VALUES (?)", (self.task,))
        reopened = TaskStore(self.path)
        self.assertIsNone(reopened.pending_dispatch()[0].trace_parent)
        reopened.cancel(self.a, self.task)

        parent = "00-" + "ab" * 16 + "-" + "cd" * 8 + "-01"
        traced_task = reopened.create(self.a, self.spec, "trace-queue")["task_id"]
        reopened.enqueue(self.a, traced_task, 16, trace_parent=parent)
        reloaded = TaskStore(self.path)
        self.assertEqual(reloaded.pending_dispatch()[0].trace_parent, parent)
        self.assertEqual(reloaded.pending_session_dispatch(None)[0].trace_parent, parent)
        self.assertNotIn(parent, json.dumps(reloaded.event_page(self.a, traced_task, 0)))
        reloaded.cancel(self.a, traced_task)
        with closing(sqlite3.connect(self.path)) as raw:
            self.assertEqual(raw.execute("SELECT COUNT(*) FROM task_queue_traces").fetchone(), (0,))

    def test_event_listener_observes_committed_batches_only(self):
        delivered = []

        def listener(tasks):
            self.assertEqual(tasks, {self.task})
            delivered.append([item["kind"] for item in self.store.inspect(self.a, self.task)["events"]])

        self.store.event_listener = listener
        with self.assertRaisesRegex(ValueError, "rollback"):
            with self.store._write() as db:
                self.store._event(db, self.task, "uncommitted")
                raise ValueError("rollback")
        self.assertEqual(delivered, [])
        self.store.cancel(self.a, self.task)
        self.assertEqual(delivered, [["created", "cancel_requested", "cancelled"]])

    def test_partial_answer_is_terminal_and_reuses_the_verified_receipt_after_reopen(self):
        spec = TaskSpec(question=f"Trace {RUN}: kernel event count and SM occupancy?", verify_claims=True)
        task = self.store.create(self.a, spec, "partial-trace")['task_id']
        model = GuardedModel("test", unavailable=True)
        saved = execute(self.store, self.a, task, model, TraceTransport(), lambda: "snapshot-a",
                        bind_model=True, evidence_only=True)
        self.assertEqual(saved["status"], PARTIAL_ANSWER)
        self.assertEqual((model.admissions, model.generations), (0, 0))
        reopened = TaskStore(self.path)
        reused = execute(reopened, self.a, task, model, TraceTransport(), lambda: "snapshot-a",
                         bind_model=True, evidence_only=True)
        self.assertEqual(reused["result"], saved["result"])
        self.assertEqual(reopened.enqueue(self.a, task, 1), (PARTIAL_ANSWER, False))
        terminal = [event for event in reopened.inspect(self.a, task)["events"] if event["kind"] == "finished"]
        self.assertEqual([event["detail"]["status"] for event in terminal], [PARTIAL_ANSWER])
        with self.assertRaisesRegex(TaskError, "historical"):
            execute(reopened, self.a, task, model, TraceTransport(), lambda: "snapshot-b", evidence_only=True)

    def test_admission_deadline_survives_reopen_and_duplicate_enqueue(self):
        now = [100.0]
        store = TaskStore(self.path, clock=lambda: now[0])
        short = store.create(self.a, TaskSpec(question="Expire while queued"), "short-queue")["task_id"]
        next_task = store.create(self.b, TaskSpec(question="Use the released slot"), "next-queue")["task_id"]
        self.assertEqual(store.enqueue(self.a, short, 1, queue_wait_seconds=.5), ("queued", True))
        now[0] = 100.49
        reopened = TaskStore(self.path, clock=lambda: now[0])
        self.assertEqual(reopened.expire_queued(), 0)
        self.assertEqual(reopened.sweep_queue_expirations(), (0, 100.5))
        self.assertEqual(reopened.enqueue(self.a, short, 1, queue_wait_seconds=10), ("queued", True))
        now[0] = 100.5
        self.assertEqual(reopened.enqueue(self.b, next_task, 1), ("queued", True))
        expired = reopened.inspect(self.a, short)
        self.assertEqual(expired["result"], {"stop_reason": "queue_wait_timeout", "answer": None})
        self.assertEqual(expired["status"], "failed")
        self.assertEqual([event["kind"] for event in expired["events"]], ["created", "dispatch_requested", "queue_wait_timeout"])
        self.assertEqual(reopened.enqueue(self.a, short, 1, queue_wait_seconds=10), ("failed", False))
        self.assertEqual(reopened.pending_dispatch()[1], next_task)

    def test_session_turns_persist_and_evidence_leases_do_not_consume_them(self):
        active = self.store.create(self.a, self.spec, "active-turn")["task_id"]
        queued = [(owner, self.store.create(owner, self.spec, name)["task_id"])
                  for owner, name in ((self.a, "a1"), (self.a, "a2"), (self.b, "b1"), (self.b, "b2"))]
        for owner, task in queued:
            self.store.enqueue(owner, task, 16)
        with closing(sqlite3.connect(self.path)) as legacy, legacy:
            legacy.execute("DROP TABLE session_model_turns")
        store = TaskStore(self.path)
        result = {"stop_reason": "answered", "answer": {"status": "answered"}}
        store.finish(store.acquire(self.a, active, "snapshot"), result, "snapshot")

        a1, a2, b1, b2 = [task for _, task in queued]
        self.assertEqual(store.pending_session_dispatch(None)[1], b1)
        lease = store.acquire(self.b, b1, "snapshot", evidence_only=True)
        self.assertEqual(store.pending_session_dispatch(b1)[1], b2)
        store.finish(lease, result, "snapshot")
        self.assertEqual(store.pending_session_dispatch(None)[1], b2)
        store.finish(store.acquire(self.b, b2, "snapshot"), result, "snapshot")
        reopened = TaskStore(self.path)
        self.assertEqual(reopened.pending_dispatch()[1], a1)
        self.assertEqual(reopened.pending_session_dispatch(None)[1], a1)
        self.assertEqual(reopened.pending_session_dispatch(a1)[1], a2)
        b3 = reopened.create(self.b, self.spec, "b3")["task_id"]
        reopened.enqueue(self.b, b3, 16)
        lease = reopened.acquire(self.a, a1, "snapshot")
        reopened.finish(lease, result, "snapshot")
        self.assertEqual(TaskStore(self.path).pending_session_dispatch(None)[1], b3)

    def test_session_limit_is_atomic_across_store_instances(self):
        tasks = [self.store.create(self.a, self.spec, f"parallel-{index}")["task_id"] for index in range(4)]
        stores = [TaskStore(self.path) for _ in tasks]
        ready = threading.Barrier(len(tasks))

        def enqueue(store, task):
            ready.wait(timeout=3)
            try:
                store.enqueue(self.a, task, 3, session_limit=2)
            except TaskError as exc:
                return exc.code
            return "scheduled"

        with ThreadPoolExecutor(max_workers=len(tasks)) as workers:
            statuses = list(workers.map(enqueue, stores, tasks))
        self.assertCountEqual(statuses, ["scheduled"] * 2 + ["session_queue_full"] * 2)
        admitted = tasks[statuses.index("scheduled")]
        refused = tasks[statuses.index("session_queue_full")]
        self.assertEqual(self.store.enqueue(self.a, admitted, 3, session_limit=2), ("queued", True))
        second = self.store.create(self.b, self.spec, "second-session")["task_id"]
        self.assertEqual(self.store.enqueue(self.b, second, 3, session_limit=2), ("queued", True))
        with self.assertRaises(TaskError) as full:
            self.store.enqueue(self.a, refused, 3, session_limit=2)
        self.assertEqual(full.exception.code, "queue_full")
        self.store.cancel(self.a, admitted)
        self.assertEqual(self.store.enqueue(self.a, refused, 3, session_limit=2), ("queued", True))

    def test_acquire_rejects_due_deadline_and_removes_it_for_active_lease(self):
        now = [100.0]
        store = TaskStore(self.path, clock=lambda: now[0])
        due, active = [store.create(self.a, TaskSpec(question=key), key)["task_id"] for key in ("due", "active")]
        store.enqueue(self.a, due, 2, queue_wait_seconds=.5)
        store.enqueue(self.a, active, 2, queue_wait_seconds=1)
        now[0] += .5
        self.assertEqual(store.acquire(self.a, due, "snapshot")["result"]["stop_reason"], "queue_wait_timeout")
        lease = store.acquire(self.a, active, "snapshot")
        self.assertEqual(lease.elapsed_before, 0)
        now[0] += 1
        self.assertEqual(store.expire_queued(), 0)
        self.assertEqual(store.status(self.a, active)["status"], "running")

    def test_model_backoff_persists_and_both_queues_skip_the_sleeping_task(self):
        now = [100.0]
        store = TaskStore(self.path, clock=lambda: now[0])
        other = store.create(self.b, self.spec, "other")["task_id"]
        store.enqueue(self.a, self.task, 2, retry_model=True)
        deferred = store.defer_model(store.acquire(self.a, self.task, "snapshot"), "model_busy")
        self.assertEqual(deferred["result"]["automatic_retry"]["not_before"], 101)
        reopened = TaskStore(self.path, clock=lambda: now[0])
        self.assertIsNone(reopened.pending_dispatch())
        self.assertEqual(reopened.pending_dispatch(include_waiting=True)[1], self.task)
        with self.assertRaises(TaskError) as waiting:
            reopened.acquire(self.a, self.task, "snapshot")
        self.assertEqual(waiting.exception.code, "model_retry_wait")
        reopened.enqueue(self.a, self.task, 2)
        reopened.enqueue(self.b, other, 2)
        self.assertEqual(reopened.pending_dispatch()[1], other)
        self.assertEqual(reopened.pending_session_dispatch(None)[1], other)
        now[0] = 101
        self.assertEqual(reopened.pending_dispatch()[1], self.task)
        self.assertEqual(reopened.acquire(self.a, self.task, "snapshot").elapsed_before, 1)

    def test_retry_expiration_waits_for_the_active_lease(self):
        now = [100.0]
        store = TaskStore(self.path, clock=lambda: now[0], lease_seconds=2)
        spec = TaskSpec(question="Retry once", budget=Budget(total_seconds=1.25))
        task = store.create(self.a, spec, "retry-lease")["task_id"]
        store.enqueue(self.a, task, 2, retry_model=True)
        store.defer_model(store.acquire(self.a, task, "snapshot"), "model_busy")
        self.assertEqual(store.sweep_queue_expirations(), (0, 101.25))

        now[0] = 101
        store.acquire(self.a, task, "snapshot")
        now[0] = 101.25
        self.assertEqual(store.sweep_queue_expirations(), (0, 103.0))
        self.assertEqual(store.status(self.a, task)["status"], "running")

        now[0] = 103
        self.assertEqual(store.sweep_queue_expirations(), (1, None))
        self.assertEqual(store.status(self.a, task)["result"]["stop_reason"], "time_budget_exhausted")

    def test_automatic_model_retries_honor_wall_budget_and_attempt_limit(self):
        now = [100.0]
        store = TaskStore(self.path, clock=lambda: now[0])
        short = store.create(self.a, TaskSpec(question="Short task", budget=Budget(total_seconds=.4)), "short")["task_id"]
        store.enqueue(self.a, short, 2, retry_model=True)
        scheduled = store.defer_model(store.acquire(self.a, short, "snapshot"), "model_busy")
        self.assertEqual(scheduled["result"]["automatic_retry"]["not_before"], 100.4)
        self.assertEqual(store.sweep_queue_expirations(), (0, 100.4))
        now[0] = 100.4
        self.assertEqual(store.expire_queued(), 1)
        ended = store.status(self.a, short)
        self.assertEqual((ended["status"], ended["result"]["stop_reason"], ended["result"]["last_model_error"]),
                         ("failed", "time_budget_exhausted", "model_busy"))
        store.enqueue(self.a, self.task, 2, retry_model=True)
        for attempt, delay in enumerate((1, 2, 4), 1):
            row = store.defer_model(store.acquire(self.a, self.task, "snapshot"), "model_not_installed")
            self.assertEqual(row["result"]["automatic_retry"]["attempt"], attempt)
            self.assertEqual(row["result"]["automatic_retry"]["not_before"], now[0] + delay)
            now[0] += delay
        exhausted = store.defer_model(store.acquire(self.a, self.task, "snapshot"), "model_not_installed")
        self.assertEqual(exhausted["result"]["stop_reason"], "model_retry_exhausted")
        self.assertIsNone(store.pending_dispatch(include_waiting=True))
    def enter_temp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        return Path(workspace.name)

    def test_cross_session_and_idempotency(self):
        self.assertEqual(self.store.create(self.a, self.spec, "request-1")["task_id"], self.task)
        self.assertNotEqual(self.store.create(self.b, self.spec, "request-1")["task_id"], self.task)
        for operation in [self.store.inspect, self.store.cancel,
                          lambda token, task: execute(self.store, token, task, None, None,
                                                      lambda: self.fail("Unauthorized request read sources"))]:
            with self.assertRaises(TaskError) as error:
                operation(self.b, self.task)
            self.assertEqual(error.exception.code, "not_found")
        with self.assertRaises(TaskError) as error:
            self.store.create(self.a, self.spec.model_copy(update={"question": "different"}), "request-1")
        self.assertEqual(error.exception.code, "idempotency_conflict")
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT id,token_hash FROM sessions").fetchall()
        self.assertFalse(any(self.a in row or self.b in row for row in rows))

    def test_abrupt_process_exit_resumes_inside_a_multi_tool_message(self):
        marker = self.path.with_name("calls.log")
        child = subprocess.run([sys.executable, "-c", CRASH_WORKER, str(self.path), str(marker), self.task],
                               input=self.a + "\n", text=True, capture_output=True, timeout=15)
        self.assertEqual(child.returncode, 73, child.stderr)
        self.assertEqual(marker.read_text().splitlines(), ["list_runs"])
        # The original process died. Advance the lease clock without waiting five seconds.
        recovered = TaskStore(self.path, clock=lambda: time.time() + 6)
        calls = []

        class ResumeTool:
            def invoke(self, name, args, timeout):
                calls.append(name)
                return failure("tool_timeout", "Injected timeout")

        result = execute(recovered, self.a, self.task, Model(FINAL), ResumeTool(), lambda: "snapshot-a")
        self.assertEqual(calls, ["search_docs"])
        self.assertEqual(result["status"], "insufficient_evidence")
        tool_events = [r for r in result["result"]["trace"] if r["event"] == "tool"]
        self.assertEqual([r["name"] for r in tool_events], ["list_runs", "search_docs"])
        self.assertEqual(tool_events[1]["result"]["error"]["code"], "tool_timeout")
        self.assertGreaterEqual(result["result"]["elapsed_seconds"], 5)
        resume = next(e for e in recovered.inspect(self.a, self.task)["events"] if e["kind"] == "resumed")
        self.assertEqual(resume["detail"]["cached_tool_attempts"], 1)
        with self.assertRaises(TaskError) as error:
            execute(recovered, self.a, self.task, None, None, lambda: "snapshot-b")
        self.assertEqual(error.exception.code, "source_changed")
        self.assertEqual(recovered.inspect(self.a, self.task)["status"], "insufficient_evidence")
        self.assertEqual(recovered.cancel(self.a, self.task)["status"], "insufficient_evidence")

    def test_cancelled_task_does_not_start_next_tool(self):
        entered = threading.Event()
        released = threading.Event()
        calls = []
        replies = []

        class Tool:
            def invoke(self, name, args, timeout):
                calls.append(name)
                entered.set()
                released.wait(3)
                return ToolResult(status="ok", data={"runs": []})

        model = Model({"role": "assistant", "tool_calls": requests()})
        worker = threading.Thread(target=lambda: replies.append(
            execute(self.store, self.a, self.task, model, Tool(), lambda: "fixed")))
        worker.start()
        try:
            self.assertTrue(entered.wait(3))
            self.assertEqual(self.store.cancel(self.a, self.task)["status"], "running")
            with self.assertRaises(TaskError) as error:
                execute(self.store, self.a, self.task, None, None, lambda: "fixed")
            self.assertEqual(error.exception.code, "already_running")
        finally:
            released.set()
            worker.join(5)
        self.assertEqual(calls, ["list_runs"])
        self.assertEqual(replies[0]["status"], "cancelled")
        self.assertIsNone(replies[0]["result"]["answer"])

    def test_changed_artifact_invalidates_pending_checkpoint(self):
        root = self.path.parent
        artifact = root / "sample.csv"
        artifact.write_bytes(b"original")
        catalog, corpus = root / "catalog.sqlite", root / "corpus.sqlite"
        corpus.write_bytes(b"frozen")
        with closing(sqlite3.connect(catalog)) as db, db:
            db.execute("CREATE TABLE artifacts(id TEXT,payload TEXT)")
            db.execute("INSERT INTO artifacts VALUES ('E1',?)", (json.dumps({"file": "sample.csv"}),))
        snapshot = lambda: source_snapshot(root, catalog, corpus)
        store = TaskStore(self.path, lease_seconds=1)
        lease = store.acquire(self.a, self.task, snapshot())
        lease.save({"seen_calls": set(), "next_node": "model", "tool_calls": 0}, .1)
        artifact.write_bytes(b"modified")
        recovered = TaskStore(self.path, clock=lambda: time.time() + 2)
        result = execute(recovered, self.a, self.task, None, None, snapshot)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["result"]["stop_reason"], "source_changed")

    def test_model_admission_failure_persists_reason_and_releases_dispatch(self):
        self.store.enqueue(self.a, self.task, 3)
        offline = GuardedModel("A", unavailable=True)
        pending = execute(self.store, self.a, self.task, offline, None, lambda: "evidence", bind_model=True)
        self.assertEqual(pending["status"], "queued")
        self.assertEqual(pending["result"], {"stop_reason": "model_unavailable", "answer": None,
                                            "retryable": True, "tool_calls": 0, "trace": []})
        self.assertEqual((offline.admissions, offline.generations), (1, 0))
        self.assertIsNone(self.store.pending_dispatch())
        error = self.store.inspect(self.a, self.task)["events"][-1]
        self.assertEqual((error["kind"], error["detail"]), ("worker_error", {"code": "model_unavailable"}))
        self.assertIsNone(self.store.model_identity(self.a, self.task))
        self.store.enqueue(self.a, self.task, 3)
        healthy = GuardedModel("A")
        final = execute(self.store, self.a, self.task, healthy, None, lambda: "evidence", bind_model=True)
        self.assertEqual(final["status"], "insufficient_evidence")
        self.assertEqual((healthy.admissions, healthy.generations), (1, 1))
        self.assertNotIn("retryable", final["result"])

    def test_model_binding_survives_restart_and_checks_finished_model_results(self):
        originally = GuardedModel("A")
        lease = self.store.acquire(self.a, self.task, "evidence")
        fingerprint = model_fingerprint(originally, 1)
        self.store.pin_model(lease, fingerprint)
        self.store.release_after_error(lease)

        restarted = TaskStore(self.path)
        changed = GuardedModel("B")
        deferred = execute(restarted, self.a, self.task, changed, None, lambda: "evidence", bind_model=True)
        self.assertEqual(deferred["result"]["stop_reason"], "model_version_conflict")
        self.assertEqual(deferred["status"], "queued")
        self.assertEqual(changed.generations, 0)
        self.assertEqual(restarted.model_identity(self.a, self.task), fingerprint)
        with self.assertRaises(TaskError) as cross_session:
            restarted.model_identity(self.b, self.task)
        self.assertEqual(cross_session.exception.code, "not_found")

        result = execute(restarted, self.a, self.task, originally, None, lambda: "evidence", bind_model=True)
        self.assertEqual(result["status"], "insufficient_evidence")
        with self.assertRaises(TaskError) as diff:
            execute(restarted, self.a, self.task, changed, None, lambda: "evidence", bind_model=True)
        self.assertEqual(diff.exception.code, "source_changed")
        self.assertEqual(restarted.status(self.a, self.task)["result"], result["result"])

    def test_generation_failure_remains_terminal_after_admission(self):
        model = GuardedModel("A", generation_error=True)
        result = execute(self.store, self.a, self.task, model, None, lambda: "evidence", bind_model=True)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["result"]["stop_reason"], "model_response_invalid")
        self.assertEqual((model.admissions, model.generations), (1, 1))
        self.assertEqual(execute(self.store, self.a, self.task, model, None, lambda: "evidence", bind_model=True),
                         result)
        self.assertEqual((model.admissions, model.generations), (1, 1))

    def test_worker_finishing_before_acquire_cannot_bypass_cached_model_guard(self):
        model = GuardedModel("A")
        result = execute(self.store, self.a, self.task, model, None, lambda: "evidence", bind_model=True)
        before = self.store.inspect(self.a, self.task)["events"]
        changed = GuardedModel("B")
        with patch.object(self.store, "status", return_value={"status": "queued"}):
            with self.assertRaises(TaskError) as raced:
                execute(self.store, self.a, self.task, changed, None, lambda: "evidence", bind_model=True)
            self.assertEqual(raced.exception.code, "source_changed")
            self.assertEqual(self.store.inspect(self.a, self.task)["events"], before)
            self.assertEqual(execute(self.store, self.a, self.task, model, None, lambda: "evidence", bind_model=True),
                             result)
        self.assertEqual(self.store.inspect(self.a, self.task)["events"][-1]["kind"], "terminal_result_reused")

    def test_evidence_worker_hands_off_original_queue_position_and_receipt_without_model_contact(self):
        spec = TaskSpec(question=f"For trace {RUN}, give the kernel event count.", required_sources=["experiment"])
        task = self.store.create(self.a, spec, "trace")["task_id"]
        self.store.enqueue(self.a, self.task, 3, evidence_worker=True)
        # Inject a future route that was classified as evidence-only but still needs model selection.
        with patch("agent.task_store.evidence_worker_candidate", return_value=True):
            self.store.enqueue(self.a, task, 3, evidence_worker=True)
        self.assertEqual(self.store.pending_evidence(self.task)[1], task)

        tools = TraceTransport()
        model = GuardedModel("A")
        with patch.object(tools, "invoke", wraps=tools.invoke) as invoke:
            held = execute(self.store, self.a, task, model, tools, lambda: "evidence",
                           bind_model=True, evidence_only=True)
            self.assertEqual(held["status"], "queued")
            self.assertEqual((model.admissions, model.generations, invoke.call_count), (0, 0, 1))
            self.assertEqual(self.store.inspect(self.a, task)["events"][-1]["kind"], "waiting_for_model_slot")
            restarted = TaskStore(self.path)
            self.assertIsNone(restarted.pending_evidence(self.task))
            self.assertEqual(restarted.pending_dispatch()[1], self.task)
            restarted.cancel(self.a, self.task)
            self.assertEqual(restarted.pending_dispatch()[1], task)
            message = {"role": "assistant", "content": '{"status":"answered","selected":["C1"]}'}
            with patch.object(model, "chat", return_value=event(message)):
                final = execute(restarted, self.a, task, model, tools, lambda: "evidence", bind_model=True)
            self.assertEqual(final["status"], "answered")
            self.assertEqual((final["result"]["tool_calls"], invoke.call_count), (1, 1))
        self.assertIsNone(restarted.pending_dispatch())

    def test_evidence_readiness_respects_shared_queue_capacity_leases_and_cancellation(self):
        spec = TaskSpec(question=f"For trace {RUN}, report the measured SM occupancy.")
        task = self.store.create(self.a, spec, "trace")["task_id"]
        additional = self.store.create(self.a, spec, "extra")["task_id"]
        self.store.enqueue(self.a, self.task, 2, evidence_worker=True)
        self.store.enqueue(self.a, task, 2, evidence_worker=True)
        self.assertEqual(self.store.pending_evidence(self.task)[1], task)
        with self.assertRaises(TaskError) as full:
            self.store.enqueue(self.a, additional, 2, evidence_worker=True)
        self.assertEqual(full.exception.code, "queue_full")
        lease = self.store.acquire(self.a, task, "evidence")
        self.assertIsNone(self.store.pending_evidence(self.task))
        self.store.cancel(self.a, task)
        self.assertEqual(self.store.wait_for_model(lease)["status"], "cancelled")
        self.assertIsNone(self.store.pending_evidence(self.task))
        self.store.enqueue(self.a, additional, 2, evidence_worker=True)
        self.assertEqual(self.store.pending_evidence(self.task)[1], additional)
