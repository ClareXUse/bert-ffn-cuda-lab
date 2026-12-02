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

from agent.runtime_tools import ToolResult, failure
from agent.task_store import TaskError, TaskSpec, TaskStore, execute
from agent.tasks import source_snapshot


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
