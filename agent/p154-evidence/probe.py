"""Test bounded retries, partial evidence, and checkpoint recovery for joined diagnostics."""

import argparse
from copy import deepcopy
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent import runtime
from agent.assemble_development import write_json
from agent.model_outage_probe import observe, service
from agent.observability import ReplayError, replay, replay_task
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_answer
from agent.runtime import Budget, ToolTransport
from agent.runtime_tools import TOOL_OPERATIONAL_ERRORS, failure
from agent.task_store import TaskSpec, TaskStore, execute
from agent.tasks import source_snapshot


RUN = "3090-wsl-20261201-01/025-ffn-b1-s128-fp32-profile-w10-p0"
WINDOW = f"For {RUN}, report the capture window and the bert_ffn host marker."
QUESTION = f"{WINDOW} According to PyTorch 2.7 official docs, what does export_chrome_trace export?"
STRICT = QUESTION + " Only answer if both parts are verified."
FOUR_GAPS = (f"{WINDOW} According to PyTorch 2.6 official docs, describe "
             "export_chrome_trace, ProfilerActivity, record_shapes, and on_trace_ready.")
BOOTSTRAP = """
from pathlib import Path
import sys
from agent.runtime import ToolTransport
from agent.service import main

flag = Path({flag!r})
execute = ToolTransport._execute

def fault(command, request, timeout):
    mode = flag.read_text(encoding="ascii")
    if request["name"] == "search_docs" and mode != "ready":
        if mode == "once":
            flag.write_text("ready", encoding="ascii")
        command = [sys.executable, "-c", "from time import sleep; sleep(12)"]
    return execute(command, request, timeout)

ToolTransport._execute = staticmethod(fault)
main()
"""


class NoModel:
    def chat(self, *_args, **_kwargs):
        raise AssertionError("A scoped diagnostic used a model")


class Faults:
    def __init__(self, root, *failures):
        self.transport = ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")
        self.failures = dict(failures)
        self.attempts = []

    def invoke(self, name, arguments, timeout):
        self.attempts.append((name, arguments))
        if codes := self.failures.get(name):
            return failure(codes.pop(0), "Injected evidence worker fault")
        return self.transport.invoke(name, arguments, timeout)


def run(question, transport, budget=None):
    return runtime.run(question, NoModel(), transport, budget=budget, verify_claims=True, complete_sources=True,
                       grounded_diagnostics=True, bind_trace_docs=True, bind_explicit_runs=True)


def check(result, root, reason, calls, sources, errors):
    assert (result["stop_reason"], result["tool_calls"], len(result["answer"]["references"])) == (reason, calls, sources)
    assert replay(result, require_references=True)["metrics"]["model_calls"] == 0
    audit_answer(result)
    tool_rows = [row for row in result["trace"] if row["event"] == "tool"]
    recorded_errors = [(row["result"].get("error") or {}).get("code") for row in tool_rows]
    assert [code for code in recorded_errors if code is not None] == list(errors)
    slotted = RegisteredReceiptReplay(root).audit(tool_rows)
    skipped = sum(code in TOOL_OPERATIONAL_ERRORS or code == "integrity_error" for code in errors)
    assert slotted == {"matched_tool_receipts": calls - skipped, "skipped_non_catalog_failures": skipped}
    coverage = result["answer"].get("window_coverage", {})
    return {"reason": reason, "attempts": calls, "cited_sources": sources, "tool_errors": list(errors),
            "retry": result["answer"].get("window_retry"), "trace_status": coverage.get("trace", {}).get("status"),
            "document_statuses": [row["status"] for row in coverage.get("documents", ())]}


def checkpoint_resume(root):
    class Interrupted(RuntimeError):
        pass

    class InterruptedStore(TaskStore):
        def checkpoint(self, lease, state, elapsed):
            super().checkpoint(lease, state, elapsed)
            if state["tool_calls"] == 2 and state["next_node"] == "tools":
                raise Interrupted("Worker stopped after saving the pending retry")

    with TemporaryDirectory(prefix="window-doc-checkpoint-") as folder:
        database = Path(folder) / "tasks.sqlite"
        store = InterruptedStore(database)
        token = store.new_session()
        spec = TaskSpec(question=QUESTION)
        task_id = store.create(token, spec, "recover-window-doc")["task_id"]
        transport = Faults(root, ("search_docs", ["tool_timeout"]))

        def snapshot():
            return source_snapshot(root, root / "evidence.sqlite", root / "corpus.sqlite")

        try:
            execute(store, token, task_id, NoModel(), transport, snapshot, evidence_only=True)
        except Interrupted:
            assert store.status(token, task_id)["status"] == "queued"
        else:
            raise AssertionError("The controlled checkpoint interruption was not reached")
        assert [row[0] for row in transport.attempts] == ["summarize_trace", "search_docs"]
        store = TaskStore(database)
        resumed = Faults(root)
        terminal = execute(store, token, task_id, NoModel(), resumed, snapshot, evidence_only=True)
        assert terminal["status"] == "answered"
        assert resumed.attempts == [transport.attempts[-1]]
        end = check(terminal["result"], root, "answered", 3, 3, ["tool_timeout"])
        event, = (item for item in store.inspect(token, task_id)["events"] if item["kind"] == "resumed")
        assert event["detail"] == {"cached_tool_attempts": 2, "next_node": "tools"}
        assert replay_task(terminal)["metrics"]["tool_calls"] == 3
        return {"cached_attempts": 2, "new_attempts": 1, "result": end}


def deadline_control(root):
    class Clock:
        now = 0

        def perf_counter(self):
            return self.now

    class DeadlineTransport(Faults):
        def __init__(self, root):
            super().__init__(root)
            self.timeouts = []

        def invoke(self, name, arguments, timeout):
            self.timeouts.append(timeout)
            if name == "search_docs":
                clock.now += timeout + 0.01
                return failure("tool_timeout", "Simulated expiry during the document lookup")
            value = super().invoke(name, arguments, timeout)
            clock.now += 3
            return value

    clock = Clock()
    transport = DeadlineTransport(root)
    with patch.object(runtime, "time", SimpleNamespace(perf_counter=clock.perf_counter)):
        result = run(QUESTION, transport, Budget(total_seconds=4, tool_timeout=2))
    assert transport.timeouts == [2, 1]
    end = check(result, root, "time_budget_exhausted", 2, 0, ["tool_timeout"])
    return end | {"per_tool_limits_seconds": transport.timeouts}


def http_checks(root):
    with TemporaryDirectory(prefix="window-doc-tool-timeout-") as scratch, socket.socket() as model:
        root_dir = Path(scratch)
        flag = root_dir / "tool-mode"
        flag.write_text("ready", encoding="ascii")
        model.bind(("127.0.0.1", 0))
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
            REPO, root_dir, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(model.getsockname()[1]), "--no-separate-evidence-worker"),
            bootstrap=BOOTSTRAP.format(flag=str(flag)),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = "Bearer " + token
            receipts = {}
            spec = TaskSpec(question=QUESTION, budget=Budget(tool_timeout=1.5)).model_dump(mode="json")
            for mode, reason, attempts, citations, errors in (
                ("once", "answered", 3, 3, ["tool_timeout"]),
                ("persistent", "partial_answer", 3, 2, ["tool_timeout", "tool_timeout"]),
                ("ready", "answered", 2, 3, []),
            ):
                flag.write_text(mode, encoding="ascii")
                payload = {"request_id": "window-doc-" + mode, "spec": spec}
                task_id = client.post("/v1/tasks", json=payload).raise_for_status().json()["task_id"]
                path = f"/v1/tasks/{task_id}"
                client.post(path + "/resume").raise_for_status()
                terminal = observe(client, path, "finished")
                assert terminal["status"] == reason
                receipts[mode] = check(terminal["result"], root, reason, attempts, citations, errors)
                repeated = client.post("/v1/tasks", json=payload).raise_for_status().json()
                assert repeated["task_id"] == task_id and repeated["result"] == terminal["result"]
            return receipts


def audit(root, http):
    cases = {
        "doc_busy_recovered": (QUESTION, {"search_docs": ["tool_busy"]}, 8, "answered", 3, 3, ["tool_busy"]),
        "trace_crash_recovered": (QUESTION, {"summarize_trace": ["tool_failed"]}, 8, "answered", 3, 3, ["tool_failed"]),
        "persistent_doc": (QUESTION, {"search_docs": ["tool_timeout"] * 2}, 8, "partial_answer", 3, 2,
                           ["tool_timeout"] * 2),
        "hard_call_limit": (QUESTION, {"search_docs": ["tool_timeout"]}, 2, "partial_answer", 2, 2, ["tool_timeout"]),
        "persistent_strict": (STRICT, {"search_docs": ["tool_timeout"] * 2}, 8, "tool_timeout", 3, 0,
                              ["tool_timeout"] * 2),
        "one_retry_for_two_failures": (QUESTION, {"summarize_trace": ["tool_busy"], "search_docs": ["tool_failed"]},
                                       8, "partial_answer", 3, 2, ["tool_busy", "tool_failed"]),
        "bad_integrity": (QUESTION, {"summarize_trace": ["integrity_error"]}, 8, "insufficient_evidence", 2, 0,
                          ["integrity_error"]),
        "four_missing": (FOUR_GAPS, {}, 8, "partial_answer", 5, 2, ["source_version_missing"] * 4),
    }
    results, sealed = {}, {}
    for name, (question, faults, limit, *expected) in cases.items():
        results[name] = run(question, Faults(root, *faults.items()), Budget(max_tools=limit))
        sealed[name] = check(results[name], root, *expected)
    assert sealed["one_retry_for_two_failures"]["retry"]["original_trace_index"] == 0
    mutations = (
        lambda row: row["answer"]["window_retry"].update(original_trace_index=0),
        lambda row: row["answer"].pop("window_retry"),
        lambda row: row["trace"][2]["arguments"].update(version="2.6"),
        lambda row: row["trace"][1]["result"]["error"].update(code="source_version_missing"),
    )
    for mutate in mutations:
        changed = deepcopy(results["doc_busy_recovered"])
        mutate(changed)
        try:
            replay(changed, require_references=True)
        except ReplayError:
            continue
        raise AssertionError("An altered retry proof passed replay")
    return {"runtime": sealed, "checkpoint_resume": checkpoint_resume(root), "deadline": deadline_control(root),
            "mutations_rejected": len(mutations), "http": http_checks(root) if http else {},
            "new_gpu_measurements": 0, "independent_cases": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--http", action="store_true")
    args = parser.parse_args()
    write_json(args.output, audit(args.root.resolve(), args.http))


if __name__ == "__main__":
    main()
