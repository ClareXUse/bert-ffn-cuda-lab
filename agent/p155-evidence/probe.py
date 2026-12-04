"""Verify portable retry summaries and the durable event history behind them."""

import argparse
from contextlib import closing
from copy import deepcopy
from importlib import import_module
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.eval_freeze import hash_bytes
from agent.evaluation_snapshot import encode
from agent.model_outage_probe import service
from agent.observability import replay_receipt
from agent.runtime import Budget
from agent.task_client import Journal
from agent.task_evidence import export, verify_bytes
from agent.task_store import TaskSpec, TaskStore, execute
from agent.tasks import source_snapshot


recovery = import_module("agent.p154-evidence.probe")
QUESTION = recovery.QUESTION


def export_and_check(root, journal, output, expected, owner):
    sealed = export(journal, output)
    raw = output.read_bytes()
    payload, summary = verify_bytes(raw, expected_sha256=sealed["sha256"], root=root)
    report = replay_receipt(raw)
    assert owner.encode("ascii") not in raw and report["terminal_events_verified"] is True
    assert report["metrics"]["tool_calls"] == 3 and report["metrics"]["model_calls"] == 0
    outcome = report["outcome"]
    assert outcome["status"] == expected and summary["status"] == expected
    for key in ("window_coverage", "window_retry", "window_execution"):
        assert outcome[key] == summary[key] == sealed[key]
    assert QUESTION.encode("utf-8") not in encode(report) and recovery.RUN.encode("ascii") not in encode(report)
    retry = outcome["window_retry"]
    covered = outcome["window_coverage"]
    assert (retry["tool"], retry["original_attempt"], retry["retry_attempt"]) == ("search_docs", 2, 3)
    assert retry["original_error"] == "tool_timeout"
    assert retry["retry_status"] == ("ok" if expected == "answered" else "error")
    assert retry["retry_error"] == (None if expected == "answered" else "tool_timeout")
    trace = covered["trace"]
    document, = covered["documents"]
    assert trace == {"attempt": 1, "status": "verified", "citations": ["E1", "E2"]}
    assert document == {"fact": "profiler_export_trace", "version": "2.7", "attempt": 3,
                        "status": "verified" if expected == "answered" else "tool_timeout",
                        "citations": ["E3"] if expected == "answered" else []}
    attempts = [row for row in report["steps"] if row["step"] == "tool"]
    for item in (trace, document):
        step = attempts[item["attempt"] - 1]
        assert set(item["citations"]) <= {candidate["id"] for candidate in step["candidates"]}
        assert len(step["receipt_sha256"]) == 64
    catalog = summary["registered_replay"]
    assert catalog["matched_tool_receipts"] == (2 if expected == "answered" else 1)
    detail = outcome["window_execution"]
    pending = next(row for row in payload["events"] if row["id"] == detail["retry_pending_checkpoint_event_id"])
    assert pending["kind"] == "checkpoint" and pending["detail"] == {"next_node": "tools", "tool_attempts": 2}
    resumes = [{key: value for key, value in row.items() if key != "event_id"} for row in detail["resumptions"]]
    return payload, {"status": expected, "coverage": covered, "retry": retry, "resumptions": resumes,
                     "registered_receipts": catalog}


def checkpoint_case(root, folder):
    class Interrupted(RuntimeError):
        pass

    class InterruptedStore(TaskStore):
        def checkpoint(self, lease, state, elapsed):
            super().checkpoint(lease, state, elapsed)
            if state["tool_calls"] == 2 and state["next_node"] == "tools":
                raise Interrupted

    database = folder / "tasks.sqlite"
    store = InterruptedStore(database)
    owner = store.new_session()
    spec = TaskSpec(question=QUESTION)
    task_id = store.create(owner, spec, "portable-window-recovery")["task_id"]

    def snapshot():
        return source_snapshot(root, root / "evidence.sqlite", root / "corpus.sqlite")

    try:
        execute(store, owner, task_id, recovery.NoModel(), recovery.Faults(root, ("search_docs", ["tool_timeout"])),
                snapshot, evidence_only=True)
    except Interrupted:
        assert store.status(owner, task_id)["status"] == "queued"
    else:
        raise AssertionError("The interruption after the saved checkpoint did not occur")
    store = TaskStore(database)
    transport = recovery.Faults(root)
    execute(store, owner, task_id, recovery.NoModel(), transport, snapshot, evidence_only=True)
    assert [name for name, _ in transport.attempts] == ["search_docs"]
    terminal = store.status(owner, task_id, include_event_receipt=True)
    receipt = terminal.pop("event_receipt")
    _, events = store.event_page(owner, task_id, 0)
    journal_path = folder / "client.sqlite"
    with closing(sqlite3.connect(journal_path)) as database:
        journal = Journal(database, "http://127.0.0.1:8000", owner, spec)
        journal.bind(task_id)
        for event in events:
            journal.record(event)
        journal.finish(terminal, receipt)
    payload, result = export_and_check(root, journal_path, folder / "checkpoint.json", "answered", owner)
    assert result["resumptions"] == [{"cached_tool_attempts": 2, "next_node": "tools"}]
    return payload, result


def http_cases(root, folder):
    flag = folder / "tool-mode"
    flag.write_text("ready", encoding="ascii")
    with socket.socket() as model, socket.socket() as reserve:
        model.bind(("127.0.0.1", 0))
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
        reserve.close()
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
            REPO, folder, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(model.getsockname()[1]), "--no-separate-evidence-worker"),
            bootstrap=recovery.BOOTSTRAP.format(flag=str(flag)),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            spec_path = folder / "spec.json"
            write_json(spec_path, TaskSpec(question=QUESTION, budget=Budget(tool_timeout=1.5)).model_dump(mode="json"))
            results = {}
            for mode, status in (("once", "answered"), ("persistent", "partial_answer")):
                flag.write_text(mode, encoding="ascii")
                journal = folder / f"client-{mode}.sqlite"
                run = subprocess.run([sys.executable, "-m", "agent.task_client", "--port", str(port),
                                      "--spec", str(spec_path), "--journal", str(journal)],
                                     cwd=REPO, env={**os.environ, "PROFILER_SESSION_TOKEN": token, "PYTHONIOENCODING": "utf-8"},
                                     capture_output=True, encoding="utf-8", timeout=35)
                assert run.returncode == 0, (run.returncode, run.stderr)
                assert json.loads(run.stdout)["task"]["status"] == status
                _, results[mode] = export_and_check(root, journal, folder / f"{mode}.json", status, token)
                assert results[mode]["resumptions"] == []
            return results


def reject_changes(payload, root):
    index = next(i for i, item in enumerate(payload["events"])
                 if item["kind"] == "checkpoint" and item["detail"] == {"next_node": "tools", "tool_attempts": 2})
    mutations = ("cached_count", "resume_node", "checkpoint_node", "remove_pending_checkpoint", "retry_identity")
    for change in mutations:
        candidate = deepcopy(payload)
        resumed = next(row for row in candidate["events"] if row["kind"] == "resumed")
        if change == "cached_count":
            resumed["detail"]["cached_tool_attempts"] = 0
        elif change == "resume_node":
            resumed["detail"]["next_node"] = "model"
        elif change == "checkpoint_node":
            candidate["events"][index]["detail"]["next_node"] = "model"
        elif change == "remove_pending_checkpoint":
            candidate["events"].pop(index)
            candidate["event_receipt"]["count"] -= 1
        else:
            candidate["task"]["result"]["answer"]["window_retry"]["original_trace_index"] = 0
        resealed = encode({"format": "profiler-task-evidence/1", "payload": candidate,
                           "payload_sha256": hash_bytes(encode(candidate))}) + b"\n"
        try:
            verify_bytes(resealed, root=root)
        except ValueError:
            continue
        raise AssertionError(f"A modified checkpoint or retry passed verification: {change}")
    return list(mutations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--http", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    with TemporaryDirectory(prefix="profiler-portable-window-") as folder:
        payload, checkpoint = checkpoint_case(root, Path(folder))
        rejected = reject_changes(payload, root)
    http = {}
    if args.http:
        with TemporaryDirectory(prefix="profiler-http-window-export-") as folder:
            http = http_cases(root, Path(folder))
    write_json(args.output, {"checkpoint": checkpoint, "http": http, "mutations_rejected": rejected,
                             "new_gpu_measurements": 0, "independent_cases": 0})


if __name__ == "__main__":
    main()
