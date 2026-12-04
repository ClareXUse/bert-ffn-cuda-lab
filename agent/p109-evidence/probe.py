"""Capture operational failures through HTTP and recheck their receipts after shutdown."""

import argparse
from contextlib import closing
from copy import deepcopy
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

import httpx

REPO = Path.cwd().resolve()
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.eval_freeze import hash_bytes
from agent.evaluation_snapshot import encode
from agent.model_outage_probe import service
from agent.model_retry_probe import QUESTION, model_fixture, wait_for
from agent.runtime import Budget
from agent.task_client import Journal
from agent.task_evidence import FORMAT
from agent.task_store import TaskSpec


def command(module, *args, token=None, expected=0):
    env = {**os.environ, "PROFILER_SESSION_TOKEN": token} if token is not None else None
    result = subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=REPO, env=env, timeout=26,
                            capture_output=True, encoding="utf-8", check=False)
    if result.returncode != expected:
        raise RuntimeError(f"{module} ended with {result.returncode}: {result.stderr.strip()}")
    return json.loads(result.stdout) if result.stdout else result.stderr.strip()


def capture(client, scratch, port, token, name, *, cancel=None):
    path = scratch / f"{name}.sqlite"
    spec = TaskSpec(question=QUESTION, required_sources=["experiment"], budget=Budget(model_retries=0))
    with closing(sqlite3.connect(path)) as db:
        journal = Journal(db, str(client.base_url).rstrip("/"), token, spec)
        payload = {"spec": spec.model_dump(mode="json"), "request_id": journal.task()["request_id"]}
        task_id = client.post("/v1/tasks", json=payload).raise_for_status().json()["task_id"]
        journal.bind(task_id)
        if cancel != "before_start":
            client.post(f"/v1/tasks/{task_id}/resume", params={"retry_model": "true"}).raise_for_status()
            journal.mark_dispatched()
    if cancel == "during_retry":
        wait_for(client, task_id, "model_retry_scheduled")
    if cancel is not None:
        assert client.post(f"/v1/tasks/{task_id}/cancel").raise_for_status().json()["status"] == "cancelled"
    final = command("agent.task_client", "--journal", path, "--port", port, token=token, expected=4)
    return path, final["task"]


def reject_edit(scratch, name, original, edit, error, *, outcome_format=None):
    bundle = deepcopy(original)
    payload = bundle["payload"]
    edit(payload)
    if outcome_format is not None:
        bundle["format"] = outcome_format
    bundle["payload_sha256"] = hash_bytes(encode(payload))
    target = scratch / f"invalid-{name}.json"
    target.write_bytes(encode(bundle) + b"\n")
    assert error in command("agent.task_evidence", "verify", "--input", target, expected=2)


def controls(bundle, scratch):
    def retry(payload):
        next(row for row in payload["events"] if row["kind"] == "model_retry_scheduled")["detail"]["attempt"] = 2

    def terminal(payload):
        next(row for row in payload["events"] if row["kind"] == "finished")["detail"]["reason"] = "model_http_error"

    def tool(payload):
        payload["task"]["result"]["tool_calls"] = 0

    reject_edit(scratch, "retry", bundle, retry, "Model retry history")
    reject_edit(scratch, "terminal", bundle, terminal, "terminal event differs")
    reject_edit(scratch, "tool", bundle, tool, "tool count")
    return {"changed_retry_attempt_rejected": True, "changed_terminal_cause_rejected": True,
            "changed_tool_count_rejected": True}


def reject_failure_as_answer(bundle, scratch):
    def relabel(payload):
        payload["task"]["status"] = "insufficient_evidence"
        next(row for row in payload["events"] if row["kind"] == "finished")["detail"]["status"] = "insufficient_evidence"

    reject_edit(scratch, "relabel", bundle, relabel, "operational failure cannot be verified as an answer",
                outcome_format=FORMAT)


def compare(root, scratch, captured, token, baseline, bundle_dir=None):
    receipts = {}
    for name, (path, final) in captured.items():
        before = path.read_bytes()
        dest = scratch / f"{name}.json"
        exported = command("agent.task_evidence", "export", "--journal", path, "--output", dest,
                           expected=2 if baseline else 0)
        if baseline:
            assert "completed answer with a replayable result" in exported and not dest.exists()
            receipts[name] = {"status": final["status"], "stop_reason": final["result"]["stop_reason"],
                              "offline_export_rejected": True}
            continue
        raw = dest.read_bytes()
        bundle = json.loads(raw)
        assert final == bundle["payload"]["task"] and token.encode() not in raw and before == path.read_bytes()
        report = command("agent.task_evidence", "verify", "--input", dest, "--expected-sha256", exported["sha256"],
                         "--root", root)
        assert report.pop("sha256") == hash_bytes(raw) and report.pop("task_id") == final["task_id"]
        report.pop("event_cursor")
        assert report["status"] == final["status"] and report["stop_reason"] == final["result"]["stop_reason"]
        if bundle_dir is not None:
            with (bundle_dir / dest.name).open("xb") as public:
                public.write(raw)
        if name == "retry_exhausted":
            report["controls"] = controls(bundle, scratch)
        if name == "model_http_failure":
            reject_failure_as_answer(bundle, scratch)
            report["controls"] = {"failure_relabelled_as_an_answer_rejected": True}
        receipts[name] = report
    if not baseline:
        original = {key: value for key, value in receipts["retry_exhausted"].items() if key != "controls"}
        assert captured["retry_exhausted"][1]["task_id"] != captured["retry_reproduced"][1]["task_id"]
        assert original == receipts["retry_reproduced"]
        assert original["model_retry_causes"] == ["model_not_installed"] * 3 and original["resumed_retries"] == 3
        assert receipts["cancel_during_retry"]["model_retry_causes"] == ["model_not_installed"]
        assert receipts["cancel_during_retry"]["resumed_retries"] == 0
        assert not receipts["cancel_before_start"]["trace_available"]
        assert receipts["model_http_failure"]["model_errors"] == ["model_http_error"]
        assert all(row["references"] == 0 for row in receipts.values())
        assert [row["registered_replay"]["matched_tool_receipts"] for row in receipts.values()] == [0, 1, 1, 1, 1]
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--bundle-dir", type=Path, help="Existing directory for the checked public task exports")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    with TemporaryDirectory(prefix="profiler-failure-evidence-") as folder, model_fixture() as (upstream, model):
        scratch = Path(folder)
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client, service(
            REPO, scratch, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(upstream)),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {token}"
            captured = {}
            for name, mode, cancel, reason in (
                ("cancel_before_start", "ready", "before_start", "cancelled"),
                ("retry_exhausted", "empty", None, "model_retry_exhausted"),
                ("retry_reproduced", "empty", None, "model_retry_exhausted"),
                ("cancel_during_retry", "empty", "during_retry", "cancelled"),
                ("model_http_failure", "chat_error", None, "model_http_error"),
            ):
                model["mode"] = mode
                captured[name] = capture(client, scratch, port, token, name, cancel=cancel)
                assert captured[name][1]["result"]["stop_reason"] == reason
        receipts = compare(root, scratch, captured, token, args.baseline, args.bundle_dir)
        assert model["calls"].count("/api/chat") == 1
    write_json(args.output, {"cases": receipts, "service_stopped_before_export": True, "new_gpu_samples": 0,
                             "model_protocol_fixture": True, "fixture_chat_attempts": 1})


if __name__ == "__main__":
    main()
