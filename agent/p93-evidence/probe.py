"""Interrupt the real HTTP client, then recover it through a temporary store outage."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.model_outage_probe import service
from agent.model_retry_probe import QUESTION, model_fixture
from agent.observability import replay
from agent.request_health import summarize
from agent.service_smoke import read_events


def launch(workdir, journal, port, token, *args):
    return subprocess.Popen([sys.executable, "-m", "agent.task_client", "--journal", str(journal),
                             "--port", str(port), "--wait-seconds", "24", *args],
                            cwd=workdir, env={**os.environ, "PROFILER_SESSION_TOKEN": token},
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def finish(process):
    stdout, stderr = process.communicate(timeout=30)
    if process.returncode:
        raise RuntimeError(f"Client returned {process.returncode}: {stderr.strip()}")
    return json.loads(stdout)


def stop(process):
    if process.poll() is None:
        process.kill()
    process.communicate(timeout=5)


def journal_state(journal):
    with closing(sqlite3.connect(journal.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        task_id, dispatched = db.execute("SELECT task_id, dispatched FROM task").fetchone()
        events = [json.loads(row[0]) for row in db.execute("SELECT payload FROM events ORDER BY id")]
        return task_id, bool(dispatched), events


def wait_for(check, timeout, failure):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(.05)
    raise RuntimeError(failure)


def exercise(client, workdir, port, scratch, entered, release, *, audit=None):
    journal, spans = scratch / "client.sqlite", scratch / "spans.jsonl"
    database = scratch / "tasks.sqlite"
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + token
    spec = scratch / "spec.json"
    write_json(spec, {"question": QUESTION, "required_sources": ["experiment"]})
    first = launch(workdir, journal, port, token, "--spec", str(spec))
    try:
        assert entered.wait(12), "Fixture model was not reached"
        task_id, dispatched, _ = journal_state(journal)
        assert dispatched and task_id is not None
        initial = read_events(client, task_id, wait_seconds=.1)
        assert [event["kind"] for event in initial].count("tool") == 1, initial
        wait_for(lambda: journal_state(journal)[2] == initial, 4, "Client did not commit the current event cursor")
    finally:
        stop(first)
    before = journal_state(journal)
    assert first.returncode != 0 and before == (task_id, True, initial)

    offline = database.with_suffix(".offline")

    def move():
        try:
            database.rename(offline)
            return True
        except PermissionError:
            return False

    wait_for(move, 2, "Could not temporarily remove the disposable task store")
    second = None
    try:
        try:
            second = launch(workdir, journal, port, token)

            def client_saw_outage():
                status_route = summarize(spans)["routes"].get("/v1/tasks/{id}", {})
                return status_route.get("failure_codes", {}).get("store_unavailable", 0) > 0

            wait_for(client_saw_outage, 6, "Client did not see a store-unavailable response")
        finally:
            offline.replace(database)
            release.set()
        receipt = finish(second)
    finally:
        if second is not None:
            stop(second)
    result = receipt["task"]
    server_events = read_events(client, task_id, wait_seconds=.25)
    _, _, stored = journal_state(journal)
    assert result["task_id"] == task_id and result["status"] == "answered"
    assert stored == server_events and stored[:len(initial)] == initial
    assert receipt["cursor"] == stored[-1]["id"]
    assert [event["id"] for event in stored] == sorted({event["id"] for event in stored})
    assert [event["kind"] for event in stored].count("dispatch_requested") == 1
    assert [event["kind"] for event in stored[len(initial):]].count("finished") == 1
    final_task = client.get(f"/v1/tasks/{task_id}").raise_for_status().json()
    assert result == final_task
    replay(result["result"], require_references=True)
    metric = result["result"]["answer"]["claims"][0]["trace_metrics"]
    assert metric == [{"field": "kernel_events", "value": 639, "unit": "count"}]
    with closing(sqlite3.connect(database)) as db:
        registered = [row[0] for row in db.execute("SELECT id FROM tasks ORDER BY id")]
    assert registered == [task_id]
    if audit is not None:
        routes = {"/v1/tasks/{id}", "/v1/tasks/{id}/events"}
        rows = [json.loads(line) for line in spans.read_text(encoding="utf-8").splitlines()]
        audit.update({"journal_task_id_before": before[0], "journal_events_before": before[2],
                      "journal_events_after": stored, "server_events": server_events,
                      "client_task": receipt, "server_task": final_task, "registered_ids": registered,
                      "http_spans": [row for row in rows if row["name"] == "service.request"
                                     and row["attributes"]["route"] in routes]})
    return {"model_fixture": True, "registered_tasks": 1, "dispatch_requests": 1,
            "client_process_interrupted": True, "store_unavailable_observed": True,
            "initial_cursor": initial[-1]["id"], "final_cursor": receipt["cursor"],
            "event_kinds": [event["kind"] for event in stored],
            "status": result["status"], "trace_metric": metric[0]}, receipt, token, journal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--audit-output", type=Path, help="Save the journal, HTTP, SSE and model evidence for offline review")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    entered, release = Event(), Event()

    def hold_model():
        entered.set()
        release.wait(25)

    with TemporaryDirectory(prefix="profiler-http-client-") as folder, model_fixture(before_chat=hold_model) as fixture:
        model_port, model = fixture
        model["mode"] = "ready"
        scratch = Path(folder)
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=8, trust_env=False) as client, service(
            args.workdir, scratch, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(model_port), "--telemetry-file", str(scratch / "spans.jsonl")),
        ):
            try:
                audit = {} if args.audit_output is not None else None
                proof, receipt, token, journal = exercise(client, args.workdir, port, scratch, entered, release,
                                                          audit=audit)
            finally:
                release.set()
        offline = launch(args.workdir, journal, port, token)
        try:
            offline_receipt = finish(offline)
            assert offline_receipt == receipt
        finally:
            stop(offline)
        assert model["calls"].count("/api/chat") == 1
        proof |= {"offline_replay_matches": True, "model_calls": 1}
        if audit is not None:
            audit.update({"offline_task": offline_receipt, "model_routes": model["calls"], "observations": proof})
    write_json(args.output, proof)
    if args.audit_output is not None:
        write_json(args.audit_output, audit)
    print(json.dumps(proof, ensure_ascii=False))


if __name__ == "__main__":
    main()
