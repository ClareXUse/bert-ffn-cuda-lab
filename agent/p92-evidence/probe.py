"""Exercise a temporary task volume outage against a running loopback service."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import socket
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.model_outage_probe import QUESTIONS, service
from agent.observability import replay
from agent.readiness import CACHE_SECONDS
from agent.service_smoke import read_events
from agent.task_store import TaskStore
from agent.tasks import source_snapshot


def response(reply):
    try:
        body = reply.json()
    except ValueError:
        body = None
    return {"status": reply.status_code, "retry_after": reply.headers.get("Retry-After"), "body": body}


def dispatcher_failure(client, task_path):
    # Only the disposable store used by this probe has this table removed.
    with closing(sqlite3.connect(task_path)) as db, db:
        db.execute("DROP TABLE task_model_retries")
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        readiness = response(client.get("/ready"))
        if readiness["status"] == 503:
            assert readiness["body"]["checks"]["task_store"]["code"] == "dispatcher_stopped"
            return readiness
        time.sleep(.1)
    raise AssertionError("Readiness stayed healthy after the dispatcher stopped")


def run(client, task_path, root, *, baseline, audit=None):
    store = TaskStore(task_path, lease_seconds=5)
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + token
    spec = {"question": QUESTIONS["missing_measurement"], "budget": {"total_seconds": 30}}
    registered = client.post("/v1/tasks", json={"request_id": "recover-existing-task", "spec": spec})
    registered = response(registered.raise_for_status())
    task_id = registered["body"]["task_id"]
    path = f"/v1/tasks/{task_id}"
    snapshot = source_snapshot(root, root / "evidence.sqlite", root / "corpus.sqlite")
    store.acquire(token, task_id, snapshot)
    client.post(path + "/resume").raise_for_status()
    initial = read_events(client, task_id, wait_seconds=.1)
    before = response(client.get("/ready"))
    assert before["status"] == 200
    assert [event["kind"] for event in initial] == ["created", "started", "dispatch_requested"]

    offline_path = task_path.with_suffix(".offline")
    move_deadline = time.monotonic() + 2
    while True:
        try:
            task_path.rename(offline_path)
            break
        except PermissionError:
            if time.monotonic() >= move_deadline:
                raise
            time.sleep(.025)
    try:
        time.sleep(CACHE_SECONDS + .1)
        unavailable = response(client.get(path))
        not_ready = response(client.get("/ready"))
        live = client.get("/health").raise_for_status().json()
        replacement_created = task_path.exists()
    finally:
        offline_path.replace(task_path)
    time.sleep(CACHE_SECONDS + .1)
    after = response(client.get("/ready"))
    assert after["status"] == 200 and live == {"status": "ok"}
    started = time.monotonic()
    recovered = []
    cursor = initial[-1]["id"]
    while time.monotonic() - started < (6 if baseline else 12):
        batch = read_events(client, task_id, cursor, wait_seconds=.5)
        if batch:
            recovered.extend(batch)
            cursor = batch[-1]["id"]
        if any(row["kind"] == "finished" for row in recovered):
            break
    task = client.get(path).raise_for_status().json()
    kinds = [row["kind"] for row in recovered]
    event_ids = [item["id"] for item in recovered]
    assert event_ids == sorted(set(event_ids)) and all(item > initial[-1]["id"] for item in event_ids)
    assert not_ready["status"] == 503
    if baseline:
        assert replacement_created and unavailable["status"] == 500
        assert task["status"] == "running" and not kinds
    else:
        assert not replacement_created and unavailable["status"] == 503 and unavailable["retry_after"] == "1"
        assert unavailable["body"]["error"]["code"] == "store_unavailable"
        assert not_ready["body"]["checks"]["task_store"] == {"status": "unavailable", "code": "file_missing"}
        assert task["status"] == "partial_answer", (task["status"], (task["result"] or {}).get("stop_reason"), kinds)
        assert kinds[0] == "resumed" and kinds[-1] == "finished" and kinds.count("tool") == 1
        assert "worker_error" not in kinds
        assert recovered[0]["detail"]["cached_tool_attempts"] == 0
        assert task["result"]["tokens"] == {"input": 0, "output": 0}
        assert task["result"]["answer"]["refusal_evidence"]["missing_metrics"] == ["sm_occupancy"]
        replay(task["result"], require_references=True)
    receipt = {"baseline": baseline, "readiness_before": before, "readiness_during": not_ready,
               "health_during": live, "task_http_during": unavailable, "replacement_created": replacement_created,
               "readiness_after": after, "resumed_events": kinds, "final_status": task["status"],
               "tokens": (task["result"] or {}).get("tokens")}
    if not baseline:
        receipt["stopped_dispatcher"] = dispatcher_failure(client, task_path)
    if audit is not None:
        audit.update({"registered": registered, "initial_events": initial, "recovered_events": recovered,
                      "final_task": task, "observations": receipt})
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--audit-output", type=Path, help="Save the HTTP and SSE evidence for offline review")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    with TemporaryDirectory(prefix="profiler-store-outage-") as directory, socket.socket() as model:
        model.bind(("127.0.0.1", 0))
        scratch = Path(directory)
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=8, trust_env=False,
                          headers={"Connection": "close"}) as client, service(
            args.workdir, scratch, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(model.getsockname()[1])),
        ):
            audit = {} if args.audit_output is not None else None
            result = run(client, scratch / "tasks.sqlite", root, baseline=args.baseline, audit=audit)
    write_json(args.output, result)
    if args.audit_output is not None:
        write_json(args.audit_output, audit)
    print(json.dumps({key: result[key] for key in ("replacement_created", "final_status", "resumed_events")}))


if __name__ == "__main__":
    main()
