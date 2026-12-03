"""Exercise persisted admission and task draining against a local service process."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event

import httpx

from .assemble_development import write_json
from .model_outage_probe import service
from .model_retry_probe import QUESTION, model_fixture, submit, wait_for
from .observability import replay
from .service_smoke import read_events


PAUSED = "task_admission_paused"
BUDGET = 45


def operator(store, operation, *options, expected=0):
    completed = subprocess.run([sys.executable, "-m", "agent.task_admission", "--store", str(store), operation, *options],
                               capture_output=True, encoding="utf-8", timeout=18, check=False)
    assert completed.returncode == expected, completed.stderr
    return json.loads(completed.stdout)


def register(client, request):
    return client.post("/v1/tasks", json={"request_id": request, "spec": {
        "question": QUESTION, "required_sources": ["experiment"],
        "budget": {"total_seconds": BUDGET, "model_retries": 0},
    }})


def rejected(response):
    assert response.status_code == 503 and response.headers["Retry-After"] == "1"
    assert response.json()["error"]["code"] == PAUSED
    return {"status": response.status_code, "code": PAUSED}


def exercise(client, launch, store, model, entered, release):
    with ExitStack() as cleanup:
        cleanup.enter_context(service(*launch, options=("--model-port", str(model[0]), "--prometheus-metrics")))
        cleanup.callback(release.set)
        token = client.post("/v1/sessions").raise_for_status().json()["token"]
        client.headers["Authorization"] = "Bearer " + token
        active = submit(client, "active", budget=BUDGET, opt_in=False)
        assert entered.wait(10), "Active task did not reach held model generation"
        follower = submit(client, "defined-before-drain", budget=BUDGET, opt_in=False)
        parked = register(client, "registered-before-drain").raise_for_status().json()["task_id"]
        path = f"/v1/tasks/{parked}/resume"
        pending = operator(store, "close", "--wait-seconds", ".1", expected=3)
        assert pending == {"paused": True, "drained": False, "manual_tasks": 1,
                           "active_leases": 1, "queue_depth": 2}
        denied = {"new_task": rejected(register(client, "during-drain")),
                  "new_queue_entry": rejected(client.post(path)),
                  "immediate_dispatch": rejected(client.post(path, params={"queued": "false"}))}
        duplicate = register(client, "active").raise_for_status().json()
        assert duplicate["task_id"] == active
        scheduled = client.post(f"/v1/tasks/{follower}/resume").raise_for_status().json()
        assert scheduled["scheduled"] and scheduled["task_id"] == follower
        assert client.get(f"/v1/tasks/{active}").raise_for_status().json()["status"] == "running"
        events_during = read_events(client, active, wait_seconds=.1)
        assert [event["kind"] for event in events_during].count("tool") == 1
        exposition = client.get("/metrics").raise_for_status().text
        for route, count in (("/v1/tasks", 1), ("/v1/tasks/{id}/resume", 2)):
            assert f'profiler_http_failures_total{{route="{route}",reason="{PAUSED}"}} {count}' in exposition.splitlines()

        release.set()
        results = [wait_for(client, task, "finished") for task in (active, follower)]
        assert all(item["status"] == "answered" for item in results)
        for item in results:
            replay(item["result"], require_references=True)
            assert item["result"]["answer"]["claims"][0]["trace_metrics"] == [
                {"field": "kernel_events", "unit": "count", "value": 639}]
            assert [event["kind"] for event in item["events"]].count("dispatch_requested") == 1
        drained = operator(store, "close", "--wait-seconds", "1")
        assert drained == {"paused": True, "drained": True, "manual_tasks": 1,
                           "active_leases": 0, "queue_depth": 0}
    with service(*launch, options=("--model-port", str(model[0]),)):
        assert operator(store, "status") == drained
        denied["after_restart"] = rejected(register(client, "after-restart-still-closed"))
        reopened = operator(store, "open")
        assert reopened["paused"] is False
        fresh = register(client, "after-reopen").raise_for_status()
        assert fresh.status_code == 201
        assert client.get(f"/v1/tasks/{follower}").raise_for_status().json()["status"] == "answered"
    assert model[1]["calls"].count("/api/chat") == 2
    return {"model_fixture": True, "initial_timeout": pending, "request_rejections": denied,
            "duplicate_registration_same_task": True, "duplicate_durable_dispatch": "retained",
            "completed_while_draining": 2, "drained": drained, "reopened_registration_http": fresh.status_code,
            "metrics_match_http": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    entered, release = Event(), Event()

    def hold_model():
        entered.set()
        release.wait(24)

    with TemporaryDirectory(prefix="profiler-task-drain-") as directory, model_fixture(before_chat=hold_model) as model:
        scratch = Path(directory)
        model[1]["mode"] = "ready"
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=8, trust_env=False,
                          headers={"Connection": "close"}) as client:
            launch = (Path.cwd(), scratch, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite")
            result = exercise(client, launch, scratch / "tasks.sqlite", model, entered, release)
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
