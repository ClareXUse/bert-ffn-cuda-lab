"""Check the operator report on a running local service through an outage and recovery."""

import argparse
import json
from pathlib import Path
import socket
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import httpx

from .assemble_development import write_json
from .evidence_dispatch_probe import finish, slow_model, specification
from .model_outage_probe import QUESTIONS, observe as wait_for_event, service
from .service_smoke import read_events


def health(store):
    raw = subprocess.check_output([sys.executable, "-m", "agent.task_health", "--store", str(store)], timeout=12)
    return json.loads(raw)


def exercise(args, temp, client, service_port, fixture, blocked_port):
    upstream, entered, release, calls = fixture
    location = (args.root, args.db, args.corpus)
    flag = temp / "redirect-model"
    flag.touch()
    store = temp / "tasks.sqlite"
    specs = specification()
    specs["stalled"]["budget"] = {"total_seconds": 30, "model_timeout": 5, "model_retries": 0}
    specs["model-second"]["budget"] = {"total_seconds": 70, "model_timeout": 30, "model_retries": 0}
    if args.live_model:
        specs["model-second"]["question"] = QUESTIONS["recorded_measurement"]

    def register(key, spec):
        reply = client.post("/v1/tasks", json={"request_id": key, "spec": specs[spec]})
        return reply.raise_for_status().json()["task_id"]

    def resume(task, **params):
        reply = client.post(f"/v1/tasks/{task}/resume", params=params)
        assert reply.raise_for_status().json()["scheduled"]

    def model_error(task):
        return wait_for_event(client, f"/v1/tasks/{task}", "worker_error")

    with service(Path.cwd(), temp, client, service_port, flag, upstream, *location,
                 options=("--no-separate-evidence-worker",)):
        token = client.post("/v1/sessions").raise_for_status().json()["token"]
        client.headers["Authorization"] = "Bearer " + token
        registered = register("dormant", "model-first")
        cancelled = register("cancelled", "model-first")
        stalled = register("stalled", "stalled")
        expired = register("expired", "model-second")
        normal = register("normal", "model-first")
        client.post(f"/v1/tasks/{cancelled}/cancel").raise_for_status()
        resume(stalled)
        assert entered.wait(8), "The stalled model request never started"
        resume(expired, queue_wait_seconds=.5)
        resume(normal)
        congested = health(store)
        assert congested["states"].get("running") == 1 and congested["states"].get("queued", 0) >= 1
        assert congested["states"]["registered"] == 1 and congested["queue_depth_all_tasks"] >= 2
        outcomes = finish(client, {"stalled": stalled, "expired": expired, "normal": normal})
        assert [outcomes[key]["result"]["stop_reason"] for key in outcomes] == ["model_timeout", "queue_wait_timeout", "answered"]
        assert calls == ["stalled", "model-first"]
        release.set()

    with service(Path.cwd(), temp, client, service_port, flag, blocked_port, *location):
        parked = register("retry", "model-second")
        resume(parked)
        waiting = model_error(parked)
        assert waiting["status"] == "queued" and waiting["result"]["stop_reason"] == "model_unavailable"
        deferred = health(store)
        assert deferred["states"]["waiting_for_retry"] == 1
        assert deferred["worker_errors"] == {"model_unavailable": 1}
        assert deferred["terminal_reasons"] == {"answered": 1, "cancelled": 1, "model_timeout": 1, "queue_wait_timeout": 1}
        assert deferred["queue_depth_all_tasks"] == 0

    if args.live_model:
        flag.unlink()
    with service(Path.cwd(), temp, client, service_port, flag, upstream, *location):
        resume(parked)
        recovered = finish(client, {"recovered": parked})["recovered"]
        assert recovered["status"] == "answered", (recovered["status"], recovered["result"]["stop_reason"])
        result = recovered["result"]
        claims = [item for row in result["answer"]["claims"] for item in row.get("trace_metrics", ())]
        assert {"field": "kernel_events", "unit": "count", "value": 639} in claims
        assert any(row["kind"] == "resumed" and row["detail"]["cached_tool_attempts"] == 1 for row in recovered["events"])
        completed = health(store)
        assert completed["states"] == {"answered": 2, "cancelled": 1, "failed": 2, "registered": 1}
        assert completed["resumed_tasks"] == completed["resume_attempts"] == 1
        assert completed["timings"]["dispatch_to_queue_timeout"]["count"] == 1
        assert completed["timings"]["dispatch_to_first_start"]["count"] == 3
        assert completed["timings"]["first_start_to_terminal"]["count"] == 3
        assert completed["timings"]["created_to_terminal"]["count"] == 5
        exported = json.dumps([congested, deferred, completed])
        assert all(secret not in exported for secret in (token, registered, cancelled, stalled, expired, normal, parked, "Probe"))
        receipts = {name: [{"kind": row["kind"], "at": row["at"]}
                           for row in read_events(client, task, wait_seconds=.2)]
                    for name, task in (("registered", registered), ("cancelled", cancelled), ("stalled", stalled),
                                       ("expired", expired), ("normal", normal), ("recovered", parked))}

    def elapsed(task, before, after):
        begin = next(row["at"] for row in receipts[task] if row["kind"] == before)
        end = next(row["at"] for row in receipts[task] if row["kind"] == after)
        return 1000 * (end - begin)

    executed = ("stalled", "normal", "recovered")
    intervals = {
        "dispatch_to_first_start": [elapsed(name, "dispatch_requested", "started") for name in executed],
        "dispatch_to_queue_timeout": [elapsed("expired", "dispatch_requested", "queue_wait_timeout")],
        "first_start_to_terminal": [elapsed(name, "started", "finished") for name in executed],
        "created_to_terminal": ([elapsed(name, "created", "finished") for name in executed]
                                + [elapsed("expired", "created", "queue_wait_timeout"), elapsed("cancelled", "created", "cancelled")]),
    }
    for name, values in intervals.items():
        # The largest value is the nearest-rank P95 for these samples (at most five).
        assert completed["timings"][name] == {"count": len(values), "p50_ms": round(median(values), 3),
                                               "p95_ms": round(max(values), 3)}
    return {"recovery_backend": "local_ollama" if args.live_model else "loopback_model_fixture",
            "congested": congested, "deferred": deferred, "completed": completed,
            "event_receipts": receipts, "timings_recomputed_from_sse": True,
            "recovery_cached_tools": 1, "recovery_model_calls": sum(row["event"] == "model" for row in result["trace"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "db", "corpus", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--live-model", action="store_true", help="Use the installed local model for the final recovery")
    args = parser.parse_args()
    for option in ("root", "db", "corpus"):
        setattr(args, option, getattr(args, option).resolve(strict=True))
    with TemporaryDirectory(prefix="profiler-task-health-") as folder, slow_model() as fixture, socket.socket() as blocked:
        blocked.bind(("127.0.0.1", 0))
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client:
            result = exercise(args, Path(folder), client, port, fixture, blocked.getsockname()[1])
    write_json(args.output, result)
    print(json.dumps(result["completed"]["terminal_reasons"]))


if __name__ == "__main__":
    main()
