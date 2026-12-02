"""Measure durable queue expiry under a full burst behind a stalled model request."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import time

import httpx

from .assemble_development import write_json
from .evidence_dispatch_probe import event, finish, slow_model, specification
from .model_outage_probe import service
from .service import QUEUE_LIMIT
from .service_smoke import read_events
from .task_store import QUEUE_WAIT_TIMEOUT


WAIT_SECONDS = 1.5


def burst(client, entered, release, calls, baseline):
    specs = specification()
    specs["stalled"]["budget"]["model_timeout"] = 10

    def register(key, spec):
        result = client.post("/v1/tasks", json={"request_id": key, "spec": spec}).raise_for_status()
        return result.json()["task_id"]

    stalled = register("stalled", specs["stalled"])
    survivor = register("survivor", specs["model-first"])
    batch = [register(f"burst-{index}", specs["model-second"]) for index in range(QUEUE_LIMIT - 1)]

    def resume(task, **params):
        return client.post(f"/v1/tasks/{task}/resume", params=params)

    def status(task):
        return client.get(f"/v1/tasks/{task}").raise_for_status().json()

    def admission(response):
        body = response.json()
        return {"http_status": response.status_code, "error": body.get("error", {}).get("code"),
                "retry_after": response.headers.get("Retry-After"), "scheduled": body.get("scheduled")}

    resume(stalled).raise_for_status()
    if not entered.wait(10):
        raise ValueError("The upstream fixture did not start the blocking model request")
    for task in batch:
        if not resume(task, queue_wait_seconds=WAIT_SECONDS).raise_for_status().json()["scheduled"]:
            raise ValueError("Burst task was not enqueued")
    first = admission(resume(survivor))
    if (first["http_status"], first["error"], first["retry_after"]) != (503, "queue_full", "1"):
        raise ValueError("The burst did not fill the durable queue")
    if not resume(batch[0], queue_wait_seconds=30).raise_for_status().json()["scheduled"]:
        raise ValueError("The duplicate changed the live queue entry unexpectedly")

    time.sleep(WAIT_SECONDS + .7)
    observed = [status(task) for task in batch]
    if status(stalled)["status"] != "running" or calls != ["stalled"]:
        raise ValueError("The upstream request stopped before the burst was observed")
    second = admission(resume(survivor))
    if baseline:
        if second != first or any(row["status"] != "queued" or row["result"] is not None for row in observed):
            raise ValueError("The baseline unexpectedly bounded the queued burst")
        for task in batch:
            client.post(f"/v1/tasks/{task}/cancel").raise_for_status()
        if not resume(survivor).raise_for_status().json()["scheduled"]:
            raise ValueError("The baseline queue did not reopen after cancellation")
    elif second["http_status"] != 202 or second["scheduled"] is not True or any(
        row["status"] != "failed" or row["result"]["stop_reason"] != QUEUE_WAIT_TIMEOUT for row in observed
    ):
        raise ValueError("A bounded task failed to release its slot while the model was busy")
    probe_after = [item["result"]["stop_reason"] if item["result"] else None for item in observed]
    release.set()
    completed = finish(client, {"stalled": stalled, "survivor": survivor})
    histories = [read_events(client, task, wait_seconds=.5) for task in batch]
    last = "cancelled" if baseline else QUEUE_WAIT_TIMEOUT
    expected = ["created", "dispatch_requested", "cancel_requested", last] if baseline else ["created", "dispatch_requested", last]
    if calls != ["stalled", "model-first"] or any([item["kind"] for item in history] != expected for history in histories):
        raise ValueError("A burst task executed or changed its original dispatch receipt")
    if any(task["status"] != "answered" for task in completed.values()):
        raise ValueError("An admitted request failed to answer after the model was released")
    end = event(completed["stalled"], "finished")["id"]
    if not baseline and not all(history[-1]["id"] < end for history in histories):
        raise ValueError("The queued tasks did not stop before the active request finished")
    return {"queue_capacity": QUEUE_LIMIT, "requested_queue_wait_seconds": WAIT_SECONDS,
            "expired_before_active_completed": probe_after.count(QUEUE_WAIT_TIMEOUT), "tasks_at_observation": len(batch),
            "admission_when_full": first, "admission_after_deadline": second, "model_chat_calls": list(calls),
            "batch": [{"status_before_release": row["status"], "stop_reason_before_release": reason, "events": history}
                      for row, reason, history in zip(observed, probe_after, histories, strict=True)],
            "survivor_events": completed["survivor"]["events"], "active_events": completed["stalled"]["events"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workdir", "root", "db", "corpus", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    workdir, root, db, corpus = [item.resolve(strict=True) for item in (args.workdir, args.root, args.db, args.corpus)]
    with TemporaryDirectory(prefix="profiler-queue-expiry-") as folder, slow_model() as fixture:
        temp = Path(folder)
        fixture_port, entered, release, calls = fixture
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        flag = temp / "loopback-fixture"
        flag.touch()
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
            with service(workdir, temp, client, port, flag, fixture_port, root, db, corpus,
                         options=("--no-separate-evidence-worker",)):
                token = client.post("/v1/sessions").raise_for_status().json()["token"]
                client.headers["Authorization"] = "Bearer " + token
                report = burst(client, entered, release, calls, args.baseline)
    report["baseline"] = args.baseline
    report["source_sha256"] = {name: sha256((workdir / "agent" / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                               for name in ("service.py", "task_store.py")}
    write_json(args.output, report)
    print(json.dumps({"expired_before_active_completed": report["expired_before_active_completed"],
                      "admission_after_deadline": report["admission_after_deadline"]}))


if __name__ == "__main__":
    main()
