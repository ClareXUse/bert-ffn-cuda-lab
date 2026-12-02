"""Measure admission from two sessions during a durable FIFO burst."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

import httpx

from .assemble_development import write_json
from .evidence_dispatch_probe import event, finish, slow_model, specification
from .model_outage_probe import service
from .service import QUEUE_LIMIT


SESSION_LIMIT = 8


def measure(first, second, entered, release, calls, baseline):
    specs = specification()
    specs["stalled"]["budget"]["model_timeout"] = 10

    def register(client, key, spec):
        reply = client.post("/v1/tasks", json={"request_id": key, "spec": specs[spec]}).raise_for_status()
        return reply.json()["task_id"]

    def resume(client, task):
        response = client.post(f"/v1/tasks/{task}/resume")
        body = response.json()
        return {"http_status": response.status_code, "error": body.get("error", {}).get("code"),
                "retry_after": response.headers.get("Retry-After"), "scheduled": body.get("scheduled")}

    def cancel(client, task):
        client.post(f"/v1/tasks/{task}/cancel").raise_for_status()

    active = register(first, "active", "stalled")
    burst = [register(first, f"burst-{index}", "model-first") for index in range(QUEUE_LIMIT - 1)]
    extra = register(first, "extra", "model-first")
    incoming = register(second, "incoming", "model-second")
    accepted = {"http_status": 202, "error": None, "retry_after": None, "scheduled": True}
    global_full = {"http_status": 503, "error": "queue_full", "retry_after": "1", "scheduled": None}
    session_full = {"http_status": 429, "error": "session_queue_full", "retry_after": "1", "scheduled": None}
    if resume(first, active) != accepted or not entered.wait(10):
        raise ValueError("The fixture did not occupy the upstream model slot")
    attempts = [resume(first, task) for task in burst]
    allowed = QUEUE_LIMIT - 1 if baseline else SESSION_LIMIT - 1
    if attempts != [accepted] * allowed + [session_full] * (len(attempts) - allowed):
        raise ValueError("Burst admission disagrees with the active queue limit")
    with ThreadPoolExecutor(max_workers=2) as clients:
        extra_call = clients.submit(resume, first, extra)
        incoming_call = clients.submit(resume, second, incoming)
        extra_admission, incoming_admission = extra_call.result(), incoming_call.result()
    if extra_admission != (global_full if baseline else session_full) or incoming_admission != (global_full if baseline else accepted):
        raise ValueError("The two sessions did not receive the expected concurrent admission results")
    if resume(first, burst[0]) != accepted:
        raise ValueError("Retrying an already queued task consumed capacity")
    if first.get(f"/v1/tasks/{incoming}").status_code != 404 or calls != ["stalled"]:
        raise ValueError("Session scope or model stall did not survive the burst")
    for task in burst[1:allowed]:
        cancel(first, task)
    post_cancel = resume(first, extra)
    if post_cancel != accepted:
        raise ValueError("Cancelled entries did not release session capacity")
    cancel(first, extra)
    if baseline and resume(second, incoming) != accepted:
        raise ValueError("The baseline could not admit the second session after cancellation")
    release.set()
    recorded = finish(first, {"active": active, "first": burst[0]})
    recorded.update(finish(second, {"second": incoming}))
    order = [event(recorded[key], "started")["id"] for key in ("active", "first", "second")]
    if (calls != ["stalled", "model-first", "model-second"] or sorted(order) != order
        or any(row["status"] != "answered" for row in recorded.values())):
        raise ValueError("The three surviving requests did not answer in FIFO order")
    return {"baseline": baseline, "global_limit": QUEUE_LIMIT, "session_limit": 0 if baseline else SESSION_LIMIT,
            "first_burst_admissions_excluding_active": allowed, "first_burst_attempts": attempts,
            "concurrent_first_session": extra_admission, "concurrent_second_session": incoming_admission,
            "first_session_after_cancel": post_cancel, "model_calls": calls,
            "completed_events": {key: row["events"] for key, row in recorded.items()}, "cross_session_status": 404}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workdir", "root", "db", "corpus", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    workdir, root, db, corpus = [item.resolve(strict=True) for item in (args.workdir, args.root, args.db, args.corpus)]
    with TemporaryDirectory(prefix="profiler-session-burst-") as folder, slow_model() as fixture:
        temp = Path(folder)
        upstream, entered, release, calls = fixture
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        flag = temp / "model-fixture"
        flag.touch()
        base = f"http://127.0.0.1:{port}"
        options = ["--no-separate-evidence-worker"]
        if not args.baseline:
            options.extend(["--session-queue-limit", str(SESSION_LIMIT)])
        with (httpx.Client(base_url=base, timeout=10, trust_env=False) as first,
              httpx.Client(base_url=base, timeout=10, trust_env=False) as second):
            with service(workdir, temp, first, port, flag, upstream, root, db, corpus, options=options):
                for client in (first, second):
                    token = client.post("/v1/sessions").raise_for_status().json()["token"]
                    client.headers["Authorization"] = "Bearer " + token
                report = measure(first, second, entered, release, calls, args.baseline)
    report["source_sha256"] = {name: sha256((workdir / "agent" / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                               for name in ("service.py", "task_store.py")}
    write_json(args.output, report)
    print(json.dumps(report["concurrent_second_session"]))


if __name__ == "__main__":
    main()
