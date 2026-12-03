"""Exercise two independent service processes against distinct loopback model ports."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Event
import time

import httpx

from .assemble_development import write_json
from .evaluation_snapshot import encode
from .model_outage_probe import service
from .model_retry_probe import model_fixture, saved, submit, verify_success, wait_for
from .readiness_probe import MODEL_ROUTES
from .service_smoke import COMPARE, check


def ready(client, expected):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        response = client.get("/ready/model")
        if response.status_code == expected:
            return response.json()["checks"]["model"]
        time.sleep(.1)
    raise RuntimeError(f"Expected model readiness HTTP {expected}")


def exercise(a, b, left, right, entered, release):
    for client, state in ((a, left), (b, right)):
        state["mode"] = "ready"
        check(ready(client, 200) == {"status": "ready"}, "configured model endpoint ready")
        check(state["calls"] == MODEL_ROUTES, "admission metadata reaches the assigned backend")
        session = client.post("/v1/sessions").raise_for_status().json()
        client.headers["Authorization"] = "Bearer " + session["token"]

    left_task = submit(a, "overlap", opt_in=False)
    try:
        check(entered.wait(8), "first instance entered model generation")
        right_task = submit(b, "overlap", opt_in=False)
        check(right_task != left_task, "same idempotency key registers independently")
        foreign_task = b.get(f"/v1/tasks/{left_task}/events").status_code
        foreign_token = b.get(f"/v1/tasks/{right_task}", headers={"Authorization": a.headers["Authorization"]}).status_code
        check((foreign_task, foreign_token) == (404, 401), "task and session isolation")
        right_finished = wait_for(b, right_task, "finished")
        peer_while_running = saved(a, left_task)
        check(peer_while_running["status"] == "running" and not release.is_set(),
              "second instance completes during first model request")
    finally:
        release.set()
    left_finished = wait_for(a, left_task, "finished")

    left["mode"] = "wrong_digest"
    mismatch = ready(a, 503)
    check(mismatch == {"status": "unavailable", "code": "model_version_conflict"}, "pinned digest rejected")
    check(ready(b, 200) == {"status": "ready"}, "peer model stays ready")
    comparisons = [client.post("/v1/tools/compare_runs", json=COMPARE).raise_for_status().json()
                   for client in (a, b)]
    check(comparisons[0] == comparisons[1] and comparisons[0]["status"] == "ok", "shared evidence stays available")
    failed = submit(a, "digest-control", opt_in=False)
    first = wait_for(a, failed, "worker_error")
    other = wait_for(b, submit(b, "digest-control", opt_in=False), "finished")
    check(first["status"] == "queued" and first["result"]["stop_reason"] == "model_version_conflict",
          "wrong backend digest still rejected at execution")
    routes_during_failure = [state["calls"].copy() for state in (left, right)]
    check([routes.count("/api/chat") for routes in routes_during_failure] == [1, 2],
          "only healthy backend generated during the failure")

    left["mode"] = "ready"
    check(ready(a, 200) == {"status": "ready"}, "restored metadata becomes ready")
    a.post(f"/v1/tasks/{failed}/resume").raise_for_status()
    recovered = wait_for(a, failed, "finished", cursor=first["cursor"])
    verify_success(first, recovered)
    finished = (left_finished, right_finished, other, recovered)
    answer = left_finished["result"]["answer"]
    check(all(row["status"] == "answered" and row["result"]["answer"] == answer
              and row["result"]["tool_calls"] == 1 for row in finished), "same verified reference and count")
    counts = [state["calls"].count("/api/chat") for state in (left, right)]
    check(counts == [2, 2], "generation sent only to the assigned backend")
    tasks = {"a_first": left_finished, "b_during_a_generation": right_finished, "a_wrong_digest": first,
             "b_during_a_digest_failure": other, "a_after_digest_restored": recovered}
    return {"model_fixture": True, "parallel_finish_while_peer_running": True,
            "foreign_task_http": foreign_task, "foreign_token_http": foreign_token,
            "isolated_model_failure": mismatch, "peer_model_http": 200,
            "evidence_tool_sha256": sha256(encode(comparisons[0])).hexdigest(),
            "verified_answer_sha256": sha256(encode(answer)).hexdigest(),
            "trace_metric": answer["claims"][0]["trace_metrics"][0], "backend_chat_calls": counts,
            "finished_tasks": len(finished), "recovery_reused_tool": True,
            "event_kinds": {name: [event["kind"] for event in row["events"]] for name, row in tasks.items()},
            "tasks": tasks, "peer_while_running": peer_while_running,
            "backend_routes": [state["calls"] for state in (left, right)],
            "backend_routes_during_failure": routes_during_failure}


def run(root, workdir):
    entered, release = Event(), Event()

    def hold_first_generation():
        entered.set()
        release.wait(18)

    with TemporaryDirectory(prefix="profiler-isolated-model-") as folder, ExitStack() as stack:
        fixture_a = stack.enter_context(model_fixture(before_chat=hold_first_generation))
        fixture_b = stack.enter_context(model_fixture())
        stack.callback(release.set)
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 0))
            second.bind(("127.0.0.1", 0))
            ports = [first.getsockname()[1], second.getsockname()[1]]
        clients = []
        for label, port, (model_port, _) in zip(("a", "b"), ports, (fixture_a, fixture_b)):
            temp = Path(folder) / label
            temp.mkdir()
            client = stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=8, trust_env=False))
            args = (workdir, temp, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite")
            stack.enter_context(service(*args, options=("--model-port", str(model_port))))
            clients.append(client)
        return exercise(*clients, fixture_a[1], fixture_b[1], entered, release)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root.resolve(strict=True), args.workdir.resolve(strict=True))
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ("finished_tasks", "backend_chat_calls", "recovery_reused_tool")}))


if __name__ == "__main__":
    main()
