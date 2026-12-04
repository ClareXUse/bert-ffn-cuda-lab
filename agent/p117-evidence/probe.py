"""Audit queued request and execution spans across gateway and worker restarts."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.model_outage_probe import service
from agent.model_retry_probe import QUESTION, model_fixture, wait_for


OUTSIDE_TRACE = "ab" * 16
OUTSIDE_FIELDS = {"traceparent": f"00-{OUTSIDE_TRACE}-{'cd' * 8}-01", "baggage": "owner=private-fixture"}


@contextmanager
def endpoint(root, scratch, model_port, log, *, gateway=False, telemetry=True):
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    options = ["--model-port", str(model_port)]
    if telemetry:
        options.extend(("--telemetry-file", str(log)))
    if gateway:
        options.append("--gateway-only")
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client, service(
        REPO, scratch, client, port, None, model_port, root, root / "evidence.sqlite", root / "corpus.sqlite", options=options,
    ):
        yield client


def submit(client, request_id, *, retry=False):
    task = client.post("/v1/tasks", json={"request_id": request_id, "spec": {
        "question": QUESTION, "required_sources": ["experiment"],
        "budget": {"total_seconds": 40, "model_timeout": 20, "model_retries": 0},
    }}).raise_for_status().json()["task_id"]
    enqueue(client, task, retry=retry)
    return task


def enqueue(client, task, *, retry):
    reply = client.post(f"/v1/tasks/{task}/resume", params={"retry_model": str(retry).lower()}, headers=OUTSIDE_FIELDS)
    assert reply.raise_for_status().json()["scheduled"]


def authorize(client):
    bearer = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = f"Bearer {bearer}"
    return bearer


def spans(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def executions(rows, task):
    return [row for row in rows if row["name"] == "agent.task" and row["attributes"]["task.id"] == task]


def requests(rows):
    return [row for row in rows if row["name"] == "service.request"
            and row["attributes"]["route"] == "/v1/tasks/{id}/resume" and row["attributes"]["http_status"] == 202]


def linked(span, request):
    return span["trace_id"] == request["trace_id"] and span["parent_id"] == request["span_id"]


def stages(rows, execution):
    by_id = {row["span_id"]: row for row in rows if row["trace_id"] == execution["trace_id"]}
    names = set()
    for row in by_id.values():
        parent = row["parent_id"]
        for _ in range(len(by_id)):
            if parent == execution["span_id"]:
                names.add(row["name"])
                break
            if parent not in by_id:
                break
            parent = by_id[parent]["parent_id"]
    return names


def answered(final):
    assert final["status"] == final["result"]["stop_reason"] == "answered"
    assert final["result"]["answer"]["claims"][0]["trace_metrics"] == [
        {"field": "kernel_events", "value": 639, "unit": "count"},
    ]


def audit(root, scratch):
    ingress_a, ingress_b, worker_a, worker_b = (scratch / f"{name}.jsonl" for name in ("ingress-a", "ingress-b", "worker-a", "worker-b"))
    with model_fixture() as (port, model):
        with endpoint(root, scratch, port, ingress_a, gateway=True) as gateway:
            owner = authorize(gateway)
            retry_task = submit(gateway, "trace-retry-fixture", retry=True)
            enqueue(gateway, retry_task, retry=True)
        with endpoint(root, scratch, port, worker_a) as worker:
            worker.headers["Authorization"] = f"Bearer {owner}"
            retry = wait_for(worker, retry_task, "model_retry_scheduled")
            assert model["calls"].count("/api/chat") == 0
        model["mode"] = "ready"
        with endpoint(root, scratch, port, ingress_b, gateway=True) as gateway:
            independent = authorize(gateway)
            second_task = submit(gateway, "trace-other-fixture")
            foreign = gateway.get(f"/v1/tasks/{retry_task}")
            assert foreign.status_code == 404
            with endpoint(root, scratch, port, worker_b) as worker:
                worker.headers["Authorization"] = f"Bearer {owner}"
                final = wait_for(worker, retry_task, "finished", cursor=retry["cursor"])
                answered(final)
                answered(wait_for(gateway, second_task, "finished"))
        assert model["calls"].count("/api/chat") == 2
    first_rows, second_rows = spans(worker_a), spans(worker_b)
    first_dispatch, duplicate_dispatch = requests(spans(ingress_a))
    other_dispatch, = requests(spans(ingress_b))
    before, = executions(first_rows, retry_task)
    after, = executions(second_rows, retry_task)
    other, = executions(second_rows, second_task)
    assert before["attributes"]["error"] == "model_not_installed"
    assert before["span_id"] != after["span_id"]
    for expected, actual in (({"tool.invoke", "model.admission"}, stages(first_rows, before)),
                             ({"model.admission", "model.chat"}, stages(second_rows, after)),
                             ({"tool.invoke", "model.chat"}, stages(second_rows, other))):
        assert expected <= actual, (expected, actual)
    assert sum(event["kind"] == "dispatch_requested" for event in retry["events"] + final["events"]) == 1
    assert any(event["kind"] == "resumed" and event["detail"]["cached_tool_attempts"] == 1 for event in final["events"])

    all_spans = [*spans(ingress_a), *spans(ingress_b), *first_rows, *second_rows]
    for row in all_spans:
        assert row["trace_id"] != OUTSIDE_TRACE
    for path in (ingress_a, ingress_b, worker_a, worker_b):
        raw = path.read_text(encoding="utf-8")
        assert all(value not in raw for value in (owner, independent, QUESTION, "private-fixture"))
    raw = {"gateway_enqueue": [first_dispatch, duplicate_dispatch, other_dispatch],
           "first_worker": [row for row in first_rows if row["trace_id"] == before["trace_id"]],
           "restarted_worker": [row for row in second_rows if row["trace_id"] in {after["trace_id"], other["trace_id"]}]}
    return ({"authorized_tasks_completed": 2, "worker_processes": 2, "gateway_processes": 2,
             "first_attempt_linked_to_first_enqueue": linked(before, first_dispatch),
             "resumed_attempt_linked_to_first_enqueue": linked(after, first_dispatch),
             "duplicate_enqueue_changed_parent": linked(after, duplicate_dispatch),
             "other_session_linked_to_its_enqueue": linked(other, other_dispatch),
             "task_traces_distinct": after["trace_id"] != other["trace_id"], "foreign_session_http": foreign.status_code,
             "caller_trace_context_ignored": True, "private_fields_absent_from_spans": True,
             "model_and_tool_span_ancestry_verified": True, "tool_checkpoint_reused": True,
             "model_fixture_generations": 2, "new_gpu_samples": 0}, raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--expect", choices=("linked", "detached"), required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-dispatch-trace-") as folder:
        result, raw = audit(args.root.resolve(strict=True), Path(folder))
    expected = args.expect == "linked"
    for key in ("first_attempt_linked_to_first_enqueue", "resumed_attempt_linked_to_first_enqueue", "other_session_linked_to_its_enqueue"):
        if result[key] != expected:
            raise ValueError((key, expected, result))
    assert result["task_traces_distinct"] and not result["duplicate_enqueue_changed_parent"]
    if args.raw_output:
        write_json(args.raw_output, raw)
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
