"""Exercise the optional evidence worker, overload and named volume in Compose."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request

from .compose_recovery_smoke import (
    API, COUNT, DEPLOY, HTTP, MODEL, RUN, command, create, http,
    protocol_fixture, require_down, selection_response, state,
)


SETTING = "PROFILER_SEPARATE_EVIDENCE_WORKER"
MODEL_TASKS = ("blocked", "first", "second")
EVIDENCE = {"occupancy": ("measured SM occupancy", "sm_occupancy", "insufficient_evidence"),
            "p95": ("measured end-to-end P95 latency", "end_to_end_latency", "insufficient_evidence"),
            "partial-trace": ("kernel event count and measured SM occupancy", "sm_occupancy", "partial_answer")}
QUEUE_CAPACITY = 16
FILLER_COUNT = QUEUE_CAPACITY - len(MODEL_TASKS)


def resume(task, owner):
    assert http(task + "/resume", owner, post=True, expected=202)["scheduled"]


def wait_result(task, owner, expected, *, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        row = http(task, owner)
        if row["status"] in {"answered", "partial_answer", "insufficient_evidence", "failed", "cancelled"}:
            assert row["status"] == expected, row["status"]
            return row["result"]
        time.sleep(.25)
    raise RuntimeError(f"Task did not reach {expected}")


def history(task, owner):
    stream = http(task + "/events?wait_seconds=.3", owner, parse=False)
    rows = [json.loads(line.removeprefix("data: ")) for line in stream.splitlines() if line.startswith("data: ")]
    assert rows and rows[0]["kind"] == "created"
    ids = [row["id"] for row in rows]
    assert ids == sorted(set(ids))
    return [{key: row[key] for key in ("id", "kind", "detail")} for row in rows]


def event_id(events, kind):
    matches = [row["id"] for row in events if row["kind"] == kind]
    assert len(matches) == 1
    return matches[0]


def require_queue_full(task, owner):
    request = Request(task + "/resume", method="POST", headers={"Authorization": f"Bearer {owner}"})
    try:
        result = HTTP.open(request, timeout=5)
    except HTTPError as exc:
        result = exc
    with result:
        code = json.loads(result.read())["error"]["code"]
        assert (result.status, code, result.headers.get("Retry-After")) == (503, "queue_full", "1")
        return {"status": result.status, "error": code, "retry_after": result.headers["Retry-After"]}


def confirm_evidence(result, field, status):
    answer = result["answer"]
    assert answer["status"] == status and answer["refusal_evidence"]["run_id"] == RUN
    assert answer["refusal_evidence"]["missing_metrics"] == [field]
    if status == "partial_answer":
        assert answer["claims"][0]["trace_metrics"] == [{"field": "kernel_events", "unit": "count", "value": COUNT}]
        assert len(answer["references"]) == 3
    else:
        assert not answer["claims"] and not answer["references"]
    assert result["tool_calls"] == 1
    assert not any(step["event"] in {"model", "model_error"} for step in result["trace"])


def cancel_fillers(paths, owner):
    statuses = [http(path + "/cancel", owner, post=True)["status"] for path in paths]
    assert all(status == "cancelled" for status in statuses)
    return statuses


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def scenario(separate):
    env = command(*DEPLOY, "exec", "-T", "profiler", "printenv", SETTING).stdout.strip()
    assert env == str(int(separate))
    require_down(MODEL + "/api/version")
    started = state(DEPLOY, "profiler")["StartedAt"]
    assert http(API + "/health") == {"status": "ok"}
    owner = http(API + "/v1/sessions", post=True, expected=201)["token"]
    foreign = http(API + "/v1/sessions", post=True, expected=201)["token"]
    reached, release = threading.Event(), threading.Event()
    model_calls = []

    def chat(payload):
        q = payload["messages"][1]["content"]
        key = next((name for name in MODEL_TASKS if q.endswith(f"Deployment probe {name}.")), None)
        if key is None:
            model_calls.append("unexpected")
            return {"error": "Unexpected workload request"}, 400
        model_calls.append(key)
        if key == "blocked":
            reached.set()
            if not release.wait(28):
                return {"error": "Test gate expired"}, 500
            return {"error": "Injected temporary model outage"}, 503
        return selection_response(), 200

    with protocol_fixture(chat) as routes:
        specs = (*MODEL_TASKS, *(f"filler-{i}" for i in range(FILLER_COUNT)))
        normal = {key: create(owner, key,
                              f"For profiler trace {RUN}, give the recorded kernel event count. Deployment probe {key}.",
                              required_sources=["experiment"],
                              budget={"total_seconds": 55, "model_timeout": 30, "model_retries": 0})
                  for key in specs}
        evidence = {name: create(owner, name, f"For profiler trace {RUN}, provide the {wording}.")
                    for name, (wording, _, _) in EVIDENCE.items()}
        evidence_statuses = {name: status for name, (_, _, status) in EVIDENCE.items()}
        try:
            resume(normal["blocked"], owner)
            assert reached.wait(10), "The protocol fixture did not receive the blocking request"
            for task in list(normal.values())[1:]:
                resume(task, owner)
            saturated = require_queue_full(evidence["occupancy"], owner)
            # A duplicate submission must remain idempotent even when every queue entry is occupied.
            resume(normal["first"], owner)
            http(normal["first"] + "/cancel", foreign, post=True, expected=404, parse=False)
            fillers = [normal[name] for name in specs if name.startswith("filler-")]
            cancelled = cancel_fillers(fillers[:len(EVIDENCE)], owner)
            for task in evidence.values():
                resume(task, owner)
            cancelled.extend(cancel_fillers(fillers[len(EVIDENCE):], owner))
            if separate:
                for name, task in evidence.items():
                    confirm_evidence(wait_result(task, owner, evidence_statuses[name]), *EVIDENCE[name][1:])
            before = {name: http(task, owner)["status"] for name, task in evidence.items()}
            assert before == (evidence_statuses if separate else dict.fromkeys(EVIDENCE, "queued"))
            assert model_calls == ["blocked"], model_calls
        finally:
            release.set()
        tasks = {name: normal[name] for name in MODEL_TASKS} | evidence
        expected = {"blocked": "failed", "first": "answered", "second": "answered"} | evidence_statuses
        results = {name: wait_result(task, owner, expected[name]) for name, task in tasks.items()}
        traces = {name: history(task, owner) for name, task in tasks.items()}
        assert model_calls == list(MODEL_TASKS) and routes.count("/api/chat") == len(MODEL_TASKS)
    assert results["blocked"]["stop_reason"] == "model_http_error"
    assert any(row.get("code") == "model_http_error" for row in results["blocked"]["trace"])
    for name in MODEL_TASKS[1:]:
        metric = results[name]["answer"]["claims"][0]["trace_metrics"][0]
        assert metric == {"field": "kernel_events", "unit": "count", "value": COUNT}
    for name in EVIDENCE:
        confirm_evidence(results[name], *EVIDENCE[name][1:])
    requested = [event_id(traces[name], "dispatch_requested") for name in MODEL_TASKS]
    assert requested == sorted(requested)
    assert all(event_id(traces[a], "finished") < event_id(traces[b], "started")
               for a, b in zip(MODEL_TASKS, MODEL_TASKS[1:]))
    early = sum(event_id(traces[name], "finished") < event_id(traces["blocked"], "finished") for name in EVIDENCE)
    assert early == (len(EVIDENCE) if separate else 0)
    assert state(DEPLOY, "profiler")["StartedAt"] == started
    receipts = {name: {"status": expected[name], "result": results[name], "events": traces[name]} for name in tasks}
    return {"setting": env, "queue_capacity": QUEUE_CAPACITY, "saturation": saturated,
            "cancelled_fillers": cancelled, "foreign_cancel": 404, "duplicate_admission_events": 1,
            "evidence_while_blocked": before, "evidence_before_failed_model": early,
            "model_calls": model_calls, "tasks": receipts}, owner, tasks, started


def check_after_recreate(owner, tasks, receipts, started):
    command(*DEPLOY, "up", "--force-recreate", "--wait", "--wait-timeout", "60", "profiler")
    new_start = state(DEPLOY, "profiler")["StartedAt"]
    assert new_start != started
    assert command(*DEPLOY, "exec", "-T", "profiler", "printenv", SETTING).stdout.strip() == "1"
    assert http(API + "/health") == {"status": "ok"}
    require_down(MODEL + "/api/version")
    foreign = http(API + "/v1/sessions", post=True, expected=201)["token"]
    retained = {}
    for name, task in tasks.items():
        row = http(task, owner)
        previous = receipts["tasks"][name]
        stream = history(task, owner)
        assert (row["status"], row["result"]) == (previous["status"], previous["result"])
        assert stream == previous["events"]
        http(task, foreign, expected=404, parse=False)
        retained[name] = {"status": row["status"], "result_sha256": fingerprint(row["result"]),
                          "stream_sha256": fingerprint(stream), "foreign_status": 404}
    renewed = create(owner, "after-recreate", f"For profiler trace {RUN}, report the measured SM occupancy.")
    resume(renewed, owner)
    refusal = wait_result(renewed, owner, "insufficient_evidence")
    confirm_evidence(refusal, "sm_occupancy", "insufficient_evidence")
    return {"previous_container_started_at": started, "new_container_started_at": new_start,
            "retained": retained, "fresh_evidence_refusal": refusal}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args()
    assert os.environ["COMPOSE_PROJECT_NAME"].startswith("profiler-ci-")
    assert (args.workdir / "recovery-receipts.json").is_file(), "Run the cold-start smoke on the disposable stack first"
    baseline, _, _, _ = scenario(False)
    os.environ[SETTING] = "1"
    command(*DEPLOY, "up", "--wait", "--wait-timeout", "60", "profiler")
    activated, owner, tasks, started = scenario(True)
    persisted = check_after_recreate(owner, tasks, activated, started)
    result = {"single": baseline, "separate": activated, "after_recreate": persisted,
              "compose_version": command("docker", "compose", "version", "--short").stdout.strip()}
    with (args.workdir / "evidence-dispatch-receipts.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, sort_keys=True, indent=2)
        file.write("\n")
    print("Verified queue saturation, isolated evidence progress and the recreated task volume.")


if __name__ == "__main__":
    main()
