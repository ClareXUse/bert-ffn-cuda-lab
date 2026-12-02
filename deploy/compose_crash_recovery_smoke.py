"""Kill the running service after a durable Trace lookup and check automatic recovery."""

import argparse
import json
import os
from pathlib import Path
import threading
import time

from .compose_evidence_dispatch_smoke import event_id, history, resume, wait_result
from .compose_recovery_smoke import (
    API, COUNT, DEPLOY, MODEL, RUN, command, create, http, protocol_fixture, require_down, selection_response, state,
)


def recovered_metric(result):
    claims = result["answer"]["claims"]
    metrics = [metric for claim in claims if claim["claim"].get("run_id") == RUN
               for metric in claim.get("trace_metrics", []) if metric["field"] == "kernel_events"]
    assert metrics == [{"field": "kernel_events", "unit": "count", "value": COUNT}]


def verify_live_heartbeat():
    owner = http(API + "/v1/sessions", post=True, expected=201)["token"]
    reached, release = threading.Event(), threading.Event()

    def chat(_):
        reached.set()
        assert release.wait(21), "Healthy model test timed out"
        return selection_response(), 200

    task = create(owner, "long-model", f"For profiler trace {RUN}, give the recorded kernel event count.",
                  required_sources=["experiment"],
                  budget={"total_seconds": 35, "model_timeout": 24, "model_retries": 0})
    with protocol_fixture(chat) as routes:
        try:
            resume(task, owner)
            assert reached.wait(8)
            time.sleep(13)
            assert http(task, owner)["status"] == "running"
        finally:
            release.set()
        result = wait_result(task, owner, "answered")
        assert routes.count("/api/chat") == 1
    events = history(task, owner)
    assert not any(row["kind"] == "resumed" for row in events)
    assert result["elapsed_seconds"] >= 13
    recovered_metric(result)
    return {"model_requests": 1, "result": result, "events": events}


def scenario(kill, restart, *, total_seconds, expires=False):
    owner = http(API + "/v1/sessions", post=True, expected=201)["token"]
    other = http(API + "/v1/sessions", post=True, expected=201)["token"]
    reached, release = threading.Event(), threading.Event()
    calls = []

    def chat(payload):
        question = payload["messages"][1]["content"]
        label = next(name for name in ("head", "follower") if question.endswith(f"Crash recovery {name}."))
        calls.append(label)
        if calls == ["head"]:
            reached.set()
            release.wait(30)
            return {"error": "Injected response from previous connection"}, 503
        return selection_response(), 200

    def task(name, budget):
        return create(owner, name,
                      f"For profiler trace {RUN}, give the recorded kernel event count. Crash recovery {name}.",
                      required_sources=["experiment"],
                      budget={"total_seconds": budget, "model_timeout": budget, "model_retries": 0})

    head, follower = task("head", total_seconds), task("follower", 40)
    with protocol_fixture(chat) as routes:
        try:
            resume(head, owner)
            assert reached.wait(8), "Trace tool and model admission must finish before the simulated crash"
            prefix = history(head, owner)
            checkpoint = prefix[-1]
            assert checkpoint["kind"] == "checkpoint" and checkpoint["detail"] == {"next_node": "model", "tool_attempts": 1}
            assert event_id(prefix, "tool") < checkpoint["id"]
            assert [row["detail"] for row in prefix if row["kind"] == "tool"] == [
                {"name": "summarize_trace", "status": "ok", "error_code": None, "attempt": 1}]
            resume(follower, owner)
            assert http(head, owner)["status"] == "running" and http(follower, owner)["status"] == "queued"
            killed_at = time.monotonic()
            process = kill()
        finally:
            release.set()

        restart_state = restart()
        http(head, other, expected=404, parse=False)
        head_result = wait_result(head, owner, "insufficient_evidence" if expires else "answered", timeout=22)
        recovery_seconds = round(time.monotonic() - killed_at, 3)
        follower_result = wait_result(follower, owner, "answered")
        assert routes.count("/api/chat") == len(calls)

    assert 0 < recovery_seconds < 24
    assert calls == (["head", "follower"] if expires else ["head", "head", "follower"])
    assert head_result["tool_calls"] == 1
    if expires:
        assert head_result["stop_reason"] == "time_budget_exhausted" and recovery_seconds > total_seconds
    else:
        assert head_result["elapsed_seconds"] < total_seconds
        recovered_metric(head_result)
    recovered_metric(follower_result)
    head_history, follower_history = history(head, owner), history(follower, owner)
    assert head_history[:len(prefix)] == prefix
    assert event_id(head_history, "tool") == event_id(prefix, "tool")
    assert event_id(head_history, "finished") < event_id(follower_history, "started")
    resumed = [row["detail"] for row in head_history if row["kind"] == "resumed"]
    assert resumed == [{"next_node": "model", "cached_tool_attempts": 1}]
    return {"requested_budget_seconds": total_seconds, "kill_to_result_seconds": recovery_seconds,
            "forced_exit": process, "restart": restart_state, "model_requests": calls, "private_status": 404,
            "head_result": head_result, "follower_result": follower_result, "pre_crash_events": prefix,
            "head_events": head_history, "follower_events": follower_history}


def verify():
    require_down(MODEL + "/api/version")
    original = state(DEPLOY, "profiler")["StartedAt"]
    live = verify_live_heartbeat()

    def kill():
        command(*DEPLOY, "kill", "-s", "SIGKILL", "profiler")
        dead = state(DEPLOY, "profiler")
        assert dead["Running"] is False and dead["ExitCode"] == 137
        require_down(API + "/health")
        return {"exit_code": dead["ExitCode"], "started_at": dead["StartedAt"]}

    def restart():
        command(*DEPLOY, "up", "--wait", "--wait-timeout", "20", "profiler")
        live = state(DEPLOY, "profiler")
        assert live["Running"] and live["Health"]["Status"] == "healthy"
        return {"started_at": live["StartedAt"]}

    remaining = scenario(kill, restart, total_seconds=40)
    expired = scenario(kill, restart, total_seconds=7, expires=True)
    assert original == remaining["forced_exit"]["started_at"]
    assert original != remaining["restart"]["started_at"] == expired["forced_exit"]["started_at"]
    assert expired["forced_exit"]["started_at"] != expired["restart"]["started_at"]
    return {"live_heartbeat": live, "budget_remaining": remaining, "budget_expired": expired,
            "compose_version": command("docker", "compose", "version", "--short").stdout.strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    workdir = parser.parse_args().workdir
    assert os.environ["COMPOSE_PROJECT_NAME"].startswith("profiler-ci-")
    assert (workdir / "evidence-dispatch-receipts.json").is_file(), "Use the disposable Compose CI project"
    result = verify()
    with (workdir / "crash-recovery-receipts.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, sort_keys=True, indent=2)
        output.write("\n")
    print("Verified SIGKILL, automatic checkpoint reuse, FIFO and the original task budget.")


if __name__ == "__main__":
    main()
