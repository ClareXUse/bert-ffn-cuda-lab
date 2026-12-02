"""Check session queue limits in the disposable Compose stack."""

import argparse
import json
import os
from pathlib import Path
import threading

from .compose_evidence_dispatch_smoke import event_id, history, resume, wait_result
from .compose_recovery_smoke import API, COUNT, DEPLOY, MODEL, RUN, command, create, http, protocol_fixture, require_down, selection_response


SETTING = "PROFILER_SESSION_QUEUE_LIMIT"


def scenario():
    os.environ[SETTING] = "1"
    command(*DEPLOY, "up", "--wait", "--wait-timeout", "60", "profiler")
    assert command(*DEPLOY, "exec", "-T", "profiler", "printenv", SETTING).stdout.strip() == "1"
    require_down(MODEL + "/api/version")
    first, second = (http(API + "/v1/sessions", post=True, expected=201)["token"] for _ in range(2))
    reached, release = threading.Event(), threading.Event()
    calls = []

    def chat(payload):
        name = payload["messages"][1]["content"].rsplit(" ", 1)[-1]
        calls.append(name)
        if name == "active" and not release.is_set():
            reached.set()
            if not release.wait(20):
                return {"error": "Test gate expired"}, 500
        return selection_response(), 200

    with protocol_fixture(chat):
        def task(owner, name):
            return create(owner, f"p40-{name}", f"For registered profiler trace {RUN}, give the kernel event count. Probe {name}",
                          required_sources=["experiment"], budget={"total_seconds": 40, "model_timeout": 24})

        active, surplus, incoming = task(first, "active"), task(first, "surplus"), task(second, "incoming")
        try:
            resume(active, first)
            assert reached.wait(10), "The model slot was never occupied"
            refusal = http(surplus + "/resume", first, post=True, expected=429)
            assert refusal["error"]["code"] == "session_queue_full"
            resume(incoming, second)
            assert http(active, first)["status"] == "running"
            assert http(incoming, second)["status"] == "queued"
            http(incoming, first, expected=404, parse=False)
            assert calls == ["active"]
        finally:
            release.set()
        answers = [wait_result(path, owner, "answered") for path, owner in ((active, first), (incoming, second))]
        fields = [claim["trace_metrics"][0] for answer in answers for claim in answer["answer"]["claims"]]
        assert fields == [{"field": "kernel_events", "unit": "count", "value": COUNT}] * 2
        active_history, incoming_history = history(active, first), history(incoming, second)
        assert event_id(active_history, "finished") < event_id(incoming_history, "started")
        assert calls == ["active", "incoming"]
    return {"session_limit": 1, "surplus_http": 429, "surplus_error": refusal["error"]["code"],
            "second_session_http": 202, "cross_session_http": 404, "model_calls": calls,
            "active_events": active_history, "incoming_events": incoming_history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True, type=Path)
    args = parser.parse_args()
    assert os.environ["COMPOSE_PROJECT_NAME"].startswith("profiler-ci-")
    assert (args.workdir / "crash-recovery-receipts.json").is_file()
    result = scenario()
    (args.workdir / "session-queue-receipts.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
