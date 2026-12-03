"""Check queue expiry timing and FIFO survivors while another service holds the model slot."""

import argparse
from contextlib import ExitStack, closing
import json
from math import ceil
from pathlib import Path
from runpy import run_path
from statistics import median
import sys
from tempfile import TemporaryDirectory

import httpx

REPO = Path.cwd().resolve()
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.model_outage_probe import service
from agent.model_retry_probe import model_fixture, saved, submit
from agent.observability import replay
from agent.service_smoke import read_events
from agent.task_backup import readonly


REQUESTED_WAITS = (.87, .74, .61, .48, .35, .22)
WAVES = 3
MAX_TEST_LATE_MS = 200


def terminal(client, task, kind):
    events = read_events(client, task, wait_seconds=8)
    if not events or events[-1]["kind"] != kind:
        raise ValueError(f"Expected the task to end with {kind}")
    return {**saved(client, task), "events": events}


def burst(client, database, register, wave):
    tasks = [(register(client, f"wave-{wave}-{index}"), wait) for index, wait in enumerate(REQUESTED_WAITS)]
    persisted = {}
    for task, requested in tasks:
        reply = client.post(f"/v1/tasks/{task}/resume", params={"queue_wait_seconds": requested})
        assert reply.raise_for_status().json()["scheduled"]
        with closing(readonly(database)) as db:
            deadline = db.execute("SELECT deadline FROM task_queue_deadlines WHERE task=?", (task,)).fetchone()
        if deadline is None:
            raise ValueError("No persisted deadline was observed before queue expiry")
        persisted[task] = deadline[0]

    observations = []
    for task, requested in tasks:
        final = terminal(client, task, "queue_wait_timeout")
        events = final["events"]
        assert final["status"] == "failed" and final["result"] == {"answer": None, "stop_reason": "queue_wait_timeout"}
        assert [row["kind"] for row in events] == ["created", "dispatch_requested", "queue_wait_timeout"]
        assert events[-1]["at"] >= persisted[task]
        observations.append({"requested_queue_wait_s": requested, "persisted_deadline": persisted[task], "events": events,
                             "lateness_ms": round((events[-1]["at"] - persisted[task]) * 1000, 3)})
    assert [row["events"][-1]["id"] for row in sorted(observations, key=lambda row: row["persisted_deadline"])] == sorted(
        row["events"][-1]["id"] for row in observations)
    return observations


def start_time(row, kind):
    return next(event["at"] for event in row["events"] if event["kind"] == kind)


def run_requests(a, b, database, first, model, helpers):
    register, assert_answer = helpers["register"], helpers["assert_answer"]
    for client in (a, b):
        client.headers["Authorization"] = "Bearer " + client.post("/v1/sessions").raise_for_status().json()["token"]
    held = submit(a, "held", budget=35, opt_in=False)
    try:
        assert first.entered.wait(8)
        survivors = [submit(b, f"survivor-{index}", budget=35, opt_in=False) for index in range(2)]
        waves = [burst(b, database, register, wave) for wave in range(WAVES)]
        for task in survivors:
            assert saved(b, task)["status"] == "queued"
        evidence_task = submit(b, "evidence-during-contention", evidence=True, opt_in=False)
        evidence = terminal(b, evidence_task, "finished")
        assert evidence["status"] == "insufficient_evidence"
        assert replay(evidence["result"], require_references=True)["metrics"]["model_calls"] == 0
        assert saved(a, held)["status"] == "running" and model["calls"].count("/api/chat") == 1
    finally:
        first.release.set()
    held_result = terminal(a, held, "finished")
    first_result, second_result = [terminal(b, task, "finished") for task in survivors]
    assert assert_answer(held_result) == assert_answer(first_result) == assert_answer(second_result)
    assert start_time(evidence, "finished") < start_time(held_result, "finished") <= start_time(first_result, "started")
    assert start_time(first_result, "finished") <= start_time(second_result, "started")
    assert model["calls"].count("/api/chat") == 3 and first.peak == 1
    return waves, {"held": held_result["events"], "evidence": evidence["events"],
                   "survivors": [first_result["events"], second_result["events"]]}


def capture(root):
    helpers = run_path(str(REPO / "agent/p112-evidence/probe.py"))
    first = helpers["FirstGeneration"]()
    with TemporaryDirectory(prefix="profiler-queue-timers-") as folder, ExitStack() as stack:
        scratch = Path(folder)
        model_port, model = stack.enter_context(model_fixture(before_chat=first.hold))
        model["mode"] = "ready"
        clients = []
        for index, port in enumerate(helpers["reserve_ports"]()):
            location = scratch / str(index)
            location.mkdir()
            client = stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False))
            stack.enter_context(service(REPO, location, client, port, None, None, root, root / "evidence.sqlite",
                                        root / "corpus.sqlite", options=("--model-port", str(model_port),
                                        "--model-slot-file", str(scratch / "slot.lock"), "--separate-evidence-worker")))
            clients.append(client)
        return run_requests(*clients, location / "tasks.sqlite", first, model, helpers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-output", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true", help="Measure the previous periodic scan without a timing gate")
    args = parser.parse_args()
    waves, survivor_evidence = capture(args.root.resolve(strict=True))
    late = sorted(row["lateness_ms"] for wave in waves for row in wave)
    within = sum(value <= MAX_TEST_LATE_MS for value in late)
    raw = {"waves": waves, "survivor_evidence": survivor_evidence,
           "expiry_lateness_ms": {"p50": round(median(late), 3), "p95_nearest_rank": late[ceil(.95 * len(late)) - 1],
                                  "min": late[0], "max": late[-1]}}
    result = {"waves": len(waves), "expired_without_starting": len(late), "expired_in_deadline_order": True,
              "fifo_survivors_completed": 2, "evidence_completed_while_peer_held_slot": True,
              "test_lateness_limit_ms": MAX_TEST_LATE_MS, "expired_within_test_lateness_limit": within,
              "model_protocol_fixture": True, "new_gpu_samples": 0}
    write_json(args.raw_output, raw)
    write_json(args.output, result)
    if not args.baseline and within != len(late):
        raise ValueError(f"Queue expiry exceeded the test tolerance in {len(late) - within} cases")
    print(json.dumps({**result, **raw["expiry_lateness_ms"]}))


if __name__ == "__main__":
    main()
