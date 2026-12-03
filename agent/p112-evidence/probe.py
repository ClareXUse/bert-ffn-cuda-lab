"""Exercise a shared model slot through two services with independent SQLite queues."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock
import time

import httpx

REPO = Path.cwd().resolve()
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.model_outage_probe import service
from agent.model_retry_probe import QUESTION, model_fixture, saved, submit, wait_for
from agent.observability import replay
from agent.service_smoke import COMPARE


class FirstGeneration:
    def __init__(self):
        self.entered = Event()
        self.release = Event()
        self.lock = Lock()
        self.started = self.active = self.peak = 0

    def hold(self):
        with self.lock:
            self.started += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
            first = self.started == 1
        try:
            if first:
                self.entered.set()
                assert self.release.wait(22)
        finally:
            with self.lock:
                self.active -= 1


def reserve_ports():
    with socket.socket() as first, socket.socket() as second:
        for handle in (first, second):
            handle.bind(("127.0.0.1", 0))
        return first.getsockname()[1], second.getsockname()[1]


def register(client, key):
    payload = {"request_id": key, "spec": {"question": QUESTION, "required_sources": ["experiment"],
                "budget": {"total_seconds": 35, "model_retries": 0}}}
    return client.post("/v1/tasks", json=payload).raise_for_status().json()["task_id"]


def assert_answer(result):
    assert result["status"] == result["result"]["stop_reason"] == "answered"
    value = result["result"]["answer"]
    assert value["claims"][0]["trace_metrics"] == [{"field": "kernel_events", "value": 639, "unit": "count"}]
    assert replay(result["result"], require_references=True)["metrics"]["model_calls"] == 1
    assert sum(row["kind"] == "started" for row in result["events"]) == 1
    return value


@contextmanager
def lock_holder(path, ready):
    snippet = """from pathlib import Path
import sys
from threading import Event
from agent.local_lock import exclusive_file_lock
with exclusive_file_lock(Path(sys.argv[1])):
    Path(sys.argv[2]).touch()
    Event().wait(30)
"""
    holder = subprocess.Popen([sys.executable, "-c", snippet, str(path), str(ready)], cwd=REPO,
                              stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        deadline = time.monotonic() + 5
        while not ready.is_file():
            if holder.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("The isolated capacity holder did not obtain the slot")
            time.sleep(.05)
        yield holder
    finally:
        if holder.poll() is None:
            holder.kill()
        holder.wait(timeout=8)


def recover_after_holder_exit(client, scratch, model):
    path = scratch / "shared-model.lock"
    with lock_holder(path, scratch / "holder-ready") as holder:
        task = submit(client, "resume-after-lock-holder-exit", budget=35, opt_in=False)
        queued = wait_for(client, task, "dispatch_requested")
        assert [row["kind"] for row in queued["events"]] == ["created", "dispatch_requested"]
        assert queued["status"] == "queued" and model["calls"].count("/api/chat") == 2
        holder.kill()
        assert holder.wait(timeout=8) != 0
    final = wait_for(client, task, "finished")
    assert_answer(final)
    assert model["calls"].count("/api/chat") == 3
    return {"same_task_completed": saved(client, task)["status"] == "answered", "model_calls": 1,
            "events": [row["kind"] for row in final["events"]]}, final


def exercise(a, b, model, first, scratch, baseline):
    for client in (a, b):
        client.headers["Authorization"] = "Bearer " + client.post("/v1/sessions").raise_for_status().json()["token"]
    initial = submit(a, "first-generation", budget=35, opt_in=False)
    try:
        assert first.entered.wait(8)
        second = register(b, "second-generation")
        immediate = b.post(f"/v1/tasks/{second}/resume", params={"queued": "false"})
        if baseline:
            assert immediate.raise_for_status().status_code == 202
            peer = wait_for(b, second, "finished")
            assert_answer(peer)
            peer_state = peer["status"]
            expired = None
        else:
            assert immediate.status_code == 503 and immediate.headers["Retry-After"] == "1"
            assert immediate.json()["error"]["code"] == "worker_busy"
            b.post(f"/v1/tasks/{second}/resume").raise_for_status()
            peer = wait_for(b, second, "dispatch_requested")
            assert peer["status"] == "queued" and [row["kind"] for row in peer["events"]] == ["created", "dispatch_requested"]
            peer_state = peer["status"]
            short = register(b, "expired-before-shared-slot")
            b.post(f"/v1/tasks/{short}/resume", params={"queue_wait_seconds": .8}).raise_for_status()
            expired = wait_for(b, short, "queue_wait_timeout")
            assert expired["status"] == "failed" and expired["result"] == {"answer": None, "stop_reason": "queue_wait_timeout"}
            assert [row["kind"] for row in expired["events"]] == ["created", "dispatch_requested", "queue_wait_timeout"]
        evidence_id = submit(b, "evidence-under-generation", opt_in=False, evidence=True)
        evidence = wait_for(b, evidence_id, "finished")
        assert evidence["status"] == "insufficient_evidence"
        assert replay(evidence["result"], require_references=True)["metrics"]["model_calls"] == 0
        comparison = b.post("/v1/tools/compare_runs", json=COMPARE).raise_for_status().json()
        assert comparison["status"] == "ok" and comparison["sources"]
        assert saved(a, initial)["status"] == "running" and not first.release.is_set()
        sent_during_hold = model["calls"].count("/api/chat")
        assert sent_during_hold == (2 if baseline else 1)
    finally:
        first.release.set()

    left = wait_for(a, initial, "finished")
    right = wait_for(b, second, "finished")
    assert assert_answer(left) == assert_answer(right)
    assert model["calls"].count("/api/chat") == 2
    assert first.peak == (2 if baseline else 1)
    controls, holder_receipt = recover_after_holder_exit(b, scratch, model) if not baseline else (None, None)
    summary = {"shared_slot_enabled": not baseline, "immediate_status": immediate.status_code,
               "peer_status_during_first_generation": peer_state, "generation_requests_during_hold": sent_during_hold,
               "peak_overlapping_backend_requests": first.peak, "two_verified_answers": True,
               "evidence_result_during_hold": evidence["status"], "evidence_model_calls": 0,
               "direct_tool_during_hold": True, "queue_wait_timeout": expired is not None,
               "holder_exit_recovery": controls, "model_protocol_fixture": True, "new_gpu_samples": 0}
    receipts = {"initial": left, "peer": right, "peer_during_hold": peer, "evidence_during_hold": evidence,
                "expired": expired, "recovered_after_holder_exit": holder_receipt}
    return summary, receipts


def run(root, baseline):
    first = FirstGeneration()
    with TemporaryDirectory(prefix="profiler-model-capacity-") as folder, ExitStack() as stack:
        scratch = Path(folder)
        model_port, model = stack.enter_context(model_fixture(before_chat=first.hold))
        model["mode"] = "ready"
        stack.callback(first.release.set)
        options = ["--model-port", str(model_port), "--separate-evidence-worker"]
        if not baseline:
            options += ["--model-slot-file", str(scratch / "shared-model.lock")]
        clients = []
        for index, port in enumerate(reserve_ports()):
            path = scratch / str(index)
            path.mkdir()
            client = stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False))
            stack.enter_context(service(REPO, path, client, port, None, None, root, root / "evidence.sqlite",
                                        root / "corpus.sqlite", options=options))
            clients.append(client)
        return exercise(*clients, model, first, scratch, baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    summary, receipts = run(args.root.resolve(strict=True), args.baseline)
    write_json(args.output, summary)
    if args.raw_output:
        write_json(args.raw_output, receipts)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
