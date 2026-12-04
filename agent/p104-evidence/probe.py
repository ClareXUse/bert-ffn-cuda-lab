"""Compare two full dispatchers with a worker and gateway on one local SQLite store."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock
import time

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.model_retry_probe import QUESTION, model_fixture, wait_for
from agent.service_smoke import read_events
from agent.task_store import TaskSpec, TaskStore


BASELINE = "2d559478eac787d5a6ff39c2bebbd8d48cdad7ed"
TASK_SPEC = {"question": QUESTION, "required_sources": ["experiment"],
             "budget": {"total_seconds": 38, "model_timeout": 26, "model_retries": 0}}
LOAD_OLD_SERVICE = """
import sys
from pathlib import Path
source = Path(sys.argv.pop(1))
__package__ = 'agent'
exec(compile(source.read_bytes(), str(source), 'exec'))
"""


def available_port():
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        return reserve.getsockname()[1]


def launch_args(store, root, port, model, *, gateway=False, old=None):
    entry = ("-c", LOAD_OLD_SERVICE, str(old)) if old else ("-m", "agent.service")
    return [sys.executable, *entry, "--store", str(store), "--root", str(root), "--db", str(root / "evidence.sqlite"),
            "--corpus", str(root / "corpus.sqlite"), "--port", str(port), "--model-port", str(model),
            "--queue-policy", "session-round-robin", *(("--gateway-only",) if gateway else ())]


@contextmanager
def endpoint(store, root, model, *, gateway=False, old=None):
    port = available_port()
    arguments = launch_args(store, root, port, model, gateway=gateway, old=old)
    with store.with_name(f"service-{port}.log").open("w+b") as log, httpx.Client(
        base_url=f"http://127.0.0.1:{port}", timeout=8, trust_env=False,
    ) as client:
        child = subprocess.Popen(arguments, cwd=REPO, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 14
            while time.monotonic() < deadline and child.poll() is None:
                try:
                    if client.get("/health").is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(.1)
            else:
                log.seek(0)
                raise RuntimeError(log.read().decode("utf-8", errors="replace"))
            yield client
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)


class ModelBarrier:
    def __init__(self):
        self.release = Event()
        self.first = Event()
        self.second = Event()
        self.lock = Lock()
        self.active = 0
        self.maximum_active = 0

    def hold(self):
        with self.lock:
            self.active += 1
            self.maximum_active = max(self.active, self.maximum_active)
            self.first.set()
            if self.active > 1:
                self.second.set()
        try:
            if not self.release.wait(22):
                raise TimeoutError("The model fixture was not released")
        finally:
            with self.lock:
                self.active -= 1


def authorize(client):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + token
    return token


def register(client, key):
    return client.post("/v1/tasks", json={"request_id": key, "spec": TASK_SPEC}).raise_for_status().json()["task_id"]


def enqueue(client, key):
    task_id = register(client, key)
    assert client.post(f"/v1/tasks/{task_id}/resume").raise_for_status().json()["scheduled"]
    return task_id


def checked_result(row):
    assert row["status"] == row["result"]["stop_reason"] == "answered"
    assert row["result"]["answer"]["claims"][0]["trace_metrics"] == [{"field": "kernel_events", "value": 639, "unit": "count"}]


def baseline(root, folder):
    old = folder / "baseline-service.py"
    old.write_bytes(subprocess.check_output(["git", "show", f"{BASELINE}:agent/service.py"], cwd=REPO))
    store, barrier = folder / "baseline.sqlite", ModelBarrier()
    registry = TaskStore(store)
    first_token, second_token = registry.new_session(), registry.new_session()
    spec = TaskSpec.model_validate_json(json.dumps(TASK_SPEC))
    a = registry.create(first_token, spec, "baseline-first")["task_id"]
    assert registry.enqueue(first_token, a, 16)[1]
    b = registry.create(second_token, spec, "baseline-second")["task_id"]
    assert registry.enqueue(second_token, b, 16)[1]
    with model_fixture(before_chat=barrier.hold) as (port, model):
        model["mode"] = "ready"
        with endpoint(store, root, port, old=old) as first:
            first.headers["Authorization"] = "Bearer " + first_token
            try:
                assert barrier.first.wait(8)
                with endpoint(store, root, port, old=old) as second:
                    second.headers["Authorization"] = "Bearer " + second_token
                    try:
                        assert barrier.second.wait(8), "The baseline did not exhibit concurrent ownership of the model lane"
                    finally:
                        barrier.release.set()
                    checked_result(wait_for(second, b, "finished"))
            finally:
                barrier.release.set()
            checked_result(wait_for(first, a, "finished"))
        assert model["calls"].count("/api/chat") == 2
    return {"peak_simultaneous_model_calls": barrier.maximum_active, "completed": 2}


def candidate(root, folder):
    store, barrier = folder / "candidate.sqlite", ModelBarrier()
    with model_fixture(before_chat=barrier.hold) as (port, model):
        model["mode"] = "ready"
        with endpoint(store, root, port, gateway=True) as gateway:
            first_token = authorize(gateway)
            a = enqueue(gateway, "candidate-first")
            token = authorize(gateway)
            b = register(gateway, "candidate-second")
            immediate = gateway.post(f"/v1/tasks/{b}/resume", params={"queued": "false"})
            assert immediate.status_code == 422 and immediate.json()["error"]["code"] == "invalid_request"
            assert gateway.post(f"/v1/tasks/{b}/resume").raise_for_status().json()["scheduled"]
            with endpoint(store, root, port) as worker:
                worker.headers["Authorization"] = "Bearer " + first_token
                try:
                    assert barrier.first.wait(8)
                    foreign = worker.get(f"/v1/tasks/{b}")
                    assert foreign.status_code == 404
                    competing = subprocess.run(launch_args(store, root, available_port(), port), cwd=REPO, timeout=8,
                                               capture_output=True, encoding="utf-8", check=False)
                    assert competing.returncode == 2 and "one dispatcher per local task store" in competing.stderr
                    prefix = read_events(gateway, b, wait_seconds=.7)
                    assert [row["kind"] for row in prefix] == ["created", "dispatch_requested"]
                    assert len(model["calls"]) and model["calls"].count("/api/chat") == 1
                finally:
                    barrier.release.set()
                checked_result(wait_for(worker, a, "finished"))
                continuation = wait_for(gateway, b, "finished", cursor=prefix[-1]["id"])
                checked_result(continuation)
                log = prefix + continuation["events"]
                headers = {"Authorization": f"Bearer {token}"}
                receipt = worker.get(f"/v1/tasks/{b}", params={"include_event_receipt": "true"},
                                     headers=headers).raise_for_status().json()["event_receipt"]
                assert receipt == {"count": len(log), "cursor": log[-1]["id"]}
                assert sum(row["kind"] == "dispatch_requested" for row in log) == 1
            c = enqueue(gateway, "worker-stopped")
            pending = read_events(gateway, c, wait_seconds=.3)
            assert [row["kind"] for row in pending] == ["created", "dispatch_requested"]
            with endpoint(store, root, port):
                checked_result(wait_for(gateway, c, "finished", cursor=pending[-1]["id"]))
        assert model["calls"].count("/api/chat") == 3
    return {"peak_simultaneous_model_calls": barrier.maximum_active, "completed": 3, "foreign_session_http": 404,
            "immediate_dispatch_on_gateway_http": 422, "second_dispatcher_exit": 2,
            "cross_process_receipt_matches": True, "queued_task_completed_after_worker_restart": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    with TemporaryDirectory(prefix="profiler-gateway-") as scratch:
        folder = Path(scratch)
        before = baseline(root, folder)
        after = candidate(root, folder)
    write_json(args.output, {"baseline": before, "candidate": after, "historical_trace_kernel_events": 639,
                            "model_fixture": True, "new_gpu_samples": 0})


if __name__ == "__main__":
    main()
