"""Stop the primary gateway while the real CLI follows a durable task."""

import argparse
from contextlib import closing, contextmanager, nullcontext
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.model_outage_probe import service
from agent.model_retry_probe import QUESTION, model_fixture, wait_for
from agent.observability import replay
from agent.ollama_local import Ollama
from agent.service_smoke import read_events
from agent.task_affinity import TASK_STORE_HEADER, TASK_STORE_ROUTE
from agent.task_store import dump, hash_value


@contextmanager
def endpoint(root, scratch, model_port, *, gateway=False):
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    options = ["--model-port", str(model_port)]
    if gateway:
        options.append("--gateway-only")
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
        REPO, scratch, client, port, None, model_port, root, root / "evidence.sqlite", root / "corpus.sqlite", options=options,
    ) as process:
        yield client, process


def wait_prefix(db_path, process):
    deadline = time.monotonic() + 16
    while process.poll() is None and time.monotonic() < deadline:
        try:
            with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=.15)) as db:
                task, dispatched = db.execute("SELECT task_id, dispatched FROM task").fetchone() or (None, False)
                events = [json.loads(row[0]) for row in db.execute("SELECT payload FROM events ORDER BY id")]
                if task and dispatched and [row["kind"] for row in events] == ["created", "dispatch_requested"]:
                    return task, events
        except sqlite3.OperationalError:
            pass
        time.sleep(.05)
    raise RuntimeError("The client did not commit the pre-interruption SSE prefix")


def verify_standby_guard(root, scratch, port, token, expected):
    other = scratch / "different-store"
    other.mkdir()
    # Copy a valid session and the completed task, so checking credentials or task existence alone would be insufficient.
    with closing(sqlite3.connect(scratch / "tasks.sqlite")) as original, closing(sqlite3.connect(other / "tasks.sqlite")) as copy:
        original.backup(copy)
    with endpoint(root, other, port, gateway=True) as (client, _):
        assert client.get(TASK_STORE_ROUTE).status_code == 401
        client.headers["Authorization"] = f"Bearer {token}"
        assert client.get(TASK_STORE_ROUTE).raise_for_status().json()["affinity"] != expected
        reply = client.post("/v1/tasks", headers={TASK_STORE_HEADER: expected}, json={
            "request_id": "wrong-store-fixture", "spec": {"question": QUESTION},
        })
        assert reply.status_code == 409 and reply.json()["error"]["code"] == "task_store_mismatch"
    with closing(sqlite3.connect(other / "tasks.sqlite")) as copy:
        assert copy.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1


def exercise(root, scratch, model_port, *, failover, model_identity):
    live = model_identity is not None
    with endpoint(root, scratch, model_port, gateway=True) as (primary, first), endpoint(
        root, scratch, model_port, gateway=True,
    ) as (standby, _):
        token = primary.post("/v1/sessions").raise_for_status().json()["token"]
        for client in (primary, standby):
            client.headers["Authorization"] = f"Bearer {token}"
        expected = primary.get(TASK_STORE_ROUTE).raise_for_status().json()["affinity"]
        assert standby.get(TASK_STORE_ROUTE).raise_for_status().json()["affinity"] == expected
        journal, spec = scratch / "client.sqlite", scratch / "spec.json"
        write_json(spec, {"question": QUESTION, "required_sources": ["experiment"]})
        wait_seconds = 190 if live else 28 if failover else 5
        ports = ["--fallback-port", str(standby.base_url.port)] if failover else []
        watchdog = subprocess.Popen([sys.executable, "-m", "agent.task_client", "--journal", str(journal),
                                     "--port", str(primary.base_url.port), "--wait-seconds", str(wait_seconds),
                                     "--spec", str(spec), *ports], cwd=REPO,
                                    env={**os.environ, "PROFILER_SESSION_TOKEN": token}, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            task, prefix = wait_prefix(journal, watchdog)
            first.kill()
            first.wait(timeout=5)
            with endpoint(root, scratch, model_port):
                # The worker can complete continuously even after the gateway process has exited.
                if not live:
                    wait_for(standby, task, "finished", cursor=prefix[-1]["id"])
                output, error = watchdog.communicate(timeout=wait_seconds + 8)
                assert watchdog.returncode == (0 if failover else 3), (watchdog.returncode, error)
                client_receipt = json.loads(output)
                status = standby.get(f"/v1/tasks/{task}").raise_for_status().json()
                events = read_events(standby, task, wait_seconds=.3)
        finally:
            if watchdog.poll() is None:
                watchdog.kill()
                watchdog.communicate(timeout=5)
        with closing(sqlite3.connect(journal)) as db:
            local_events = [json.loads(row[0]) for row in db.execute("SELECT payload FROM events ORDER BY id")]
        with closing(sqlite3.connect(scratch / "tasks.sqlite")) as db:
            assert [row[0] for row in db.execute("SELECT id FROM tasks")] == [task]
            fingerprint, = db.execute("SELECT fingerprint FROM task_models WHERE task=?", (task,)).fetchone()
        if live:
            assert fingerprint == hash_value(dump(model_identity)), "The worker admitted a different model configuration"
        assert status["task_id"] == task and status["status"] == "answered"
        assert local_events[:len(prefix)] == events[:len(prefix)] == prefix
        assert sum(event["kind"] == "dispatch_requested" for event in events) == 1
        if failover:
            assert client_receipt == {"task": status, "cursor": events[-1]["id"]}
            assert local_events == events
        else:
            assert client_receipt == {"task_id": task, "cursor": prefix[-1]["id"], "pending": True}
        audit = replay(status["result"], require_references=True)
        claim, = status["result"]["answer"]["claims"]
        assert claim["trace_metrics"] == [{"field": "kernel_events", "value": 639, "unit": "count"}]
        assert sum(row["event"] == "model" for row in status["result"]["trace"]) == 1
        mismatch = False
        if failover and not live:
            verify_standby_guard(root, scratch, model_port, token, expected)
            mismatch = True
    return ({"client_completed": failover, "client_exit_code": watchdog.returncode, "initial_cursor": prefix[-1]["id"],
             "client_final_cursor": client_receipt["cursor"], "server_final_cursor": events[-1]["id"],
             "server_dispatches": 1, "registered_tasks": 1, "server_answered": True,
             "terminal_event_receipt_matches": local_events == events, "copied_store_rejected": mismatch,
             "model_fixture": not live, "model_generations": 1, "new_gpu_samples": 0},
            {"client": client_receipt, "client_events": local_events, "server_task": status,
             "server_events": events, "pre_interruption_prefix": prefix, "observability_replay": audit})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--baseline", action="store_true", help="Use the original single-origin client mode")
    parser.add_argument("--live-model-port", type=int, help="Use an existing local Qwen3 32B instead of the model fixture")
    args = parser.parse_args()
    if args.live_model_port is not None and not 1 <= args.live_model_port <= 65535:
        parser.error("Use a valid loopback model port.")
    live = args.live_model_port is not None
    identity = Ollama(output_tokens=850, port=args.live_model_port).describe() if live else None
    backend = nullcontext((args.live_model_port, {"mode": "ready"})) if live else model_fixture()
    with TemporaryDirectory(prefix="profiler-gateway-failover-") as folder, backend as (port, model):
        model["mode"] = "ready"
        result, raw = exercise(args.root.resolve(strict=True), Path(folder), port,
                               failover=not args.baseline, model_identity=identity)
        if not live:
            assert model["calls"].count("/api/chat") == 1
    if live:
        raw["model_identity"] = identity
        result["model_identity"] = identity
        result["worker_model_fingerprint_verified"] = True
    if args.raw_output:
        write_json(args.raw_output, raw)
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
