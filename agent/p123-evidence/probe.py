"""Exercise stream-capacity failover through real shared-store gateways and the durable CLI."""

import argparse
from contextlib import ExitStack, closing, contextmanager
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
from agent.model_outage_probe import RUN, service
from agent.model_retry_probe import QUESTION as MODEL_QUESTION
from agent.observability import replay
from agent.ollama_local import Ollama
from agent.service_smoke import read_events
from agent.task_store import REUSABLE_RESULTS, TERMINAL, dump, hash_value


SECOND = RUN.split("/", 1)[0] + "/048-encoder-b8-s32-profile-w100-p0"
QUESTION = f"For traces {RUN} and {SECOND}, report only the kernel event count for each."


@contextmanager
def endpoint(root, scratch, model_port, *, gateway=False, session_limit=0):
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    options = ["--model-port", str(model_port)]
    if gateway:
        options += ["--gateway-only", "--session-stream-limit", str(session_limit)]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=8, trust_env=False) as client, service(
        REPO, scratch, client, port, None, model_port, root, root / "evidence.sqlite", root / "corpus.sqlite",
        options=options,
    ):
        yield client


def follow(primary, standby, journal, token, *, wait, spec=None, without_standby=False):
    command = [sys.executable, "-m", "agent.task_client", "--port", str(primary.base_url.port),
               "--journal", str(journal), "--wait-seconds", str(wait)]
    if not without_standby:
        command += ["--fallback-port", str(standby.base_url.port)]
    if spec is not None:
        command += ["--spec", str(spec)]
    output = subprocess.run(command, cwd=REPO, env={**os.environ, "PROFILER_SESSION_TOKEN": token},
                            capture_output=True, text=True, encoding="utf-8", timeout=wait + 8)
    assert output.returncode in (0, 3), (output.returncode, output.stderr)
    return output.returncode, json.loads(output.stdout)


def admission(client, path):
    reply = client.get(path + "/events", params={"wait_seconds": .1})
    return reply.status_code, reply.json()["error"]["code"], reply.headers["retry-after"]


def local_events(journal):
    with closing(sqlite3.connect(journal)) as db:
        return [json.loads(row[0]) for row in db.execute("SELECT payload FROM events ORDER BY id")]


def exercise(root, scratch, model_port, *, session_limit, model=None, raw_output=None):
    with endpoint(root, scratch, model_port, gateway=True, session_limit=session_limit) as primary, endpoint(
        root, scratch, model_port, gateway=True,
    ) as standby:
        token = primary.post("/v1/sessions").raise_for_status().json()["token"]
        for client in (primary, standby):
            client.headers["Authorization"] = f"Bearer {token}"
        journal, spec = scratch / "follow.sqlite", scratch / "spec.json"
        write_json(spec, {"question": MODEL_QUESTION if model is not None else QUESTION,
                          "required_sources": ["experiment"]})
        code, pending = follow(primary, standby, journal, token, wait=3, spec=spec)
        assert code == 3 and pending["pending"], pending
        task = pending["task_id"]
        prefix = local_events(journal)
        assert [row["kind"] for row in prefix] == ["created", "dispatch_requested"]
        assert prefix[-1]["id"] == pending["cursor"]

        holder = primary.post("/v1/tasks", json={"request_id": "stream-holder",
                                                "spec": {"question": "Hold a subscription open"}}).raise_for_status().json()
        holder_path = f"/v1/tasks/{holder['task_id']}"
        path = f"/v1/tasks/{task}"
        capacity = (429, "session_stream_full", "1") if session_limit else (503, "stream_full", "1")
        with endpoint(root, scratch, model_port), ExitStack() as streams:
            if model is not None:
                deadline = time.monotonic() + 115
                while time.monotonic() < deadline:
                    observed = standby.get(path).raise_for_status().json()
                    if observed["status"] in TERMINAL:
                        assert observed["status"] in REUSABLE_RESULTS, observed["result"]["stop_reason"]
                        break
                    time.sleep(2)
                else:
                    raise RuntimeError("The registered model did not complete within the rehearsal budget")
            server_events = read_events(standby, task, wait_seconds=4)
            assert server_events[-1]["kind"] == "finished", server_events
            status = standby.get(path).raise_for_status().json()
            assert status["status"] == "answered"
            replay(status["result"], require_references=True)
            claims = status["result"]["answer"]["claims"]
            assert len(claims) == (1 if model is not None else 2)
            assert sum(event["event"] == "model" for event in status["result"]["trace"]) == int(model is not None)
            if model is not None:
                assert claims[0]["trace_metrics"] == [{"field": "kernel_events", "value": 639, "unit": "count"}]
            for _ in range(session_limit or 16):
                response = streams.enter_context(primary.stream("GET", holder_path + "/events", params={"wait_seconds": 25}))
                assert response.status_code == 200
            assert admission(primary, path) == capacity and primary.get("/health").is_success
            single, single_result = follow(primary, standby, journal, token, wait=2, without_standby=True)
            assert single == 3 and single_result == pending
            code, recovered = follow(primary, standby, journal, token, wait=4)
            assert admission(primary, path) == capacity, "The primary must stay saturated for the entire comparison"
        observed = local_events(journal)
        if code == 0:
            assert recovered == {"task": status, "cursor": server_events[-1]["id"]}
            assert observed == server_events
        else:
            assert recovered == pending and observed == prefix
        with closing(sqlite3.connect(scratch / "tasks.sqlite")) as db:
            assert {row[0] for row in db.execute("SELECT id FROM tasks")} == {task, holder["task_id"]}
            if model is not None:
                fingerprint, = db.execute("SELECT fingerprint FROM task_models WHERE task=?", (task,)).fetchone()
                assert fingerprint == hash_value(dump(model))
        assert sum(row["kind"] == "dispatch_requested" for row in server_events) == 1
        if raw_output is not None:
            write_json(raw_output, {"model_identity": model, "worker_model_fingerprint_verified": True,
                                    "server_task": status, "server_events": server_events,
                                    "client_events": observed, "client_receipt": recovered})
        return {"primary_saturated_code": capacity[1], "primary_retry_after_seconds": int(capacity[2]),
                "primary_remained_healthy": True, "single_gateway_exit_code": single,
                "fallback_exit_code": code, "saved_prefix_events": len(prefix), "server_events": len(server_events),
                "client_events": len(observed), "full_event_history_matches": observed == server_events,
                "task_dispatches": 1, "verified_trace_claims": len(claims)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-failover", action="store_true")
    parser.add_argument("--live-model-port", type=int, help="Rehearse the per-session limit with installed Qwen3")
    parser.add_argument("--raw-output", type=Path, help="Save the live model's task and event receipts")
    args = parser.parse_args()
    if args.live_model_port is not None and not 1 <= args.live_model_port <= 65535:
        parser.error("Use a valid loopback model port.")
    if args.raw_output is not None and args.live_model_port is None:
        parser.error("Use --raw-output with --live-model-port.")
    root = args.root.resolve(strict=True)
    live = args.live_model_port is not None
    with TemporaryDirectory(prefix="profiler-stream-failover-") as temp, socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        model_port = args.live_model_port if live else reserve.getsockname()[1]
        identity = Ollama(output_tokens=850, port=model_port).describe() if live else None
        result = {}
        modes = (("per_session", 1),) if live else (("per_session", 1), ("per_gateway", 0))
        for mode, limit in modes:
            scratch = Path(temp) / mode
            scratch.mkdir()
            result[mode] = exercise(root, scratch, model_port, session_limit=limit, model=identity,
                                    raw_output=args.raw_output)
    if args.require_failover and not all(row["full_event_history_matches"] for row in result.values()):
        raise SystemExit("The fallback gateways did not deliver the full terminal event histories")
    write_json(args.output, {"gateway_controls": result, "new_gpu_samples": 0, "new_model_generations": int(live)})

if __name__ == "__main__":
    main()
