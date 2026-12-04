"""Rehearse backend connection refusal and recovery using a separate local service."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import httpx

from .assemble_development import write_json
from .ollama_local import DEFAULT_PORT
from .service_smoke import read_events


RUN = "3090-round02-20261201-01/046-encoder-b1-s512-profile-w100-p0"
QUESTIONS = {
    "missing_measurement": f"For trace {RUN}, report the recorded kernel event count and measured SM occupancy.",
    "recorded_measurement": f"For registered profiler trace {RUN}, give the recorded number of kernel events.",
}

# Redirect the worker's backend connection during fault injection, leaving the installed model server untouched.
BOOTSTRAP = """
import http.client
from pathlib import Path
import sys
from agent.service import main

flag = Path(sys.argv.pop(1))
blocked_port = int(sys.argv.pop(1))
original = http.client.HTTPConnection

def connect(host, port, *args, **kwargs):
    if host == "127.0.0.1" and port == 11434 and flag.exists():
        port = blocked_port
    return original(host, port, *args, **kwargs)

http.client.HTTPConnection = connect
main()
"""


@contextmanager
def service(workdir, temp, client, port, flag, blocked_port, root, db, corpus, *, options=(), bootstrap=None):
    if bootstrap is not None:
        entry = ["-c", bootstrap]
    else:
        entry = ["-m", "agent.service"] if flag is None else ["-c", BOOTSTRAP, str(flag), str(blocked_port)]
    env = None if flag is None else {**os.environ, "PROFILER_MODEL_PORT": str(DEFAULT_PORT)}
    argv = [sys.executable, *entry, "--port", str(port),
            "--store", str(temp / "tasks.sqlite"), "--root", str(root), "--db", str(db), "--corpus", str(corpus),
            *options]
    with (temp / "service.log").open("ab") as log:
        proc = subprocess.Popen(argv, cwd=workdir, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("Service exited during startup")
                try:
                    if client.get("/health").is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(.15)
            else:
                raise RuntimeError("Service health check timed out")
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=15)


def observe(client, path, expected, after=0):
    deadline = time.monotonic() + 50
    while time.monotonic() < deadline:
        events = read_events(client, path.rsplit("/", 1)[-1], after, wait_seconds=1)
        if any(event["kind"] == expected for event in events):
            task = client.get(path).raise_for_status().json()
            return {"status": task["status"], "result": task["result"],
                    "events": [{key: event[key] for key in ("id", "kind", "detail")} for event in events]}
        if error := next((event for event in events if event["kind"] == "worker_error"), None):
            raise RuntimeError(f"Worker failed while waiting for {expected}: {error['detail']['code']}")
        time.sleep(.15)
    raise RuntimeError(f"Timed out waiting for {expected}")


def last_id(observation):
    return observation["events"][-1]["id"]


def trace_lookups(observation):
    return [event for event in observation["events"] if event["kind"] == "tool"
            and event["detail"]["name"] == "summarize_trace" and event["detail"]["status"] == "ok"]


def rehearse(args):
    with TemporaryDirectory(prefix="trace-model-outage-") as sandbox, socket.socket() as blocked:
        temp = Path(sandbox)
        blocked.bind(("127.0.0.1", 0))  # Bound and deliberately not listening.
        with socket.socket() as service_port:
            service_port.bind(("127.0.0.1", 0))
            port = service_port.getsockname()[1]
        flag = temp / "offline"
        flag.touch()
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(base_url=base, timeout=12, trust_env=False) as client:
            launch = (args.workdir, temp, client, port, flag, blocked.getsockname()[1], args.root, args.db, args.corpus)
            with service(*launch):
                token = client.post("/v1/sessions").raise_for_status().json()["token"]
                other = client.post("/v1/sessions").raise_for_status().json()["token"]
                client.headers["Authorization"] = "Bearer " + token
                paths, private_access = {}, []
                for key, question in QUESTIONS.items():
                    spec = {"question": question}
                    if key == "recorded_measurement":
                        spec["required_sources"] = ["experiment"]
                    task = client.post("/v1/tasks", json={"request_id": key, "spec": spec}).raise_for_status().json()
                    paths[key] = "/v1/tasks/" + task["task_id"]
                    private_access.append(client.get(paths[key], headers={"Authorization": "Bearer " + other}).status_code)
                for key in ("recorded_measurement", "missing_measurement"):
                    client.post(paths[key] + "/resume").raise_for_status()
                deferred = observe(client, paths["recorded_measurement"], "worker_error")
                offline = observe(client, paths["missing_measurement"], "worker_error" if args.baseline else "finished")
                assert deferred["status"] == "queued" and private_access == [404, 404]
                assert any(row["detail"].get("code") == "model_unavailable" for row in deferred["events"])
                if args.baseline:
                    assert offline["status"] == "queued" and offline["result"] is None
                    assert deferred["result"] is None and not trace_lookups(deferred) and not trace_lookups(offline)
                else:
                    assert offline["status"] == "insufficient_evidence" and len(trace_lookups(offline)) == 1
                    assert offline["result"]["answer"]["refusal_evidence"]["missing_metrics"] == ["sm_occupancy"]
                    assert offline["result"]["tokens"] == {"input": 0, "output": 0}
                    assert deferred["result"]["stop_reason"] == "model_unavailable"
                    assert deferred["result"]["retryable"] is True and len(trace_lookups(deferred)) == 1
            flag.unlink()
            with service(*launch):
                model_path = paths["recorded_measurement"]
                client.post(model_path + "/resume").raise_for_status()
                recovered = observe(client, model_path, "finished", last_id(deferred))
                assert recovered["status"] == "answered", recovered["status"]
                answer = recovered["result"]["answer"]
                rows = [field for claim in answer["claims"] if claim["claim"].get("run_id") == RUN
                        for field in claim.get("trace_metrics", []) if field["field"] == "kernel_events"]
                assert rows == [{"field": "kernel_events", "unit": "count", "value": 639}]
                if args.baseline:
                    assert len(trace_lookups(recovered)) == 1
                else:
                    assert not trace_lookups(recovered)
                    assert any(row["kind"] == "resumed" and row["detail"]["cached_tool_attempts"] == 1
                               for row in recovered["events"])
            flag.touch()
            with service(*launch):
                cached = None
                if not args.baseline:
                    evidence_path = paths["missing_measurement"]
                    client.post(evidence_path + "/resume").raise_for_status()
                    cached = observe(client, evidence_path, "terminal_result_reused", last_id(offline))
                    assert cached["result"] == offline["result"] and not trace_lookups(cached)
                persisted = client.get(model_path).raise_for_status().json()
                assert persisted["result"] == recovered["result"]
                client.post(model_path + "/resume").raise_for_status()
                model_recheck = observe(client, model_path, "worker_error", last_id(recovered))
                assert model_recheck["result"] == recovered["result"]
                assert any(row["detail"].get("code") == "model_unavailable" for row in model_recheck["events"])
            return {"baseline": args.baseline, "fault": "isolated_loopback_connection_refused",
                    "offline_missing_measurement": offline, "offline_model_deferred": deferred,
                    "recovered_model_task": recovered, "offline_cached_refusal": cached,
                    "offline_model_result_recheck": {"status": model_recheck["status"],
                                                     "events": model_recheck["events"]},
                    "cross_session_statuses": private_access}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workdir", "root", "db", "corpus", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline", action="store_true", help="Expect the original upfront model preflight")
    args = parser.parse_args()
    for name in ("workdir", "root", "db", "corpus"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    result = rehearse(args)
    write_json(args.output, result)
    print(json.dumps({"baseline": args.baseline, "offline_evidence_task": result["offline_missing_measurement"]["status"],
                      "interrupted_task": result["offline_model_deferred"]["status"],
                      "recovered_task": result["recovered_model_task"]["status"]}))


if __name__ == "__main__":
    main()
