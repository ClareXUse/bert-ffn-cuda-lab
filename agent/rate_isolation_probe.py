"""Check rate admission for a bounded, disposable multi-session service."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import httpx

from .assemble_development import write_json
from .http_metrics_probe import sample
from .request_health import summarize


LIMIT = 4
TASK_ROUTE = "/v1/tasks/{id}"
BOOTSTRAP = """
from pathlib import Path
import sys
import uvicorn
from agent.service import create_app
from agent.task_store import TaskStore
from agent.telemetry import telemetry_file

root = Path(sys.argv[1])
with telemetry_file(root / "spans.jsonl"):
    app = create_app(TaskStore(root / "tasks.sqlite"), None, None, request_limit=int(sys.argv[3]),
                     expose_metrics=True)
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[2]), log_level="warning", proxy_headers=False)
"""


@contextmanager
def service(root):
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    with (root / "service.log").open("ab") as log, httpx.Client(
        base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=3
    ) as client:
        proc = subprocess.Popen(
            [sys.executable, "-c", BOOTSTRAP, str(root), str(port), str(LIMIT)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    if client.get("/health").is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(.08)
            else:
                raise RuntimeError("Rate isolation fixture did not start")
            yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=12)


def auth(client):
    return {"Authorization": "Bearer " + client.post("/v1/sessions").raise_for_status().json()["token"]}


def register(client, headers, name):
    reply = client.post("/v1/tasks", headers=headers,
                        json={"request_id": name, "spec": {"question": "Check profiler task admission"}})
    return "/v1/tasks/" + reply.raise_for_status().json()["task_id"]


def outcome(reply):
    body = reply.json() if reply.is_error else {}
    if reply.status_code == 429:
        assert int(reply.headers["Retry-After"]) > 0
    return {"status": reply.status_code, "code": body.get("error", {}).get("code")}


def repeat(client, path, headers, count):
    counts = Counter()
    for _ in range(count):
        item = outcome(client.get(path, headers=headers))
        counts[str(item["status"])] += 1
    return dict(counts)


def session_pressure(client, baseline):
    first, peer = auth(client), auth(client)
    path, peer_task = register(client, first, "first"), register(client, peer, "peer")
    pressure = repeat(client, path, first, 20)
    assert pressure == {"200": 3, "429": 17}
    after = outcome(client.get(peer_task, headers=peer))
    events = client.get(peer_task + "/events", headers=peer, params={"wait_seconds": .1})
    assert (after["status"], events.status_code) == ((429, 429) if baseline else (200, 200))
    if not baseline:
        assert "event: created" in events.text
    return {"noisy_session": pressure, "peer_task_status": after, "peer_events_status": events.status_code}


def shared_saturation(client, baseline):
    owners = [auth(client) for _ in range(5)]
    first = [repeat(client, "/v1/tasks/missing", owner, LIMIT) for owner in owners[:-1]]
    assert first == [{"404": LIMIT}] * 4
    denied = outcome(client.get("/v1/tasks/missing", headers=owners[-1]))
    assert denied == {"status": 429, "code": "rate_limited" if baseline else "ingress_rate_limited"}
    return {"admitted": sum(row["404"] for row in first), "shared_rejection": denied}


def credential_pressure(client, baseline):
    peer, cold = auth(client), auth(client)
    peer_task = register(client, peer, "primed")
    path = "/v1/tasks/missing"
    credentials = repeat(client, path, {"Authorization": "Bearer " + "0" * 43}, 18)
    assert credentials == {"401": 15, "429": 3}
    after = outcome(client.get(peer_task, headers=peer))
    unverified = outcome(client.get(path, headers=cold))
    assert after["status"] == (429 if baseline else 200)
    assert unverified == {"status": 429, "code": "rate_limited" if baseline else "auth_rate_limited"}
    return {"unverified_burst": credentials, "verified_peer": after, "unused_credential": unverified}


def run(baseline):
    results = {}
    with TemporaryDirectory(prefix="profiler-rate-isolation-") as directory:
        for scenario in (session_pressure, shared_saturation, credential_pressure):
            root = Path(directory) / scenario.__name__
            root.mkdir()
            with service(root) as client:
                result = scenario(client, baseline)
                assert client.get("/health").raise_for_status().json() == {"status": "ok"}
                failures = summarize(root / "spans.jsonl")["routes"][TASK_ROUTE]["failure_codes"]
                exposition = client.get("/metrics").raise_for_status().text
                for reason, count in failures.items():
                    assert sample(exposition, "profiler_http_failures_total", route=TASK_ROUTE, reason=reason) == count
            results[scenario.__name__] = {**result, "task_failure_counts": failures}
    return {"baseline": baseline, "per_session_limit": LIMIT, "scenarios": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.baseline)
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
