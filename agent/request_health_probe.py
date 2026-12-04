"""Compare HTTP backpressure receipts with the operator request summary."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import httpx

from .assemble_development import write_json


BOOTSTRAP = """
from pathlib import Path
import sys,time
import uvicorn
from agent import service
from agent.task_store import TaskStore
from agent.telemetry import telemetry_file

root=Path(sys.argv[1])
store=TaskStore(root/'tasks.sqlite')
service.QUEUE_LIMIT=3

def work(owner,task):
    lease=store.acquire(owner,task,'request-health-fixture')
    if not hasattr(lease,'spec'):
        return lease
    if lease.spec.question=='private fixture active blocker':
        (root/'entered').touch()
        end=time.monotonic()+14
        while not (root/'release').exists() and time.monotonic()<end:
            time.sleep(.025)
    return store.finish(lease,{'stop_reason':'answered','answer':{'status':'answered'}},'request-health-fixture')

with telemetry_file(root/'spans.jsonl'):
    uvicorn.run(service.create_app(store,None,work,request_limit=12,session_queue_limit=2),
                host='127.0.0.1',port=int(sys.argv[2]),log_level='warning',access_log=False,proxy_headers=False)
"""


@contextmanager
def start_service(workdir, root, port, client):
    with (root / "service.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-c", BOOTSTRAP, str(root), str(port)], cwd=workdir,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 15
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if client.get("/health").is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(.1)
            else:
                raise RuntimeError("The instrumented service did not become healthy")
            yield
        finally:
            (root / "release").touch()
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=15)


def exercise(client, root, baseline):
    sessions = [{"Authorization": "Bearer " + client.post("/v1/sessions").raise_for_status().json()["token"]}
                for _ in range(4)]

    def register(owner, name, question="private fixture question"):
        response = client.post("/v1/tasks", headers=sessions[owner], json={"request_id": name, "spec": {"question": question}})
        return response.raise_for_status().json()["task_id"]

    def resume(owner, task, **params):
        return client.post(f"/v1/tasks/{task}/resume", headers=sessions[owner], params=params)

    def inspect(response, status, code):
        assert response.status_code == status
        assert response.json()["error"]["code"] == code
        return {"http_status": status, "failure_code": code}

    active = register(0, "active", "private fixture active blocker")
    ahead, surplus = [register(0, key) for key in ("ahead", "surplus")]
    peer, refused = register(1, "peer"), register(2, "refused")
    assert resume(0, active).raise_for_status().json()["scheduled"]
    entered = root / "entered"
    deadline = time.monotonic() + 5
    while not entered.is_file() and time.monotonic() < deadline:
        time.sleep(.02)
    assert entered.is_file()
    assert resume(0, ahead).raise_for_status().json()["scheduled"]
    observed = [inspect(resume(0, surplus), 429, "session_queue_full")]
    assert resume(1, peer).raise_for_status().json()["scheduled"]
    observed.append(inspect(resume(2, refused), 503, "queue_full"))
    observed.append(inspect(resume(2, refused, queued="false"), 503, "worker_busy"))
    path = f"/v1/tasks/{refused}"
    for _ in range(12):
        assert client.get(path, headers=sessions[3]).status_code == 404
    observed.append(inspect(client.get(path, headers=sessions[3]), 429, "rate_limited"))
    observed.append(inspect(client.get(path), 401, "unauthorized"))
    (root / "release").touch()
    client.get("/health").raise_for_status()

    command = [sys.executable, "-m", "agent.request_health", "--spans", str(root / "spans.jsonl")]
    report = json.loads(subprocess.check_output(command, timeout=12))
    dated = json.loads(subprocess.check_output(command + ["--since", "2000-01-01T00:00:00Z"], timeout=12))
    if baseline:
        assert report["failure_codes"] == {"unclassified": 17}
        assert dated["request_spans"] == 0 and dated["excluded_by_window"] == report["request_spans"]
    else:
        assert report["failure_codes"] == {row["failure_code"]: 1 for row in observed} | {"not_found": 12}
        assert dated["failure_codes"] == report["failure_codes"] and dated["excluded_by_window"] == 0
    assert {http: report["http_statuses"][http] for http in ("429", "503")} == {"429": 2, "503": 2}
    encoded = json.dumps(report)
    assert "private fixture" not in encoded and all(key not in encoded for key in (active, refused, *[s["Authorization"] for s in sessions]))
    return {"baseline": baseline, "observed_responses": observed, "report": report, "dated_request_spans": dated["request_spans"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    workdir = args.workdir.resolve(strict=True)
    with TemporaryDirectory(prefix="profiler-http-health-") as scratch:
        root = Path(scratch)
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
            with start_service(workdir, root, port, client):
                result = exercise(client, root, args.baseline)
    result["source_sha256"] = {name: sha256((workdir / "agent" / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                               for name in ("service.py", "telemetry.py")}
    write_json(args.output, result)
    print(json.dumps(result["report"]["failure_codes"]))


if __name__ == "__main__":
    main()
