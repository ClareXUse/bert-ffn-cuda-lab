"""Measure idle SQLite reads and cursor replay on a loopback SSE service."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time

import httpx

from .assemble_development import write_json
from .service_smoke import read_events


SUBSCRIBERS = 8
QUIET_SECONDS = 2.25
BOOTSTRAP = """
import json,sys,threading,time
from pathlib import Path
import uvicorn
from agent.service import create_app
from agent.task_store import TaskStore

lock = threading.Lock()
path = Path(sys.argv[2])
class ObservedStore(TaskStore):
    def event_page(self, bearer, task_id, after):
        page = super().event_page(bearer, task_id, after)
        with lock, path.open('a', encoding='utf-8') as f:
            f.write(json.dumps({'at': time.time(), 'task': task_id, 'after': after})+'\\n')
        return page

uvicorn.run(create_app(ObservedStore(Path(sys.argv[1])), None, None), host='127.0.0.1',
            port=int(sys.argv[3]), log_level='warning', access_log=False, proxy_headers=False)
"""


@contextmanager
def instrumented_service(workdir, scratch, port, client):
    reads = scratch / "reads.jsonl"
    with (scratch / "service.log").open("w", encoding="utf-8") as output:
        process = subprocess.Popen([sys.executable, "-c", BOOTSTRAP, str(scratch / "tasks.sqlite"), str(reads), str(port)],
                                   cwd=workdir, stdout=output, stderr=output, stdin=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    if client.get("/health").is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(.1)
            else:
                raise RuntimeError("Instrumented SSE service did not reach its health check")
            yield reads
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=15)


def watch(base, auth, task, ready):
    with httpx.Client(base_url=base, headers=auth, timeout=12, trust_env=False) as viewer:
        with viewer.stream("GET", f"/v1/tasks/{task}/events", params={"wait_seconds": 7}) as response:
            response.raise_for_status()
            result = []
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                event = json.loads(line.removeprefix("data: "))
                result.append(event)
                if event["kind"] == "created":
                    ready.set()
                elif event["kind"] == "cancelled":
                    return result, round((time.time() - event["at"]) * 1000, 3)
    raise RuntimeError("An SSE client missed the terminal event")


def exercise(reads, base, client, baseline):
    auth, other = ({"Authorization": "Bearer " + client.post("/v1/sessions").raise_for_status().json()["token"]}
                   for _ in range(2))

    def register(owner, key):
        reply = client.post("/v1/tasks", headers=owner, json={"request_id": key, "spec": {"question": "Inspect the trace"}})
        return reply.raise_for_status().json()["task_id"]

    task = register(auth, "watched")
    separate = register(other, "second-session")
    with httpx.Client(base_url=base, headers=auth, timeout=10, trust_env=False) as viewer:
        checkpoint = read_events(viewer, task, first_only=True, wait_seconds=.5)
    if len(checkpoint) != 1 or checkpoint[0]["kind"] != "created":
        raise ValueError("The disconnected client did not save its initial cursor")
    ready = [threading.Event() for _ in range(SUBSCRIBERS)]
    with ThreadPoolExecutor(max_workers=SUBSCRIBERS) as readers:
        outstanding = [readers.submit(watch, base, auth, task, flag) for flag in ready]
        if not all(flag.wait(3) for flag in ready):
            raise RuntimeError("The SSE listeners failed to receive their initial event")
        start = time.time()
        time.sleep(QUIET_SECONDS)
        end = time.time()
        health = client.get("/health").status_code
        second = client.get(f"/v1/tasks/{separate}", headers=other).status_code
        foreign = client.get(f"/v1/tasks/{task}", headers=other).status_code
        client.post(f"/v1/tasks/{task}/cancel", headers=auth).raise_for_status()
        captured = [future.result() for future in outstanding]

    rows = [json.loads(line) for line in reads.read_bytes().splitlines()]
    idle_reads = [row["at"]-start for row in rows if row["task"] == task and start <= row["at"] < end]
    expected = ["created", "cancel_requested", "cancelled"]
    history = captured[0][0]
    if [item["kind"] for item in history] != expected or any(events != history for events, _ in captured):
        raise ValueError("SSE readers did not receive the same ordered, durable history")
    with httpx.Client(base_url=base, headers=auth, timeout=10, trust_env=False) as viewer:
        replayed = read_events(viewer, task, checkpoint[0]["id"], wait_seconds=.5)
    if checkpoint != history[:1] or replayed != history[1:] or (health, second, foreign) != (200, 200, 404):
        raise ValueError("Cursor replay, second-session access, or cross-session isolation regressed")
    if (baseline and len(idle_reads) < 60) or (not baseline and len(idle_reads) > 24):
        raise ValueError(f"Unexpected count of event-page reads during the quiet window: {len(idle_reads)}")
    return {"baseline": baseline, "subscribers": SUBSCRIBERS, "quiet_seconds": round(end-start, 6),
            "idle_event_page_reads": len(idle_reads), "idle_read_offsets_ms": [round(value * 1000, 3) for value in idle_reads],
            "terminal_delivery_ms": [latency for _, latency in captured], "stream_events": history,
            "last_event_id_after_disconnect": checkpoint[0]["id"], "replayed_events": replayed,
            "health_http": health, "second_session_http": second, "foreign_http": foreign}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    workdir = args.workdir.resolve(strict=True)
    with TemporaryDirectory(prefix="profiler-sse-probe-") as directory:
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(base_url=base, timeout=10, trust_env=False) as client:
            with instrumented_service(workdir, Path(directory), port, client) as reads:
                report = exercise(reads, base, client, args.baseline)
    report["source_sha256"] = {name: sha256((workdir / "agent" / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                               for name in ("service.py", "task_store.py")}
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ("idle_event_page_reads", "terminal_delivery_ms", "second_session_http")}))


if __name__ == "__main__":
    main()
