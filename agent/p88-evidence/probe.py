"""Check HTTP and SSE recovery while another process locks the task store."""

import argparse
from contextlib import closing, contextmanager
import json
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.model_outage_probe import service
from agent.service_smoke import read_events
from agent.task_store import contention


LOCK_PEER = """
from contextlib import closing
from pathlib import Path
import sqlite3,sys

with closing(sqlite3.connect(sys.argv[1], timeout=5)) as db:
    assert db.execute('PRAGMA locking_mode=EXCLUSIVE').fetchone()[0] == 'exclusive'
    db.execute('BEGIN EXCLUSIVE')
    assert db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
    Path(sys.argv[2]).touch()
    sys.stdin.readline()
    db.rollback()
"""


@contextmanager
def held_lock(root):
    store = root / "tasks.sqlite"
    marker = root / "lock-held"
    peer = subprocess.Popen([sys.executable, "-c", LOCK_PEER, str(store), str(marker)], stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    started = False
    try:
        until = time.monotonic() + 8
        while not marker.is_file() and peer.poll() is None and time.monotonic() < until:
            time.sleep(.025)
        started = marker.is_file()
        if not started:
            raise RuntimeError("The peer process did not obtain the task-store lock")
        try:
            with closing(sqlite3.connect(store, timeout=0)) as db:
                db.execute("SELECT count(*) FROM sessions").fetchone()
        except sqlite3.OperationalError as exc:
            if not contention(exc):
                raise
        else:
            raise RuntimeError("The separate SQLite connection could read through the lock")
        yield
    finally:
        if not started and peer.poll() is None:
            peer.terminate()
        _, errors = peer.communicate(b"\n", timeout=10)
        if started and peer.returncode:
            raise RuntimeError(errors.decode(errors="replace"))


def exercise(client, root):
    foreign = client.post("/v1/sessions").raise_for_status().json()["token"]
    bearer = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + bearer
    created = client.post("/v1/tasks", json={"request_id": "client-retry", "spec": {"question": "Store lock test"}})
    task_id = created.raise_for_status().json()["task_id"]
    path = f"/v1/tasks/{task_id}"
    with client.stream("GET", path + "/events", params={"wait_seconds": 12}) as stream:
        stream.raise_for_status()
        sse_status = stream.status_code
        lines = stream.iter_lines()
        first = None
        for line in lines:
            if line.startswith("data: "):
                first = json.loads(line[6:])
                break
        if first is None or first["kind"] != "created":
            raise ValueError("Expected the pre-lock created event")

        with held_lock(root):
            with httpx.Client(base_url=client.base_url, timeout=5, trust_env=False) as health_client:
                healthy = health_client.get("/health").status_code
            blocked = client.get(path)
            try:
                remaining = [line for line in lines if line]
                disconnect = None
            except (httpx.RemoteProtocolError, httpx.ReadError):
                remaining, disconnect = [], "incomplete_response"
            code = blocked.json().get("error", {}).get("code") if "application/json" in blocked.headers.get("content-type", "") else None
    unavailable = {"status": blocked.status_code, "error_code": code, "retry_after": blocked.headers.get("Retry-After")}

    with httpx.Client(base_url=client.base_url, headers=client.headers, timeout=8, trust_env=False) as recovered:
        if recovered.post(path + "/cancel").raise_for_status().json()["status"] != "cancelled":
            raise ValueError("Task could not be cancelled after the peer released the lock")
        replay = read_events(recovered, task_id, cursor=first["id"], wait_seconds=.5)
        other = recovered.get(path, headers={"Authorization": f"Bearer {foreign}"}).status_code
    events = [first, *replay]
    event_ids = [event["id"] for event in events]
    if ([event["kind"] for event in events] != ["created", "cancel_requested", "cancelled"]
        or event_ids != sorted(set(event_ids)) or healthy != 200):
        raise ValueError("Recovery missed, duplicated or reordered cursor events")
    if other != 404:
        raise ValueError("Task ownership changed after retry")
    return {"locked_http": unavailable, "health_during_lock": healthy, "foreign_task_status": other,
            "sse_status": sse_status, "sse_disconnect": disconnect, "sse_lock_frames": remaining,
            "retained_events": [{"kind": event["kind"], "id": event["id"]} for event in events]}


def run(workdir, root):
    with TemporaryDirectory(prefix="profiler-read-lock-") as folder:
        scratch = Path(folder)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15, trust_env=False) as client, service(
            workdir, scratch, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite"
        ):
            return exercise(client, scratch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect", choices=("baseline", "backoff"), required=True)
    args = parser.parse_args()
    data = run(Path.cwd(), args.root.resolve(strict=True))
    write_json(args.output, data)
    if args.expect == "backoff":
        expected = {"status": 503, "error_code": "store_busy", "retry_after": "1"}
        if data["locked_http"] != expected or data["sse_disconnect"] or data["sse_lock_frames"] != ["retry: 1000"]:
            raise ValueError("The retryable HTTP and SSE contracts were not met")
    elif data["locked_http"]["status"] != 500 or data["sse_disconnect"] != "incomplete_response":
        raise ValueError("The original untyped failure did not reproduce")
    print(json.dumps(data))


if __name__ == "__main__":
    main()
