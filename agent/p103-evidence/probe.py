"""Compare old and current task clients after a successful HTTP stream drops an event."""

import argparse
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.model_outage_probe import service
from agent.model_retry_probe import QUESTION, model_fixture, submit, wait_for
from agent.task_client import Journal
from agent.task_store import TaskSpec


BASELINE = "8c770959fabb04eebff97a3725d5880220dd34b5"
LOAD_OLD_CLIENT = """
import sys
from pathlib import Path
source = Path(sys.argv.pop(1))
__package__ = 'agent'
exec(compile(source.read_bytes(), str(source), 'exec'))
"""


@contextmanager
def relay(upstream, dropped_kind):
    cursors = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            headers = {name: self.headers[name] for name in ("Authorization", "Last-Event-ID") if name in self.headers}
            with httpx.Client(base_url=upstream, timeout=6, trust_env=False) as client:
                response = client.get(self.path, headers=headers)
            body = response.content
            if "/events?" in self.path:
                cursors.append(int(headers["Last-Event-ID"]))
                if len(cursors) == 1 and response.is_success:
                    frames = body.split(b"\n\n")
                    kept = [frame for frame in frames if f"event: {dropped_kind}".encode() not in frame.splitlines()]
                    assert len(kept) == len(frames) - 1
                    body = b"\n\n".join(kept)
            self.send_response(response.status_code)
            self.send_header("Content-Type", response.headers["Content-Type"])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, cursors
        finally:
            server.shutdown()
            thread.join()


def read_client(path, port, token, *, baseline=None):
    entry = ("-c", LOAD_OLD_CLIENT, str(baseline)) if baseline else ("-m", "agent.task_client")
    result = subprocess.run([sys.executable, *entry, "--journal", str(path), "--port", str(port), "--wait-seconds", "6"],
                            cwd=REPO, env={**os.environ, "PROFILER_SESSION_TOKEN": token}, timeout=12,
                            capture_output=True, text=True, encoding="utf-8", check=False)
    if result.returncode:
        raise RuntimeError(f"Task client returned {result.returncode}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def follow_through_relay(path, upstream, kind, token, task_id, *, baseline=None):
    with relay(upstream, kind) as (port, cursors):
        with closing(sqlite3.connect(path)) as db:
            journal = Journal(db, f"http://127.0.0.1:{port}", token, TaskSpec(question=QUESTION))
            journal.bind(task_id)
            journal.mark_dispatched()
        terminal = read_client(path, port, token, baseline=baseline)
    before = list(cursors)
    assert read_client(path, port, token, baseline=baseline) == terminal
    assert cursors == before
    with closing(sqlite3.connect(path)) as db:
        events = [json.loads(row[0]) for row in db.execute("SELECT payload FROM events ORDER BY id")]
        receipt = db.execute("SELECT count,cursor FROM terminal_receipt").fetchone()
    return terminal, events, before, receipt


def exercise(client, upstream, scratch):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + token
    task_id = submit(client, "terminal-event-reconciliation")
    observed = wait_for(client, task_id, "finished")
    events = observed["events"]
    result = client.get(f"/v1/tasks/{task_id}").raise_for_status().json()
    assert result["status"] == "answered" and result["result"]["answer"]["claims"][0]["trace_metrics"][0]["value"] == 639
    cursor = events[-1]["id"]
    assert client.get(f"/v1/tasks/{task_id}", params={"include_event_receipt": "true"}).raise_for_status().json() == {
        **result, "event_receipt": {"count": len(events), "cursor": cursor}}

    old_source = scratch / "baseline-client.py"
    old_source.write_bytes(subprocess.check_output(["git", "show", f"{BASELINE}:agent/task_client.py"], cwd=REPO))
    terminal, old_events, requests, receipt = follow_through_relay(scratch / "old.sqlite", upstream, "tool", token,
                                                                   task_id, baseline=old_source)
    assert terminal == {"task": result, "cursor": cursor} and requests == [0] and not receipt
    assert old_events == [event for event in events if event["kind"] != "tool"]
    versions = {"baseline": {"requests": requests, "cached_events": len(old_events), "reported_terminal_cursor": cursor}}
    for dropped, expected in (("tool", [0, 0]), ("finished", [0, events[-2]["id"]])):
        terminal, actual, requests, receipt = follow_through_relay(scratch / f"{dropped}.sqlite", upstream, dropped,
                                                                  token, task_id)
        assert terminal == {"task": result, "cursor": cursor} and actual == events and requests == expected
        assert receipt == (len(events), cursor)
        versions[dropped] = {"requests": requests, "cached_events": len(actual), "reported_terminal_cursor": cursor,
                             "matches_server_events": True}
    return {"server_events": len(events), "server_cursor": cursor, "dropped_streams_http": 200, "offline_replay_verified": True,
            "versions": versions, "model_fixture": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    with TemporaryDirectory(prefix="profiler-event-receipt-") as folder, model_fixture() as (model_port, model):
        model["mode"] = "ready"
        scratch = Path(folder)
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        upstream = f"http://127.0.0.1:{port}"
        with httpx.Client(base_url=upstream, timeout=8, trust_env=False) as client, service(
            REPO, scratch, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(model_port)),
        ):
            report = exercise(client, upstream, scratch)
        assert model["calls"].count("/api/chat") == 1
    write_json(args.output, report | {"model_calls": 1})


if __name__ == "__main__":
    main()
