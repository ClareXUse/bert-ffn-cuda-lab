"""Rehearse durable failover when a loopback proxy leaves a response unfinished."""

import argparse
from contextlib import closing, contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
import json
from pathlib import Path
import socket
import sqlite3
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.observability import replay
from agent.service_smoke import read_events
from agent.task_affinity import TASK_STORE_HEADER

gateway_probe = import_module("agent.p147-evidence.probe")


@contextmanager
def proxy(upstream):
    stop = Event()
    faults, seen = {}, []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def forward(self):
            path = urlsplit(self.path).path
            headers = {key: value for key, value in self.headers.items()
                       if key.lower() in {"authorization", "content-type", "last-event-id", TASK_STORE_HEADER}}
            if fault := faults.get(path):
                mode, payload = fault
                seen.append((path, mode, self.headers.get("Last-Event-ID")))
                if mode == "status_headers":
                    stop.wait(7)
                    return
                if mode == "proxy_error_body":
                    self.send_response(503)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Retry-After", "8")
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()
                if mode == "proxy_error_body":
                    stop.wait(7)
                    return
                for _ in range(70):
                    if stop.wait(.1):
                        break
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            target = path + "?wait_seconds=.1" if path.endswith("/events") else self.path
            reply = upstream.request(self.command, target, headers=headers, content=body)
            self.send_response(reply.status_code)
            if "content-type" in reply.headers:
                self.send_header("Content-Type", reply.headers["content-type"])
            self.end_headers()
            self.wfile.write(reply.content)

        def handle_request(self):
            with suppress(ConnectionError):
                self.forward()

        do_GET = do_POST = handle_request

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, faults, seen
        finally:
            stop.set()
            server.shutdown()
            thread.join(timeout=3)


def exercise(root, scratch, model_port, checkout, mode):
    endpoint, follow, local_events = gateway_probe.endpoint, gateway_probe.follow, gateway_probe.local_events
    with endpoint(root, scratch, model_port, gateway=True) as primary, endpoint(
        root, scratch, model_port, gateway=True,
    ) as standby, proxy(primary) as (primary_port, faults, seen):
        token = primary.post("/v1/sessions").raise_for_status().json()["token"]
        standby.headers["Authorization"] = f"Bearer {token}"
        journal, spec = scratch / "follow.sqlite", scratch / "spec.json"
        write_json(spec, {"question": gateway_probe.QUESTION, "required_sources": ["experiment"]})
        code, pending = follow(primary_port, standby, journal, token, checkout, spec=spec)
        prefix = local_events(journal)
        assert code == 3 and pending["pending"] and pending["cursor"] == prefix[-1]["id"]
        assert [row["kind"] for row in prefix] == ["created", "dispatch_requested"]

        task_id = pending["task_id"]
        path = f"/v1/tasks/{task_id}"
        with endpoint(root, scratch, model_port):
            server_events = read_events(standby, task_id, wait_seconds=5)
            status = standby.get(path).raise_for_status().json()
            assert server_events[-1]["kind"] == "finished" and status["status"] == "answered"
            replay(status["result"], require_references=True)
            if mode == "event_body":
                row = server_events[len(prefix)]
                payload = f"id: {row['id']}\nevent: {row['kind']}\ndata: {json.dumps(row)}\n\n".encode()
                faults[path + "/events"] = (mode, payload)
                received_from_primary = len(prefix) + 1
                expected_call = (path + "/events", mode, str(pending["cursor"]))
            else:
                faults[path] = (mode, b"<p>Proxy error")
                received_from_primary = len(prefix)
                expected_call = (path, mode, None)
            code, recovered = follow(primary_port, standby, journal, token, checkout)
        assert seen == [expected_call]
        observed = local_events(journal)
        if code == 0:
            assert recovered == {"task": status, "cursor": server_events[-1]["id"]}
            assert observed == server_events
        else:
            assert len(observed) == received_from_primary and observed == server_events[:received_from_primary]
            assert recovered == {"task_id": task_id, "pending": True, "cursor": observed[-1]["id"]}
        assert sum(row["kind"] == "dispatch_requested" for row in server_events) == 1
        assert not any(row["event"] == "model" for row in status["result"]["trace"])
        with closing(sqlite3.connect(scratch / "tasks.sqlite")) as db:
            assert db.execute("SELECT id FROM tasks").fetchall() == [(task_id,)]
        return {"client_exit_code": code, "client_events": len(observed), "server_events": len(server_events),
                "full_event_history_matches": observed == server_events, "events_from_primary": received_from_primary,
                "task_count": 1, "dispatches": 1, "new_model_generations": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, default=REPO)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-failover", action="store_true")
    args = parser.parse_args()
    root, checkout = args.root.resolve(strict=True), args.checkout.resolve(strict=True)
    with TemporaryDirectory(prefix="profiler-stalled-gateway-") as temp, socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        model_port = reserve.getsockname()[1]
        results = {}
        for mode in ("status_headers", "proxy_error_body", "event_body"):
            scratch = Path(temp) / mode
            scratch.mkdir()
            results[mode] = exercise(root, scratch, model_port, checkout, mode)
    if args.require_failover and not all(row["full_event_history_matches"] for row in results.values()):
        raise SystemExit("The standby did not complete the original event history")
    write_json(args.output, {"client_wait_seconds": 3, "cases": results})


if __name__ == "__main__":
    main()
