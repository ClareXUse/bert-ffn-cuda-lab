"""Exercise HTTP gateway failures while the durable CLI follows a real task."""

import argparse
from contextlib import closing, contextmanager, suppress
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
from urllib.parse import urlsplit

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.model_outage_probe import RUN, service
from agent.observability import replay
from agent.service_smoke import read_events
from agent.task_affinity import TASK_STORE_HEADER


SECOND = RUN.split("/", 1)[0] + "/048-encoder-b8-s32-profile-w100-p0"
QUESTION = f"For traces {RUN} and {SECOND}, report only the kernel event count for each."
RETRY_AFTER = 8


@contextmanager
def endpoint(root, scratch, model_port, *, gateway=False):
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    options = ["--model-port", str(model_port)]
    if gateway:
        options.append("--gateway-only")
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=6, trust_env=False) as client, service(
        REPO, scratch, client, port, None, model_port, root, root / "evidence.sqlite", root / "corpus.sqlite",
        options=options,
    ):
        yield client


@contextmanager
def proxy(upstream):
    faults = {}
    intercepted = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def forward(self):
            path = urlsplit(self.path).path
            if path in faults:
                status = faults[path]
                intercepted.append((path, status))
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Retry-After", str(RETRY_AFTER))
                self.end_headers()
                self.wfile.write(b"<p>Upstream temporarily unavailable</p>")
                return

            headers = {key: value for key, value in self.headers.items()
                       if key.lower() in {"authorization", "content-type", "last-event-id", TASK_STORE_HEADER}}
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            target = path + "?wait_seconds=.1" if path.endswith("/events") else self.path
            reply = upstream.request(self.command, target, headers=headers, content=body)
            self.send_response(reply.status_code)
            for key in ("content-type", "retry-after"):
                if key in reply.headers:
                    self.send_header(key, reply.headers[key])
            self.end_headers()
            with suppress(ConnectionError):
                self.wfile.write(reply.content)

        do_GET = do_POST = forward

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, faults, intercepted
        finally:
            server.shutdown()
            thread.join(timeout=3)


def follow(primary_port, standby, journal, token, checkout, *, spec=None):
    command = [sys.executable, "-m", "agent.task_client", "--port", str(primary_port), "--fallback-port",
               str(standby.base_url.port), "--journal", str(journal), "--wait-seconds", "3"]
    if spec:
        command += ["--spec", str(spec)]
    output = subprocess.run(command, cwd=checkout, env={**os.environ, "PROFILER_SESSION_TOKEN": token},
                            capture_output=True, text=True, encoding="utf-8", timeout=12)
    assert output.returncode in (0, 3), (output.returncode, output.stderr)
    return output.returncode, json.loads(output.stdout)


def local_events(journal):
    with closing(sqlite3.connect(journal)) as db:
        return [json.loads(row[0]) for row in db.execute("SELECT payload FROM events ORDER BY id")]


def exercise(root, scratch, model_port, checkout, *, suffix, gateway_status):
    with endpoint(root, scratch, model_port, gateway=True) as primary, endpoint(
        root, scratch, model_port, gateway=True,
    ) as standby, proxy(primary) as (primary_port, faults, intercepted):
        token = primary.post("/v1/sessions").raise_for_status().json()["token"]
        standby.headers["Authorization"] = f"Bearer {token}"
        journal, spec = scratch / "follow.sqlite", scratch / "spec.json"
        write_json(spec, {"question": QUESTION, "required_sources": ["experiment"]})
        code, pending = follow(primary_port, standby, journal, token, checkout, spec=spec)
        prefix = local_events(journal)
        assert code == 3 and pending["pending"] and pending["cursor"] == prefix[-1]["id"]
        assert [row["kind"] for row in prefix] == ["created", "dispatch_requested"]

        task_id = pending["task_id"]
        path = f"/v1/tasks/{task_id}"
        with endpoint(root, scratch, model_port):
            server_events = read_events(standby, task_id, wait_seconds=5)
            assert server_events[-1]["kind"] == "finished", server_events
            status = standby.get(path).raise_for_status().json()
            assert status["status"] == "answered"
            replay(status["result"], require_references=True)
            faults[path + suffix] = gateway_status
            code, recovered = follow(primary_port, standby, journal, token, checkout)
        assert intercepted == [(path + suffix, gateway_status)]
        assert primary.get("/health").is_success
        observed = local_events(journal)
        if code == 0:
            assert recovered == {"task": status, "cursor": server_events[-1]["id"]}
            assert observed == server_events
        else:
            assert recovered == pending and observed == prefix
        assert sum(row["kind"] == "dispatch_requested" for row in server_events) == 1
        generations = sum(row["event"] == "model" for row in status["result"]["trace"])
        assert generations == 0
        with closing(sqlite3.connect(scratch / "tasks.sqlite")) as db:
            assert db.execute("SELECT id FROM tasks").fetchall() == [(task_id,)]
        return {"primary_gateway_status": gateway_status, "primary_retry_after_seconds": RETRY_AFTER,
                "saved_prefix_events": len(prefix), "client_exit_code": code, "client_events": len(observed),
                "server_events": len(server_events), "full_event_history_matches": observed == server_events,
                "task_count": 1, "dispatches": 1, "new_model_generations": generations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, default=REPO, help="Checkout used by the CLI under test.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-failover", action="store_true")
    args = parser.parse_args()

    root, checkout = args.root.resolve(strict=True), args.checkout.resolve(strict=True)
    with TemporaryDirectory(prefix="profiler-gateway-http-") as temp, socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        model_port = reserve.getsockname()[1]
        results = {}
        for mode, suffix, status in (("task_status", "", 503), ("event_stream", "/events", 502)):
            scratch = Path(temp) / mode
            scratch.mkdir()
            results[mode] = exercise(root, scratch, model_port, checkout, suffix=suffix, gateway_status=status)
    if args.require_failover and not all(row["full_event_history_matches"] for row in results.values()):
        raise SystemExit("The fallback gateways did not deliver the full terminal event histories")
    write_json(args.output, results)


if __name__ == "__main__":
    main()
