"""Rehearse durable model recovery through the real HTTP and SSE service."""

import argparse
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Thread
import time

import httpx

from .assemble_development import write_json
from .model_outage_probe import RUN, service
from .ollama_local import DEFAULT_DIGEST, DEFAULT_MODEL
from .service_smoke import read_events
from .task_health import observe


QUESTION = f"For profiler trace {RUN}, give the recorded number of kernel events."


@contextmanager
def model_fixture(*, before_chat=None, select_all_candidates=False):
    state = {"mode": "empty", "calls": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, selected=("C1",)):
            state["calls"].append(self.path)
            mode = state["mode"]
            if self.path == "/api/chat" and before_chat is not None:
                before_chat()
            model = {"name": DEFAULT_MODEL, "digest": "0" * 64 if mode == "wrong_digest" else DEFAULT_DIGEST,
                     "details": {"format": "gguf", "quantization_level": "Q4_K_M"}}
            value = {
                "/api/ps": {"models": []},
                "/api/version": {"version": "automatic-retry-fixture"},
                "/api/tags": {"models": [] if mode == "empty" else [model]},
                "/api/show": {"capabilities": ["tools"]},
                "/api/chat": {"message": {"role": "assistant", "content": json.dumps(
                    {"status": "answered", "selected": selected}, separators=(",", ":"))},
                              "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1},
            }.get(self.path)
            payload = json.dumps(value).encode()
            try:
                self.send_response(502 if mode == "chat_error" and self.path == "/api/chat" else 200 if value else 404)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except ConnectionError:
                pass

        def do_GET(self):
            self.respond()

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if select_all_candidates and self.path == "/api/chat":
                for message in reversed(json.loads(raw)["messages"]):
                    content = message.get("content", "")
                    if content.startswith("Verified candidate claims.") and "Candidate data: " in content:
                        return self.respond(list(json.loads(content.split("Candidate data: ", 1)[1])))
            self.respond()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server.server_port, state
        finally:
            server.shutdown()
            worker.join()


def submit(client, name, *, budget=22, opt_in=True, evidence=False):
    spec = {"question": f"For trace {RUN}, report measured SM occupancy." if evidence else QUESTION,
            "required_sources": ["experiment"], "budget": {"total_seconds": budget, "model_retries": 0}}
    task = client.post("/v1/tasks", json={"request_id": name, "spec": spec}).raise_for_status().json()["task_id"]
    reply = client.post(f"/v1/tasks/{task}/resume", params={"retry_model": "true"} if opt_in else None)
    assert reply.raise_for_status().json()["scheduled"]
    return task


def saved(client, task):
    row = client.get(f"/v1/tasks/{task}").raise_for_status().json()
    return {"status": row["status"], "result": row["result"]}


def wait_for(client, task, kind, *, cursor=0, count=1):
    events = []
    deadline = time.monotonic() + 22
    while time.monotonic() < deadline:
        batch = read_events(client, task, cursor, wait_seconds=.2)
        if batch:
            ids = [row["id"] for row in batch]
            assert ids == sorted(set(ids)) and ids[0] > cursor
            cursor = ids[-1]
            events.extend(batch)
        if sum(row["kind"] == kind for row in events) >= count:
            return {**saved(client, task), "events": events, "cursor": cursor}
    raise AssertionError((kind, [row["kind"] for row in events]))


def retry_events(row):
    return [event["detail"] for event in row["events"] if event["kind"] == "model_retry_scheduled"]


def verify_success(first, final):
    assert final["status"] == final["result"]["stop_reason"] == "answered"
    trace = final["result"]["trace"]
    assert [step for step in trace if step["event"] == "tool"] == first["result"]["trace"]
    assert sum(step["event"] == "model" for step in trace) == 1
    resumes = [event["detail"] for event in final["events"] if event["kind"] == "resumed"]
    assert len(resumes) == 1 and resumes[0]["cached_tool_attempts"] == 1
    assert final["result"]["answer"]["claims"][0]["trace_metrics"] == [
        {"field": "kernel_events", "value": 639, "unit": "count"}]


def verify_limits(client, state):
    state["mode"] = "empty"
    exhausted_task = submit(client, "exhausted")
    waiting = wait_for(client, exhausted_task, "model_retry_scheduled", count=3)
    jobs_before_evidence = state["calls"].count("/api/chat")
    evidence = wait_for(client, submit(client, "evidence", opt_in=False, evidence=True), "finished")
    assert evidence["result"]["stop_reason"] == "insufficient_evidence"
    assert state["calls"].count("/api/chat") == jobs_before_evidence
    exhausted = wait_for(client, exhausted_task, "finished", cursor=waiting["cursor"])
    assert exhausted["result"]["stop_reason"] == "model_retry_exhausted"
    scheduled = retry_events(waiting)
    assert [event["attempt"] for event in scheduled] == [1, 2, 3]
    assert len({round(event["deadline"], 4) for event in scheduled}) == 1
    retry_next = next(e["id"] for e in exhausted["events"] if e["kind"] == "resumed")
    assert evidence["events"][-1]["id"] < retry_next and exhausted["result"]["tool_calls"] == 1
    exhausted["events"] = [*waiting["events"], *exhausted["events"]]

    cancelled_task = submit(client, "cancelled")
    parked = wait_for(client, cancelled_task, "model_retry_scheduled")
    cancelled = client.post(f"/v1/tasks/{cancelled_task}/cancel").raise_for_status().json()
    assert cancelled["status"] == "cancelled" and cancelled["result"]["trace"] == parked["result"]["trace"]
    cancelled = wait_for(client, cancelled_task, "finished", cursor=parked["cursor"])
    cancelled["events"] = [*parked["events"], *cancelled["events"]]
    short = wait_for(client, submit(client, "deadline", budget=2.4), "finished")
    assert short["status"] == "failed" and short["result"]["stop_reason"] == "time_budget_exhausted"
    assert short["result"]["tool_calls"] == 1 and retry_events(short)

    state["mode"] = "wrong_digest"
    rejected = wait_for(client, submit(client, "digest"), "worker_error")
    assert rejected["result"]["stop_reason"] == "model_version_conflict" and not retry_events(rejected)
    state["mode"] = "chat_error"
    previous = state["calls"].count("/api/chat")
    failed = wait_for(client, submit(client, "chat"), "finished")
    assert failed["result"]["stop_reason"] == "model_http_error" and not retry_events(failed)
    assert state["calls"].count("/api/chat") == previous + 1
    return {"scheduled_attempts": scheduled, "evidence_completed_before_retry": True, "exhausted": exhausted,
            "evidence": evidence, "cancelled": cancelled, "deadline": short,
            "wrong_digest": rejected, "failed_generation": failed}


def run(root, workdir, *, baseline=False):
    with TemporaryDirectory(prefix="profiler-model-retry-") as folder, model_fixture() as (upstream, state):
        temp = Path(folder)
        flag = temp / "model-fixture"
        flag.touch()
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=8, trust_env=False) as client:
            launch = (workdir, temp, client, port, flag, upstream, root, root / "evidence.sqlite", root / "corpus.sqlite")
            with service(*launch):
                token = client.post("/v1/sessions").raise_for_status().json()["token"]
                client.headers["Authorization"] = "Bearer " + token
                original = submit(client, "recover")
                first = wait_for(client, original, "worker_error" if baseline else "model_retry_scheduled")
                assert first["status"] == "queued" and first["result"]["stop_reason"] == "model_not_installed"
                if not baseline:
                    assert first["result"]["automatic_retry"]["attempt"] == 1
                    assert observe(temp / "tasks.sqlite")["automatic_model_retries_waiting"] == 1
                assert first["result"]["tool_calls"] == 1 and "/api/chat" not in state["calls"]
            state["mode"] = "ready"
            with service(*launch):
                if baseline:
                    time.sleep(2.5)
                    assert saved(client, original)["status"] == "queued" and "/api/chat" not in state["calls"]
                    client.post(f"/v1/tasks/{original}/resume").raise_for_status()
                final = wait_for(client, original, "finished", cursor=first["cursor"])
                verify_success(first, final)
                assert state["calls"].count("/api/chat") == 1
                controls = {} if baseline else verify_limits(client, state)
            return {"baseline": baseline, "model_fixture": True, "first_deferral": first, "recovered": final,
                    "required_manual_resume": baseline, "controls": controls, "health": observe(temp / "tasks.sqlite")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    report = run(args.root.resolve(strict=True), args.workdir, baseline=args.baseline)
    write_json(args.output, report)
    print(json.dumps({"manual_resume": report["required_manual_resume"], "controls": list(report["controls"])}))


if __name__ == "__main__":
    main()
