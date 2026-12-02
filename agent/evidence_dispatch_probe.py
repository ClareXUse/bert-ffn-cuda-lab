"""Run a mixed workload against a running service and a stalled loopback model fixture."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import threading
import time

import httpx

from .assemble_development import write_json
from .model_outage_probe import RUN, service
from .ollama_local import DEFAULT_DIGEST, DEFAULT_MODEL
from .service_smoke import read_events


MODEL_ORDER = ("stalled", "model-first", "model-second")
EVIDENCE = ("evidence-sm", "evidence-p95", "evidence-cross")
QUEUE = (MODEL_ORDER[1], EVIDENCE[0], MODEL_ORDER[2], EVIDENCE[1], EVIDENCE[2])
TERMINAL = {"answered", "insufficient_evidence", "failed", "cancelled"}


@contextmanager
def slow_model():
    entered, release = threading.Event(), threading.Event()
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data, status=200):
            raw = json.dumps(data).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except ConnectionError:
                pass  # Expected after the stalled request exceeds the adapter's deadline.

        def do_GET(self):
            body = {
                "/api/ps": {"models": []},
                "/api/version": {"version": "p29-latency-fixture/1"},
                "/api/tags": {"models": [{"name": DEFAULT_MODEL, "digest": DEFAULT_DIGEST,
                                          "details": {"format": "gguf", "quantization_level": "Q4_K_M"}}]},
            }.get(self.path)
            self.reply(body, 200 if body else 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("model") != DEFAULT_MODEL:
                return self.reply({}, 400)
            if self.path == "/api/show":
                return self.reply({"capabilities": ["tools"]})
            if self.path != "/api/chat" or body["tools"]:
                return self.reply({}, 400)
            question = body["messages"][1]["content"]
            key = next((name for name in MODEL_ORDER if question.endswith(f"Probe {name}.")), None)
            if not key:
                return self.reply({}, 400)
            calls.append(key)
            if key == "stalled":
                entered.set()
                release.wait(8)
            self.reply({"message": {"role": "assistant", "content": '{"status":"answered","selected":["C1"]}'},
                        "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server.server_port, entered, release, calls
        finally:
            release.set()
            server.shutdown()
            worker.join()


def specification():
    cross = next(row for row in json.loads(Path("agent/eval/expanded-questions.json").read_bytes())
                 if row["id"] == "encoder-cross-protocol-comparison")
    rows = {key: {"question": f"For profiler trace {RUN}, record the kernel event count. Probe {key}.",
                  "required_sources": ["experiment"], "budget": {"total_seconds": 35, "model_timeout": 6}}
            for key in MODEL_ORDER}
    rows.update({
        "evidence-sm": {"question": f"For profiler trace {RUN}, report the measured SM occupancy."},
        "evidence-p95": {"question": f"For profiler trace {RUN}, report the end-to-end P95 latency."},
        "evidence-cross": {"question": cross["question"], "required_sources": cross["required_sources"]},
    })
    return rows


def finish(client, tasks):
    records = {}
    deadline = time.monotonic() + 27
    for name, task_id in tasks.items():
        while time.monotonic() < deadline:
            result = client.get(f"/v1/tasks/{task_id}").raise_for_status().json()
            if result["status"] in TERMINAL:
                break
            time.sleep(.2)
        else:
            raise RuntimeError(f"Task {name} did not finish")
        records[name] = {"status": result["status"], "result": result["result"],
                         "events": read_events(client, task_id, wait_seconds=.5)}
    return records


def event(row, kind):
    return next(item for item in row["events"] if item["kind"] == kind)


def verify(records, calls, separate):
    assert tuple(calls) == MODEL_ORDER
    stalled = records["stalled"]
    assert (stalled["status"], stalled["result"]["stop_reason"]) == ("failed", "model_timeout")
    assert all(records[model]["status"] == "answered" for model in MODEL_ORDER[1:])
    for model in MODEL_ORDER[1:]:
        claim = records[model]["result"]["answer"]["claims"][0]
        assert claim["trace_metrics"][0] == {"field": "kernel_events", "unit": "count", "value": 639}
    submitted = [event(records[name], "dispatch_requested")["id"] for name in QUEUE]
    assert submitted == sorted(submitted)
    model_start = [event(records[name], "started")["id"] for name in MODEL_ORDER]
    assert model_start == sorted(model_start)
    assert all(event(records[before], "finished")["id"] < event(records[after], "started")["id"]
               for before, after in zip(MODEL_ORDER, MODEL_ORDER[1:]))
    proof = {"evidence-sm": "sm_occupancy", "evidence-p95": "end_to_end_latency"}
    early, duration = 0, {}
    for name in EVIDENCE:
        row = records[name]
        assert row["status"] == "insufficient_evidence" and row["result"]["answer"]["status"] == "insufficient_evidence"
        assert not any(step["event"] in {"model", "model_error"} for step in row["result"]["trace"])
        details = row["result"]["answer"]["refusal_evidence"]
        if name in proof:
            assert details["run_id"] == RUN and details["missing_metrics"] == [proof[name]]
        else:
            assert details["tool"] == "compare_runs" and details["code"] == "config_conflict"
        early += event(row, "finished")["id"] < event(stalled, "finished")["id"]
        duration[name] = round((event(row, "finished")["at"] - event(row, "dispatch_requested")["at"]) * 1000, 3)
    assert early == (len(EVIDENCE) if separate else 0), early
    return {"evidence_finished_before_timeout": early, "evidence_latency_ms": duration,
            "model_order": list(calls), "model_worker_overlap": False}


def rehearse(args):
    with TemporaryDirectory(prefix="profiler-mixed-timeout-") as folder, slow_model() as fixture:
        temp = Path(folder)
        fixture_port, entered, release, calls = fixture
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        redirect = temp / "model-fixture"
        redirect.touch()
        options = ("--separate-evidence-worker",) if args.separate else ()
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
            with service(args.workdir, temp, client, port, redirect, fixture_port,
                         args.root, args.db, args.corpus, options=options):
                owner = client.post("/v1/sessions").raise_for_status().json()["token"]
                foreign = client.post("/v1/sessions").raise_for_status().json()["token"]
                client.headers["Authorization"] = "Bearer " + owner
                tasks = {key: client.post("/v1/tasks", json={"request_id": key, "spec": spec})
                         .raise_for_status().json()["task_id"] for key, spec in specification().items()}
                boundaries = [client.get(f"/v1/tasks/{task}", headers={"Authorization": "Bearer " + foreign}).status_code
                              for task in tasks.values()]
                assert boundaries == [404] * len(tasks)
                client.post(f"/v1/tasks/{tasks['stalled']}/resume").raise_for_status()
                assert entered.wait(10), "The fixture did not receive the stalled chat"
                for name in QUEUE:
                    assert client.post(f"/v1/tasks/{tasks[name]}/resume").raise_for_status().json()["scheduled"]
                records = finish(client, tasks)
                release.set()
    summary = verify(records, calls, args.separate)
    sources = ("runtime.py", "service.py", "tasks.py", "task_store.py", "ollama_local.py")
    return {"separate_evidence_worker": args.separate, "fixture": "loopback_chat_timeout_6s",
            "submitted_order": ["stalled", *QUEUE], "calls": calls, "tasks": records, "cross_session": boundaries,
            "source_sha256": {name: sha256((args.workdir / "agent" / name).read_bytes()
                                          .replace(b"\r\n", b"\n")).hexdigest() for name in sources},
            "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workdir", "root", "db", "corpus", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--separate", action="store_true")
    args = parser.parse_args()
    for name in ("workdir", "root", "db", "corpus"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    result = rehearse(args)
    write_json(args.output, result)
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
