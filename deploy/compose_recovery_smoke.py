"""Exercise the real Compose network and task volume with an isolated model outage."""

import argparse
from contextlib import closing, contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from agent.ollama_local import DEFAULT_DIGEST, DEFAULT_MODEL, DEFAULT_PORT


DEPLOY = ("docker", "compose", "-f", "deploy/compose.yaml")
PGVECTOR = (*DEPLOY, "-f", "deploy/compose.pgvector.yaml")
COHORT = "3090-round02-20261201-01"
DIRECTORY = "046-encoder-b1-s512-profile-w100-p0"
RUN = f"{COHORT}/{DIRECTORY}"
COUNT = 639
REPORT = Path("reports/round02/3090-validation")
REPORT_COMMIT = "3d949c5a4afcff12a49509d8ad3c3444a198335e"
HTTP = build_opener(ProxyHandler({}))
API = "http://127.0.0.1:8765"
MODEL_PORT = int(os.environ.get("PROFILER_MODEL_PORT", str(DEFAULT_PORT)))
MODEL = f"http://127.0.0.1:{MODEL_PORT}"
OLD_DEPENDENCY = """services:
  model:
    entrypoint: ["/bin/sleep", "600"]
    command: []
    healthcheck:
      test: ["CMD-SHELL", "exit 1"]
      interval: 1s
      timeout: 1s
      retries: 1
  profiler:
    depends_on:
      model:
        condition: service_healthy
"""
DATABASE_DEPENDENCY = """services:
  database:
    healthcheck:
      test: ["CMD-SHELL", "exit 1"]
      interval: 1s
      timeout: 1s
      retries: 1
  profiler:
    depends_on:
      database:
        condition: service_healthy
"""


def prepare(root):
    # Keep the CI fixture small and use the same hash-checked evidence as the normal tool.
    published = {row["file"]: row for row in json.loads((REPORT / "artifact-manifest.json").read_bytes())}
    artifacts = {}
    for name in ("gaps.json", "kernels.json", "metadata.json"):
        member = f"{DIRECTORY}/{name}"
        raw = (REPORT / member).read_bytes()
        pin = published[member]
        assert (len(raw), sha256(raw).hexdigest()) == (pin["bytes"], pin["sha256"])
        dest = root / REPORT / member
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        artifacts[name] = {"id": f"{RUN}/{name}", "file": (REPORT / member).as_posix(),
                           "sha256": pin["sha256"], "bytes": pin["bytes"],
                           "url": f"https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/{REPORT_COMMIT}/"
                                  + (REPORT / member).as_posix()}
    with closing(sqlite3.connect(root / "evidence.sqlite")) as db, db:
        for table in ("runs", "artifacts"):
            db.execute(f"CREATE TABLE {table}(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        row = {"id": RUN, "cohort": COHORT, "case": "encoder-b1-s512", "mode": "profile", "warmup": 100,
               "repetition": 0, "protocol": "round02-legacy", "files": {key: val["id"] for key, val in artifacts.items()}}
        db.execute("INSERT INTO runs VALUES (?, ?)", (RUN, json.dumps(row)))
        db.executemany("INSERT INTO artifacts VALUES (?, ?)",
                       [(entry["id"], json.dumps(entry)) for entry in artifacts.values()])
    with closing(sqlite3.connect(root / "corpus.sqlite")) as db, db:
        db.execute("CREATE TABLE documents(id TEXT PRIMARY KEY, source TEXT, metadata TEXT, active INTEGER)")
        db.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY, document TEXT, anchor TEXT, section TEXT, body TEXT)")
    return {name: entry["sha256"] for name, entry in artifacts.items()}


def command(*argv, check=True, env=None):
    result = subprocess.run(argv, check=False, capture_output=True, text=True, timeout=240, env=env)
    if result.returncode and check:
        raise RuntimeError(f"{' '.join(argv)} failed: {result.stdout.strip()} {result.stderr.strip()}")
    return result


def state(compose, service, *, optional=False):
    cid = command(*compose, "ps", "--all", "--quiet", service).stdout.strip()
    if not cid and optional:
        return {}
    assert len(cid.splitlines()) == 1, f"Expected one {service} container"
    return json.loads(command("docker", "inspect", cid).stdout)[0]["State"]


def http(url, token=None, body=None, *, post=False, expected=200, parse=True):
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None if body is None else json.dumps(body).encode()
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method="POST" if post or body is not None else "GET")
    try:
        response = HTTP.open(request, timeout=5)
    except HTTPError as exc:
        response = exc
    with response:
        assert response.status == expected, f"{request.method} {request.selector} returned {response.status}, wanted {expected}"
        return json.loads(response.read()) if parse else response.read().decode()


def require_down(endpoint):
    try:
        http(endpoint)
    except URLError as exc:
        assert isinstance(exc.reason, ConnectionRefusedError), str(exc.reason)
    else:
        raise RuntimeError(f"{endpoint} unexpectedly reachable")


def model_readiness(expected, code=None):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        try:
            result = http(API + "/ready/model", expected=expected)
        except AssertionError:
            time.sleep(.15)
            continue
        if result["checks"]["model"].get("code") == code:
            return result
        time.sleep(.15)
    raise RuntimeError(f"Model readiness did not reach {expected}/{code}")


def create(owner, request_id, question, **spec):
    task = http(f"{API}/v1/tasks", owner, {"request_id": request_id, "spec": {"question": question, **spec}},
                expected=201)
    return f"{API}/v1/tasks/{task['task_id']}"


def resume(task, owner, status, reason):
    assert http(task + "/resume", owner, post=True, expected=202)["scheduled"]
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        row = http(task, owner)
        result = row["result"]
        if row["status"] == status and result and result["stop_reason"] == reason:
            return result
        time.sleep(.15)
    raise RuntimeError(f"Task did not reach {status}/{reason}, last status was {row['status']}")


def events(task, owner):
    response = http(task + "/events?wait_seconds=.3", owner, parse=False)
    rows = [json.loads(line.removeprefix("data: ")) for line in response.splitlines() if line.startswith("data: ")]
    ids = [row["id"] for row in rows]
    assert ids == sorted(set(ids)) and rows[0]["kind"] == "created"
    return [{key: row[key] for key in ("kind", "detail")} for row in rows]


def selection_response():
    return {"message": {"role": "assistant", "content": '{"status":"answered","selected":["C1"]}'},
            "prompt_eval_count": 1, "eval_count": 1, "done_reason": "stop"}


@contextmanager
def protocol_fixture(chat=None):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.reply({
                "/api/ps": {"models": []},
                "/api/version": {"version": "compose-protocol-fixture/1"},
                "/api/tags": {"models": [{"name": DEFAULT_MODEL, "digest": DEFAULT_DIGEST,
                                          "details": {"format": "gguf", "quantization_level": "Q4_K_M"}}]},
            }.get(self.path))

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if payload.get("model") != DEFAULT_MODEL:
                return self.reply(None)
            if self.path == "/api/show":
                return self.reply({"capabilities": ["tools"]})
            if (self.path == "/api/chat" and payload["tools"] == []
                and "Verified candidate claims." in payload["messages"][-1]["content"]):
                return self.reply(*(chat(payload) if chat else (selection_response(), 200)))
            self.reply(None)

        def reply(self, value, status=200):
            calls.append(self.path)
            if value is None:
                self.send_error(400)
                return
            raw = json.dumps(value).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except ConnectionError:
                pass

    with ThreadingHTTPServer(("127.0.0.1", MODEL_PORT), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield calls
        finally:
            server.shutdown()
            worker.join()


def verify(workdir, hashes):
    assert os.environ["COMPOSE_PROJECT_NAME"].startswith("profiler-ci-")
    assert not command(*DEPLOY, "ps", "--all", "--quiet").stdout.strip(), "Choose a fresh CI project name"
    require_down(API + "/health")
    require_down(MODEL + "/api/version")
    evidence_env = {key: value for key, value in os.environ.items() if key != "PROFILER_PG_PASSWORD_FILE"}
    services = command(*DEPLOY, "config", "--services", env=evidence_env).stdout.splitlines()
    assert set(services) == {"profiler", "model"}
    db_control = workdir / "database-control.yaml"
    db_control.write_text(DATABASE_DEPENDENCY, encoding="utf-8")
    blocked_stack = (*PGVECTOR, "-f", str(db_control))
    blocked = command(*blocked_stack, "up", "--build", "--wait", "--wait-timeout", "60", "profiler", check=False)
    db_health = state(blocked_stack, "database")["Health"]["Status"]
    db_control_started = state(blocked_stack, "profiler", optional=True).get("Running", False)
    assert blocked.returncode != 0 and db_health == "unhealthy" and not db_control_started, blocked.stderr
    require_down(API + "/health")
    command(*blocked_stack, "stop", "database")
    print("Control blocked the profiler on the unhealthy database.", flush=True)

    control = workdir / "control.yaml"
    control.write_text(OLD_DEPENDENCY, encoding="utf-8")
    replay = (*DEPLOY, "-f", str(control))
    before = command(*replay, "up", "--build", "--wait", "--wait-timeout", "60", "profiler", check=False)
    model_error = state(replay, "model")["Health"]["Status"]
    profiler_started = state(replay, "profiler", optional=True).get("Running", False)
    assert before.returncode != 0 and model_error == "unhealthy" and not profiler_started, before.stderr
    require_down(API + "/health")
    print("Control blocked the profiler on the unhealthy model.", flush=True)

    command(*DEPLOY, "up", "--wait", "--wait-timeout", "60", "profiler", env=evidence_env)
    started = state(DEPLOY, "profiler")["StartedAt"]
    assert state(DEPLOY, "model")["Health"]["Status"] == "unhealthy"
    assert not state(PGVECTOR, "database")["Running"]
    require_down(MODEL + "/api/version")
    assert http(API + "/health") == {"status": "ok"}
    ready = http(API + "/ready")
    assert ready["status"] == "ready"
    assert ready["checks"] == dict.fromkeys(("evidence_index", "corpus_index", "task_store"), {"status": "ready"})
    disconnected = model_readiness(503, "model_unavailable")
    http(API + "/mcp/", expected=401, parse=False)
    owner = http(API + "/v1/sessions", post=True, expected=201)["token"]
    other = http(API + "/v1/sessions", post=True, expected=201)["token"]
    tool = http(API + "/v1/tools/summarize_trace", owner, {"run_id": RUN})
    assert tool["status"] == "ok" and tool["data"]["kernel_events"] == COUNT
    assert {item["sha256"] for item in tool["sources"]} == set(hashes.values())

    missing = create(owner, "missing", f"For registered profiler trace {RUN}, report the measured SM occupancy.")
    generated = create(owner, "generation", f"For profiler trace {RUN}, give the recorded number of kernel events.",
                       required_sources=["experiment"])
    http(generated, other, expected=404, parse=False)
    refusal = resume(missing, owner, "insufficient_evidence", "insufficient_evidence")
    proof = refusal["answer"]["refusal_evidence"]
    assert proof["missing_metrics"] == ["sm_occupancy"] and proof["run_id"] == RUN
    assert proof["original_trace_sha256"] == tool["data"]["original_trace_sha256"]
    assert not any(row["event"] in {"model", "model_error"} for row in refusal["trace"])
    unavailable = resume(generated, owner, "queued", "model_unavailable")
    assert unavailable["retryable"] and unavailable["tool_calls"] == 1
    print("Cold-start profiler served evidence and persisted a model deferral.", flush=True)

    command(*PGVECTOR, "up", "--wait", "--wait-timeout", "60", "database")
    assert state(PGVECTOR, "database")["Health"]["Status"] == "healthy"
    db = command(*PGVECTOR, "exec", "-T", "database", "psql", "-X", "-U", "profiler", "-d", "profiler",
                 "-Atqc", "select extversion from pg_extension where extname = 'vector'").stdout.strip()
    vector_result = command(*PGVECTOR, "exec", "-T", "database", "psql", "-X", "-U", "profiler", "-d", "profiler",
                            "-Atqc", "select '[1,0,0]'::vector <=> '[1,0,0]'::vector").stdout.strip()
    assert db == "0.8.7" and vector_result == "0"
    command(*PGVECTOR, "stop", "database")
    assert not state(PGVECTOR, "database")["Running"]
    assert state(DEPLOY, "profiler")["StartedAt"] == started
    assert http(API + "/ready") == ready
    assert http(API + "/v1/tools/summarize_trace", owner, {"run_id": RUN}) == tool
    assert http(missing, owner)["result"] == refusal
    print("Starting and stopping pgvector preserved evidence and the original profiler task.", flush=True)

    command(*DEPLOY, "up", "--wait", "--wait-timeout", "60", "model")
    assert state(DEPLOY, "model")["Health"]["Status"] == "healthy"
    installed = http(MODEL + "/api/version")["version"]
    assert installed == "0.23.0" and http(MODEL + "/api/tags")["models"] == []
    empty_readiness = model_readiness(503, "model_not_installed")
    empty = resume(generated, owner, "queued", "model_not_installed")
    assert empty["retryable"] and empty["trace"] == unavailable["trace"]
    command(*DEPLOY, "stop", "model")
    require_down(MODEL + "/api/version")
    with protocol_fixture() as calls:
        ready_model = model_readiness(200)
        model_routes = calls[:]
        assert model_routes == ["/api/ps", "/api/version", "/api/tags", "/api/show"]
        calls.clear()
        recovered = resume(generated, owner, "answered", "answered")
        assert calls == ["/api/ps", "/api/version", "/api/tags", "/api/show", "/api/chat"]
    assert state(DEPLOY, "profiler")["StartedAt"] == started
    trace = [row for row in recovered["trace"] if row["event"] == "tool"]
    assert trace == unavailable["trace"]
    metric = recovered["answer"]["claims"][0]["trace_metrics"][0]
    assert metric == {"field": "kernel_events", "unit": "count", "value": COUNT}
    history = events(generated, owner)
    assert [row["detail"]["code"] for row in history if row["kind"] == "worker_error"] == [
        "model_unavailable", "model_not_installed"]
    assert [row["detail"]["cached_tool_attempts"] for row in history if row["kind"] == "resumed"] == [1, 1]
    assert sum(row["kind"] == "tool" for row in history) == 1 and history[-1]["kind"] == "finished"
    print("Ollama and protocol-fixture stages verified on the unchanged profiler container.", flush=True)
    return {"compose_version": command("docker", "compose", "version", "--short").stdout.strip(), "model_port": MODEL_PORT,
            "control": {"returncode": before.returncode, "model_health": model_error, "profiler_started": profiler_started},
            "database_dependency": {"control": {"returncode": blocked.returncode, "database_health": db_health,
                                                 "profiler_started": db_control_started},
                                    "base_services": sorted(services), "cold_start_with_database_stopped": True,
                                    "cold_start_without_database_secret": True, "pgvector_version": db,
                                    "pgvector_cosine_self_distance": float(vector_result),
                                    "after_database_stop": {"ready": ready, "task_preserved": True, "trace_match": True,
                                                            "profiler_restarted": False}},
            "cold_start": {"profiler_health": "ok", "model_health": "unhealthy",
                           "mcp_unauthenticated": 401, "cross_session": 404, "direct_trace": tool, "refusal": refusal},
            "readiness": {"evidence_only": ready, "model_unreachable": disconnected, "real_empty_ollama": empty_readiness,
                          "protocol_fixture": ready_model, "fixture_routes": model_routes},
            "model_task": {"unreachable": unavailable, "real_empty_ollama": empty,
                           "ollama_version": installed, "protocol_fixture": recovered, "fixture_routes": calls,
                           "profiler_restarted": False, "events": history}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(os.environ["PROFILER_EVIDENCE_DIR"])
    output = args.workdir / "recovery-receipts.json"
    hashes = prepare(root)
    summary = verify(args.workdir, hashes)
    with output.open("x", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    main()
