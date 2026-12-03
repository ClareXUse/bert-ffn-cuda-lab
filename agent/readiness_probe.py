"""Check the loopback readiness routes without generating model output."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time

import httpx

from .assemble_development import write_json
from .evaluation_snapshot import encode
from .model_outage_probe import service
from .ollama_local import DEFAULT_DIGEST, DEFAULT_MODEL
from .readiness import CACHE_SECONDS, MODEL_CHECK_SECONDS
from .request_health import summarize
from .service_smoke import COMPARE


MODEL_ROUTES = ["/api/ps", "/api/version", "/api/tags", "/api/show"]


@contextmanager
def model_fixture():
    state = {"mode": "empty", "calls": []}
    entered = Event()
    release = Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self):
            mode = state["mode"]
            state["calls"].append(self.path)
            if mode == "timeout" and self.path == "/api/ps":
                entered.set()
                release.wait(3)
            model = {"name": DEFAULT_MODEL, "digest": "0" * 64 if mode == "mismatch" else DEFAULT_DIGEST,
                     "details": {"format": "gguf", "quantization_level": "Q4_K_M"}}
            reply = {
                "/api/ps": {"models": [{"name": "other:fixture"}] if mode == "busy" else []},
                "/api/version": {"version": "readiness-fixture"},
                "/api/tags": {"models": [] if mode == "empty" else [model]},
                "/api/show": {"capabilities": ["tools"]},
            }.get(self.path)
            raw = json.dumps(reply).encode()
            try:
                self.send_response(200 if reply is not None else 404)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except ConnectionError:
                pass

        def do_GET(self):
            self.respond()

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.respond()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler, bind_and_activate=False) as server:
        server.server_bind()
        worker = Thread(target=server.serve_forever, daemon=True)

        def start():
            server.server_activate()
            worker.start()

        try:
            yield server.server_port, start, state, entered, release
        finally:
            release.set()
            if worker.ident is not None:
                server.shutdown()
                worker.join()


def probe(client, path, expected):
    started = time.perf_counter()
    reply = client.get(path)
    assert reply.status_code == expected, (path, reply.status_code, expected)
    if not reply.is_error or expected == 503:
        assert reply.headers.get("cache-control") == "no-store"
    if expected == 503:
        assert reply.headers.get("retry-after") == "1"
    return {"http_status": reply.status_code, "body": reply.json(),
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3)}


def verify_fixture(client, db, corpus, original, fixture):
    _, start, state, entered, release = fixture
    results = {"evidence_model_down": probe(client, "/ready", 200),
               "model_down": probe(client, "/ready/model", 503)}
    down = results["model_down"]["body"]["checks"]["model"]
    assert down["status"] == "unavailable" and down["code"] in {"model_unavailable", "model_timeout"}
    start()
    for mode, code in (("empty", "model_not_installed"), ("mismatch", "model_version_conflict"), ("busy", "model_busy")):
        state["mode"] = mode
        time.sleep(CACHE_SECONDS + .05)
        results[mode] = probe(client, "/ready/model", 503)
        assert results[mode]["body"]["checks"]["model"] == {"status": "unavailable", "code": code}
        assert all(row["status"] == "ready" for name, row in results[mode]["body"]["checks"].items() if name != "model")
    state["mode"] = "timeout"
    time.sleep(CACHE_SECONDS + .05)
    with ThreadPoolExecutor(1) as pool:
        wait = pool.submit(probe, client, "/ready/model", 503)
        assert entered.wait(3)
        assert client.get("/health").json() == {"status": "ok"} and not wait.done()
        results["timeout"] = wait.result(timeout=MODEL_CHECK_SECONDS + 4)
        release.set()
    assert results["timeout"]["body"]["checks"]["model"] == {"status": "unavailable", "code": "model_timeout"}
    assert results["timeout"]["elapsed_ms"] < (MODEL_CHECK_SECONDS + 2) * 1000

    state["mode"] = "ready"
    time.sleep(CACHE_SECONDS + .05)
    state["calls"].clear()
    with ThreadPoolExecutor(8) as pool:
        bursts = list(pool.map(lambda _: probe(client, "/ready/model", 200), range(8)))
    assert all(row["body"] == bursts[0]["body"] for row in bursts) and state["calls"] == MODEL_ROUTES
    results["burst"] = {"responses": len(bursts), "response_statuses": [row["http_status"] for row in bursts],
                        "upstream_metadata_requests": state["calls"][:],
                        "body": bursts[0]["body"]}
    upstream_count = len(state["calls"])
    corpus.unlink()
    time.sleep(CACHE_SECONDS + .05)
    results["missing_corpus"] = probe(client, "/ready", 503)
    assert not corpus.exists() and results["missing_corpus"]["body"]["checks"]["corpus_index"]["code"] == "file_missing"
    corpus.write_bytes(b"invalid SQLite fixture")
    time.sleep(CACHE_SECONDS + .05)
    results["unreadable_corpus"] = probe(client, "/ready", 503)
    assert results["unreadable_corpus"]["body"]["checks"]["corpus_index"]["code"] == "sqlite_unreadable"
    corpus.write_bytes(original)
    time.sleep(CACHE_SECONDS + .05)
    results["restored_corpus"] = probe(client, "/ready", 200)
    saved_db = db.with_suffix(".saved")
    db.rename(saved_db)
    time.sleep(CACHE_SECONDS + .05)
    results["missing_evidence"] = probe(client, "/ready", 503)
    assert not db.exists() and results["missing_evidence"]["body"]["checks"]["evidence_index"]["code"] == "file_missing"
    saved_db.rename(db)
    time.sleep(CACHE_SECONDS + .05)
    results["restored_evidence"] = probe(client, "/ready", 200)
    assert len(state["calls"]) == upstream_count and client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready", headers={"Origin": "http://untrusted.invalid"}).status_code == 403
    return results


def run(root, workdir, *, baseline=False, live_model=False):
    with TemporaryDirectory(prefix="profiler-readiness-") as folder, model_fixture() as fixture:
        temp = Path(folder)
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        flag = temp / "isolated-model"
        if not live_model:
            flag.touch()
        corpus = temp / "corpus.sqlite"
        original = (root / "corpus.sqlite").read_bytes()
        corpus.write_bytes(original)
        db = temp / "evidence.sqlite"
        db.write_bytes((root / "evidence.sqlite").read_bytes())
        spans = temp / "spans.jsonl"
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False) as client, service(
                workdir, temp, client, port, flag, fixture[0], root, db, corpus,
                options=("--telemetry-file", str(spans)),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            comparison = client.post("/v1/tools/compare_runs", json=COMPARE, headers={"Authorization": "Bearer " + token})
            assert comparison.raise_for_status().json()["status"] == "ok"
            digest = sha256(comparison.content).hexdigest()
            semantically = sha256(encode(comparison.json())).hexdigest()
            if baseline:
                results = {path: probe(client, path, 404) for path in ("/ready", "/ready/model")}
                corpus.unlink()
                health = client.get("/health")
                assert health.status_code == 200 and health.json() == {"status": "ok"}
                results["health_with_missing_corpus"] = {"http_status": health.status_code, "body": health.json()}
            elif live_model:
                results = {"evidence": probe(client, "/ready", 200), "model": probe(client, "/ready/model", 200)}
            else:
                results = verify_fixture(client, db, corpus, original, fixture)
        routes = summarize(spans)["routes"]
        readiness_failures = {path: routes.get(path, {}).get("failure_codes", {}) for path in ("/ready", "/ready/model")}
        if not (baseline or live_model):
            assert readiness_failures == {"/ready": {"dependency_unavailable": 3, "forbidden_origin": 1},
                                          "/ready/model": {"dependency_unavailable": 5}}
        return {"baseline": baseline, "actual_model_metadata": live_model, "model_generation": False,
                "direct_comparison_response_sha256": digest, "readiness": results,
                "comparison_receipt_sha256": semantically,
                "readiness_failure_codes_by_route": readiness_failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--live-model", action="store_true")
    args = parser.parse_args()
    results = run(args.root.resolve(strict=True), args.workdir, baseline=args.baseline, live_model=args.live_model)
    write_json(args.output, results)
    print(json.dumps({"checks": list(results["readiness"]), "baseline": args.baseline, "actual_model_metadata": args.live_model}))


if __name__ == "__main__":
    main()
