"""Compare citation repair on frozen model replies and registered tool receipts."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Thread

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.demo import make_request
from agent.model_outage_probe import service
from agent.observability import ReplayError, replay
from agent.ollama_local import DEFAULT_DIGEST, DEFAULT_MODEL
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_answer
from agent.runtime import Budget, ToolTransport, run
from agent.runtime_tools import failure

FROZEN = REPO / "agent/p132-evidence/live-model-expanded.json"
CPU_FACT = "profiler_activity_selection"
SHAPES_FACT = "profiler_record_shapes_overhead"
BOOTSTRAP = """
from agent.runtime import ToolTransport
from agent.runtime_tools import failure
from agent.service import main

execute = ToolTransport._execute

def fault_first_lookup(command, request, timeout):
    if request["arguments"].get("query") == "recovery-probe-timeout":
        return failure("tool_timeout", "The first documentation query timed out.")
    return execute(command, request, timeout)

ToolTransport._execute = staticmethod(fault_first_lookup)
main()
"""


class Transport(ToolTransport):
    def invoke(self, name, arguments, timeout):
        if arguments.get("query") == "recovery-probe-timeout":
            return failure("tool_timeout", "The first documentation query timed out.")
        return super().invoke(name, arguments, timeout)


class FrozenModel:
    def __init__(self, tape):
        self.tape = iter(tape)

    def chat(self, *_args, **_kwargs):
        return deepcopy(next(self.tape))


def scenarios(frozen):
    original = frozen["result"]
    question = original["question"]
    tape = [{key: value for key, value in row.items() if key not in {"event", "attempt", "context_bytes"}}
            for row in original["trace"] if row["event"] == "model"]
    narrower, fetched, multi, unsupported = (deepcopy(tape) for _ in range(4))
    fetched[1]["message"]["tool_calls"][0]["function"]["arguments"]["limit"] = 2
    multi[1] = deepcopy(fetched[1])
    extra = deepcopy(fetched[1])
    extra["message"]["tool_calls"][0]["id"] = "additional-shape-lookup"
    extra["message"]["tool_calls"][0]["function"]["arguments"]["query"] = "record_shapes additional overhead"
    multi.insert(2, extra)
    for step in multi[3:]:
        proposal = json.loads(step["message"]["content"])
        proposal["claims"].append({"kind": "documentation", "fact": SHAPES_FACT, "version": "2.7", "citations": ["E3"]})
        step["message"]["content"] = json.dumps(proposal)
    unsupported[1]["message"]["tool_calls"][0]["function"]["arguments"]["query"] = "toggle_collection_dynamic"
    explicit = {"docs_version": "2.7", "required_sources": ["official_docs"]}
    return {
        "expanded": (question, narrower, explicit, [CPU_FACT], 3, 3),
        "implicit-doc-scope": (question, tape, {}, [CPU_FACT], 3, 3),
        "already-fetched": (question, fetched, explicit, [CPU_FACT], 2, 3),
        "two-facts": (question + " Also explain the overhead of record_shapes.", multi, explicit,
                      [CPU_FACT, SHAPES_FACT], 3, 4),
        "specified-citation": (question + " Cite only E1.", tape, explicit, [], 3, 5),
        "version-conflict": (question + " Also compare this with PyTorch 2.6.", tape, explicit, [], 0, 0),
        "missing-proof": (question, unsupported, explicit, [], 3, 5),
    }


def check_receipts(case, result, catalog):
    _, _, _, facts, tool_count, model_calls = case
    checked = replay(result, require_references=True)
    audit_answer(result)
    answer = result["answer"]
    expected = ("insufficient_evidence" if tool_count == 0 else "answered" if facts else "claim_verification_failed")
    assert result["stop_reason"] == expected, result["stop_reason"]
    if tool_count == 0:
        assert answer["clarification"]["kind"] == "document_version"
    assert [row["claim"]["fact"] for row in answer["claims"]] == facts
    assert bool(answer.get("citation_repair")) == bool(facts)
    assert result["tool_calls"] == tool_count and checked["metrics"]["model_calls"] == model_calls
    receipts = catalog.audit(row for row in result["trace"] if row["event"] == "tool")
    skipped = int(tool_count > 0)
    assert receipts == {"matched_tool_receipts": tool_count - skipped, "skipped_non_catalog_failures": skipped}
    return {"status": result["stop_reason"], "facts": facts, "citations": answer["citations"],
            "tool_calls": tool_count, "model_calls": model_calls, **receipts}


def alterations(answered):
    for edit in (
        lambda r: r["trace"][-1].update(model_trace_index=0),
        lambda r: r["answer"]["citation_repair"].update(model_trace_index=0),
        lambda r: r["trace"].pop(),
        lambda r: r.update(question=r["question"] + " Cite only E1."),
        lambda r: r["trace"][r["trace"][-1]["model_trace_index"]]["message"].update(
            content='{"status":"insufficient_evidence","claims":[]}'),
    ):
        changed = deepcopy(answered)
        edit(changed)
        try:
            replay(changed, require_references=True)
        except ReplayError:
            continue
        raise AssertionError("Inconsistent citation repair passed offline replay")
    return 5


@contextmanager
def upstream_model(tape):
    script = iter(tape)
    meta = {"/api/version": {"version": "citation-repair-fixture"}, "/api/ps": {"models": []},
            "/api/tags": {"models": [{"name": DEFAULT_MODEL, "digest": DEFAULT_DIGEST,
                                     "details": {"format": "gguf", "quantization_level": "Q4_K_M"}}]},
            "/api/show": {"capabilities": ["tools"]}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, data):
            payload = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self.respond(meta[self.path])

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.respond(next(script) if self.path == "/api/chat" else meta[self.path])

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as endpoint:
        thread = Thread(target=endpoint.serve_forever, daemon=True)
        thread.start()
        try:
            yield endpoint.server_port
        finally:
            endpoint.shutdown()
            thread.join()


def http_check(root, case, expected, catalog):
    question, tape, spec, *_ = case
    with TemporaryDirectory(prefix="profiler-citation-repair-") as scratch, upstream_model(tape) as upstream:
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
            REPO, Path(scratch), client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            bootstrap=BOOTSTRAP, options=("--model-port", str(upstream)),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {token}"
            _, result, events = make_request(client, "documentation-citation-repair", {"question": question, **spec})
            assert events[-1]["detail"] == {"status": "answered", "reason": "answered"}
            assert result["answer"] == expected["answer"] and token not in json.dumps(result)
            check_receipts(case, result, catalog)
            return {"result": result, "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--service", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    catalog = RegisteredReceiptReplay(root, db=db, corpus=corpus)
    frozen = json.loads(FROZEN.read_bytes())
    tests = scenarios(frozen)
    results, summary = {}, {}
    for name, case in tests.items():
        question, tape, spec, *_ = case
        result = run(question, FrozenModel(tape), Transport(root, db, corpus),
                     tool_names={"search_docs"}, verify_claims=True, recover_docs=True, budget=Budget(max_tools=5),
                     **spec)
        summary[name] = check_receipts(case, result, catalog)
        results[name] = result
    if args.service:
        results["http_expanded"] = http_check(root, tests["expanded"], results["expanded"], catalog)
    write_json(args.output, {"source_sha256": sha256(FROZEN.read_bytes()).hexdigest(),
                             "cases": summary, "alterations_rejected": alterations(results["expanded"]),
                             "service_checked": args.service, "results": results})


if __name__ == "__main__":
    main()
