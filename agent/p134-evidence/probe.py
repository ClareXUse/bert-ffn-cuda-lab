"""Exercise schema feedback through validation, HTTP, MCP and a durable model task."""

import argparse
import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Thread

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.demo import make_request
from agent.model_outage_probe import service
from agent.observability import replay
from agent.ollama_local import DEFAULT_DIGEST, DEFAULT_MODEL
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_answer
from agent.runtime_tools import validate_call


PRIVATE = "probe-sentinel-do-not-reflect"
BOUND = "limit: expected an integer between 1 and 3 inclusive"
QUERY = "torch.profiler.schedule skip_first_wait"
QUESTION = "According to PyTorch 2.7, how does torch.profiler.schedule use skip_first_wait?"
DOCS = {"query": QUERY, "version": "2.7", "kind": "official_docs"}
CASES = {
    "docs-upper": ("search_docs", {**DOCS, "limit": 10}, (BOUND,)),
    "docs-lower": ("search_docs", {**DOCS, "limit": 0}, (BOUND,)),
    "docs-type": ("search_docs", {**DOCS, "limit": PRIVATE}, (BOUND,)),
    "docs-length": ("search_docs", {**DOCS, "query": PRIVATE * 24}, ("query: expected a string with 1 to 500 characters",)),
    "docs-kind": ("search_docs", {**DOCS, "kind": PRIVATE}, ("official_docs", "experiment_report", "review_case")),
    "native-limit": ("list_runs", {"limit": 90, "warmup": 0}, ("warmup: expected an integer between 1 and 1000",
                                                             "limit: expected an integer between 1 and 18")),
    "registered-shape": ("list_runs", {"shape": PRIVATE}, ("shape: expected a string matching", "encoder|ffn")),
    "comparison-unit": ("compare_runs", {"baseline_id": "fixture-left", "treatment_id": "fixture-right", "unit": PRIVATE},
                        ('unit: expected "ms"',)),
    "required-code-run": ("search_code", {"query": "fixture"}, ("run_id: required; expected a string",)),
    "trace-id-type": ("summarize_trace", {"run_id": 12}, ("run_id: expected a string",)),
    "artifact-id-type": ("get_evidence", {"evidence_id": [PRIVATE]}, ("evidence_id: expected a string",)),
    "extra-key": ("get_run_config", {"run_id": "fixture-run", PRIVATE: PRIVATE},
                  ("remove unsupported fields", "allowed fields are run_id")),
}


def errors_for_cases():
    feedback = {}
    for key, (tool, args, fragments) in CASES.items():
        result = validate_call(tool, args)
        assert result.status == "error" and result.error.code == "invalid_arguments"
        assert all(fragment in result.error.message for fragment in fragments), (key, result)
        assert PRIVATE not in result.error.message and not result.sources and result.data is None
        feedback[key] = result.error.model_dump()
    root = validate_call("search_docs", [PRIVATE])
    assert root.error.code == "invalid_arguments" and "JSON object" in root.error.message and PRIVATE not in root.error.message
    return feedback


@contextmanager
def recovery_model():
    chats = []
    metadata = {
        "/api/ps": {"models": []},
        "/api/version": {"version": "schema-feedback-fixture"},
        "/api/tags": {"models": [{
            "name": DEFAULT_MODEL, "digest": DEFAULT_DIGEST,
            "details": {"format": "gguf", "quantization_level": "Q4_K_M"},
        }]},
        "/api/show": {"capabilities": ["tools"]},
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, value):
            raw = json.dumps(value).encode()
            self.send_response(200 if value else 404)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.respond(metadata.get(self.path))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/api/chat":
                return self.respond(metadata.get(self.path))
            replies = [json.loads(row["content"]) for row in body["messages"] if row["role"] == "tool"]
            chats.append(len(replies))
            assistant = {"role": "assistant"}
            if not replies:
                assistant["tool_calls"] = [{"function": {"name": "search_docs", "arguments": {**DOCS, "limit": 10}}}]
            elif len(replies) == 1 and BOUND in replies[0]["error"]["message"]:
                assistant["tool_calls"] = [{"function": {"name": "search_docs", "arguments": {**DOCS, "limit": 2}}}]
            elif len(replies) == 2 and replies[-1]["status"] == "ok":
                assistant["content"] = json.dumps({"status": "answered", "claims": [{
                    "kind": "documentation", "fact": "profiler_schedule_steps", "version": "2.7", "citations": ["E1"],
                }]})
            else:
                assistant["content"] = '{"status":"insufficient_evidence","claims":[]}'
            self.respond({"message": assistant, "eval_count": 1, "prompt_eval_count": 1})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server.server_port, chats
        finally:
            server.shutdown()
            worker.join()


async def mcp_errors(base, headers, expected):
    async with httpx.AsyncClient(trust_env=False, headers=headers) as http:
        async with streamable_http_client(base + "/mcp/", http_client=http) as (reader, writer, _):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                for key, (tool, args, _) in CASES.items():
                    response = await session.call_tool(tool, args)
                    assert response.isError and response.structuredContent["error"] == expected[key], key
                    assert not response.structuredContent["sources"]
                    assert PRIVATE not in json.dumps(response.structuredContent)
                corrected = await session.call_tool("search_docs", {**DOCS, "limit": 2})
                assert not corrected.isError and corrected.structuredContent["sources"]
                return corrected.structuredContent


def exercise(root):
    expected = errors_for_cases()
    with TemporaryDirectory(prefix="profiler-tool-schema-feedback-") as temp, recovery_model() as (model, chats):
        folder = Path(temp)
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        with httpx.Client(base_url=url, timeout=12, trust_env=False) as client, service(
            REPO, folder, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(model)),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {token}"
            for key, (tool, args, _) in CASES.items():
                response = client.post(f"/v1/tools/{tool}", json=args)
                assert response.status_code == 422 and response.json()["error"] == expected[key], key
                assert PRIVATE not in response.text
            direct = client.post("/v1/tools/search_docs", json={**DOCS, "limit": 2}).raise_for_status().json()
            assert direct == asyncio.run(mcp_errors(url, client.headers, expected))
            _, result, events = make_request(client, "scheduler-schema-recovery", {
                "question": QUESTION, "required_sources": ["official_docs"], "docs_version": "2.7",
            })
            assert events[-1]["detail"] == {"reason": "answered", "status": "answered"} and chats == [0, 1, 2]
            assert token not in json.dumps(result)
    tools = [row for row in result["trace"] if row["event"] == "tool"]
    checked = replay(result, require_references=True)
    audit_answer(result)
    verified = RegisteredReceiptReplay(root).audit(tools)
    assert len(tools) == 2 and tools[0]["result"]["error"] == expected["docs-upper"]
    assert [row["arguments"]["limit"] for row in tools] == [10, 2]
    assert not tools[0]["result"]["sources"] and tools[1]["result"] == direct
    assert verified == {"matched_tool_receipts": 1, "skipped_non_catalog_failures": 1}
    return {"validation": expected, "http_mcp_pairs": len(expected), "root_validation_checked": True,
            "corrected_reply_parity": True, "matched_tool_receipts": verified["matched_tool_receipts"],
            "task_receipt": {"result": result, "events": events, "replayed_citations": checked["outcome"]["citations"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, exercise(args.root.resolve(strict=True)))


if __name__ == "__main__":
    main()
