"""Exercise a running profiler service with independent HTTP and MCP clients."""

import argparse
import asyncio
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import time

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


DOCS = {"query": "Why CUDA Graphs cudaGraphLaunch", "version": "2.7", "kind": "official_docs", "limit": 1}
COMPARE = {
    "baseline_id": "3090-p00-20261202-02/003-encoder-b1-s128-fp16-eager-w100-p0",
    "treatment_id": "3090-p00-20261202-02/002-encoder-b1-s128-fp16-graph-w100-p0",
    "unit": "ms",
}


def check(condition, label):
    if not condition:
        raise RuntimeError(f"Smoke check failed: {label}")


def read_events(client, task_id, cursor=0, first_only=False, wait_seconds=None):
    events = []
    params = {} if wait_seconds is None else {"wait_seconds": wait_seconds}
    with client.stream("GET", f"/v1/tasks/{task_id}/events", params=params,
                       headers={"Last-Event-ID": str(cursor)}) as stream:
        stream.raise_for_status()
        check(stream.headers["content-type"].startswith("text/event-stream"), "SSE content type")
        event_id = kind = data = None
        for line in stream.iter_lines():
            if line.startswith("id: "):
                event_id = int(line.removeprefix("id: "))
            elif line.startswith("event: "):
                kind = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = json.loads(line.removeprefix("data: "))
            elif not line and data is not None:
                check(data["id"] == event_id and data["kind"] == kind, "SSE envelope consistency")
                events.append(data)
                if first_only:
                    break
                event_id = kind = data = None
    return events


async def check_mcp(base_url, headers, docs, compare):
    async with httpx.AsyncClient(trust_env=False, headers=headers) as http:
        async with streamable_http_client(base_url + "/mcp/", http_client=http) as (reader, writer, _):
            async with ClientSession(reader, writer) as session:
                initialized = await session.initialize()
                tools = await session.list_tools()
                sources = await session.call_tool("search_docs", DOCS)
                numbers = await session.call_tool("compare_runs", COMPARE)
                invalid = await session.call_tool("compare_runs", {**COMPARE, "unit": "seconds"})
                traversal = await session.call_tool("get_evidence", {"evidence_id": "../outside.json"})
    check(len(tools.tools) == 7 and all(t.inputSchema.get("additionalProperties") is False for t in tools.tools),
          "MCP discovery exposes seven bounded schemas")
    check(not sources.isError and sources.structuredContent == docs, "HTTP/MCP document parity")
    check(not numbers.isError and numbers.structuredContent == compare, "HTTP/MCP comparison parity")
    check(invalid.isError and invalid.structuredContent["error"]["code"] == "invalid_arguments", "MCP invalid unit")
    check(traversal.isError and not traversal.structuredContent["sources"], "MCP traversal")
    return {"sdk": version("mcp"), "negotiated_protocol": initialized.protocolVersion,
            "tool_names": [t.name for t in tools.tools], "document_parity": True, "comparison_parity": True,
            "invalid_unit": invalid.structuredContent["error"]["code"],
            "path_traversal": traversal.structuredContent["error"]["code"]}


def run(base_url, use_model):
    with httpx.Client(base_url=base_url, timeout=40, trust_env=False) as client:
        client.get("/health").raise_for_status()
        schema = client.get("/openapi.json").json()
        check("SessionToken" in schema["components"]["securitySchemes"], "OpenAPI bearer declaration")
        check(client.get("/mcp/").status_code == 401, "MCP unauthenticated")
        check(client.get("/health", headers={"Origin": "http://other.test"}).status_code == 403, "cross-origin request")
        check(client.get("/health", headers={"Host": "other.test"}).status_code == 403, "foreign host")
        client.headers["Authorization"] = "Bearer " + client.post("/v1/sessions").raise_for_status().json()["token"]
        other = "Bearer " + client.post("/v1/sessions").raise_for_status().json()["token"]
        docs = client.post("/v1/tools/search_docs", json=DOCS).raise_for_status().json()
        compare = client.post("/v1/tools/compare_runs", json=COMPARE).raise_for_status().json()
        invalid = client.post("/v1/tools/compare_runs", json={**COMPARE, "unit": "seconds"})
        check(invalid.status_code == 422 and invalid.json()["error"]["code"] == "invalid_arguments", "HTTP invalid unit")
        bad_file = client.get("/v1/evidence", params={"evidence_id": "../outside.json"})
        check(bad_file.is_error and "data" not in bad_file.json(), "HTTP traversal")
        oversized = client.post("/v1/tools/search_docs", content=iter([b"x" * 8192, b"x" * 8193]))
        check(oversized.status_code == 413, "chunked oversized body")
        evidence = client.get("/v1/evidence", params={"evidence_id": compare["sources"][0]["source_id"]})
        check(evidence.raise_for_status().json()["sources"][0] == compare["sources"][0], "registered evidence read")
        mcp = asyncio.run(check_mcp(base_url, {"Authorization": client.headers["Authorization"]}, docs, compare))
        payload = {"request_id": "service-smoke", "spec": {
            "question": "请查 PyTorch 2.7 Why CUDA Graphs。说明 cudaGraphLaunch 如何减少主机提交开销，并引用机制章节。",
            "docs_version": "2.7", "required_sources": ["official_docs"], "budget": {"max_tools": 6}}}
        task_id = client.post("/v1/tasks", json=payload).raise_for_status().json()["task_id"]
        task_url = f"/v1/tasks/{task_id}"
        for method, suffix in (("GET", ""), ("GET", "/events"), ("POST", "/cancel"), ("POST", "/resume")):
            response = client.request(method, task_url + suffix, headers={"Authorization": other})
            check(response.status_code == 404, f"cross-session {suffix or 'status'}")
        check(client.get(task_url + "/events", headers={"Last-Event-ID": "9999999999999999999"}).status_code == 422,
              "out-of-range SSE cursor")
        first = read_events(client, task_id, first_only=True)
        check(len(first) == 1 and first[0]["kind"] == "created", "first SSE event")
        events = []
        if use_model:
            client.post(task_url + "/resume").raise_for_status()
            cursor = first[0]["id"]
            deadline = time.monotonic() + 330
            while time.monotonic() < deadline:
                batch = read_events(client, task_id, cursor)
                for event in batch:
                    check(event["id"] > cursor, "ordered SSE resume without duplicate IDs")
                    cursor = event["id"]
                events.extend(batch)
                if any(event["kind"] in {"finished", "worker_error", "source_changed"} for event in batch):
                    break
            final = client.get(task_url).raise_for_status().json()
            check(final["status"] == "answered", "real model answered with evidence")
            check(any(e["kind"] == "tool" and e["detail"]["name"] == "search_docs" and
                      e["detail"]["status"] == "ok" for e in events), "SSE shows successful tool progress")
            check(events[-1]["kind"] == "finished", "SSE reports terminal result")
            result = final["result"]
            model_summary = {"status": final["status"], "stop_reason": result["stop_reason"],
                             "result_fields": sorted(result), "answer": result["answer"]}
        else:
            client.post(task_url + "/cancel").raise_for_status()
            events = read_events(client, task_id, first[0]["id"])
            check(events[-1]["kind"] == "cancelled" and all(e["id"] > first[0]["id"] for e in events),
                  "SSE reconnection and cancellation")
            model_summary = None
        return {"verified_utc": datetime.now(timezone.utc).isoformat(),
                "http": {"openapi_paths": sorted(schema["paths"]), "foreign_host_and_origin": 403,
                         "cross_session": 404, "mcp_missing_bearer": 401, "invalid_unit": invalid.status_code,
                         "invalid_cursor": 422, "chunked_oversize": oversized.status_code,
                         "evidence_path_error": bad_file.json()["error"]["code"],
                         "document_citations": docs["sources"], "comparison": compare["data"],
                         "evidence_reference": evidence.json()["sources"][0]},
                "mcp": mcp, "sse": {"first": first[0], "after_reconnect": events}, "model_task": model_summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--model", action="store_true", help="also execute a real model task")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.url.rstrip("/"), args.model)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
