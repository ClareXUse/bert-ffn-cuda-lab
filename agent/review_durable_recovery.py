"""Reconcile durable task recovery with HTTP, SSE, client and Trace evidence."""

import math
import re

from .eval_freeze import hash_bytes
from .evaluation_snapshot import encode
from .frozen_receipts import tool_rows
from .model_outage_probe import QUESTIONS
from .model_retry_probe import QUESTION, RUN
from .observability import replay
from .readiness_probe import MODEL_ROUTES
from .release_evaluation import audit_answer
from .review_operations import STORAGE, verify_events


FILES = frozenset({"durable-store-recovery.json", "durable-client-recovery.json"})
STATUS_ROUTE = "/v1/tasks/{id}"
EVENT_ROUTE = STATUS_ROUTE + "/events"
STORE_FAILURE = {"method": "GET", "route": STATUS_ROUTE, "http_status": 503,
                 "error": "http_response", "failure_code": "store_unavailable"}


def checked_task(task, events, question, status, trace_sha256):
    ids = [event["id"] for event in events]
    stamps = [event["at"] for event in events]
    if (not isinstance(task["task_id"], str) or not re.fullmatch(r"[a-f0-9]{32}", task["task_id"])
        or ids != list(range(1, len(events) + 1))
        or not all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in stamps)
        or stamps != sorted(stamps)):
        raise ValueError("Durable recovery event IDs or times do not reconstruct a single task")
    verify_events({"events": events, "cursor": ids[-1]}, "finished")
    result = task["result"]
    if (task["status"] != status or result["stop_reason"] != status or result["answer"]["status"] != status
        or result["question"] != question or events[-1]["detail"] != {"status": status, "reason": status}):
        raise ValueError("Durable recovery terminal status differs from the captured task")
    attempts = [event["detail"] for event in events if event["kind"] == "tool"]
    tools = tool_rows(result)
    if (attempts != [{"attempt": 1, "error_code": None, "name": "summarize_trace", "status": "ok"}]
        or result["tool_calls"] != 1 or len(tools) != 1 or tools[0][:2] != ("summarize_trace", {"run_id": RUN})
        or hash_bytes(encode(tools[0][2])) != trace_sha256):
        raise ValueError("Durable recovery Trace receipt differs from registered evidence")
    audit_answer(result)
    return replay(result, require_references=True)["metrics"]


def readiness(code=None):
    checks = {name: {"status": "ready"} for name in STORAGE}
    if code is not None:
        checks["task_store"] = {"status": "unavailable", "code": code}
    return {"body": {"checks": checks, "status": "ready" if code is None else "unavailable"},
            "retry_after": None if code is None else "1", "status": 200 if code is None else 503}


def http_attributes(span):
    attributes = span["attributes"]
    if "response_start_ms" not in attributes:
        return attributes
    elapsed = attributes["response_start_ms"]
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid response-start timing in the durable recovery receipt")
    return {key: value for key, value in attributes.items() if key != "response_start_ms"}


def verify_store(report, trace_sha256):
    before, after = report["initial_events"], report["recovered_events"]
    task, registration = report["final_task"], report["registered"]
    observed = report["observations"]
    if (registration["status"] != 201 or registration["body"]["status"] != "queued"
        or registration["body"]["task_id"] != task["task_id"]
        or [event["kind"] for event in before] != ["created", "started", "dispatch_requested"]
        or [event["kind"] for event in after] != ["resumed", "tool", "checkpoint", "checkpoint", "finished"]
        or after[0]["detail"] != {"cached_tool_attempts": 0, "next_node": "model"}):
        raise ValueError("Task store recovery did not continue the originally registered lease")
    metrics = checked_task(task, [*before, *after], QUESTIONS["missing_measurement"], "partial_answer", trace_sha256)
    result = task["result"]
    if (metrics["model_calls"] != 0 or result["tokens"] != {"input": 0, "output": 0}
        or result["answer"]["refusal_evidence"]["missing_metrics"] != ["sm_occupancy"]):
        raise ValueError("Task store recovery did not preserve the evidence-only outcome")
    task_response = observed["task_http_during"]
    if (observed["baseline"] is not False or observed["replacement_created"] is not False
        or observed["health_during"] != {"status": "ok"} or observed["readiness_before"] != readiness()
        or observed["readiness_after"] != readiness() or observed["readiness_during"] != readiness("file_missing")
        or observed["stopped_dispatcher"] != readiness("dispatcher_stopped")
        or (task_response["status"], task_response["retry_after"], task_response["body"]["error"]["code"])
        != (503, "1", "store_unavailable")
        or observed["resumed_events"] != [event["kind"] for event in after]
        or observed["final_status"] != task["status"] or observed["tokens"] != result["tokens"]):
        raise ValueError("Task store recovery HTTP and readiness receipts disagree")
    return {"initial_cursor": before[-1]["id"], "recovered_events": len(after), "status": task["status"]}


def verify_client(report, trace_sha256):
    events, before = report["server_events"], report["journal_events_before"]
    server_task, client_task = report["server_task"], report["client_task"]
    if (not 0 < len(before) < len(events) or report["journal_events_after"] != events
        or before != events[:len(before)] or report["offline_task"] != client_task
        or client_task != {"task": server_task, "cursor": events[-1]["id"]}
        or report["registered_ids"] != [server_task["task_id"]]
        or report["journal_task_id_before"] != server_task["task_id"]):
        raise ValueError("Client journal, registered task and server history do not reconcile")
    metrics = checked_task(server_task, events, QUESTION, "answered", trace_sha256)
    if ([event["kind"] for event in before] != ["created", "dispatch_requested", "started", "tool", "checkpoint"]
        or [event["kind"] for event in events[len(before):]] != ["checkpoint", "finished"]
        or metrics["model_calls"] != 1 or report["model_routes"] != [*MODEL_ROUTES, "/api/chat"]):
        raise ValueError("Client recovery did not preserve one dispatch and one model fixture call")
    first_outage = next((row for row in report["http_spans"] if http_attributes(row) == STORE_FAILURE), None)
    if (first_outage is None or first_outage["name"] != "service.request"
        or type(first_outage["ended_unix_ns"]) is not int
        or not before[-1]["at"] < first_outage["ended_unix_ns"] / 1e9 < events[-1]["at"]):
        raise ValueError("A task store 503 was not observed during the interrupted client run")
    resumed = next((row for row in report["http_spans"]
                    if row["ended_unix_ns"] > first_outage["ended_unix_ns"]
                    and row["attributes"].get("route") == EVENT_ROUTE), None)
    if (resumed is None or resumed["name"] != "service.request"
        or http_attributes(resumed) != {"method": "GET", "route": EVENT_ROUTE,
                                       "http_status": 200, "event_after": before[-1]["id"]}):
        raise ValueError("The first resumed HTTP stream did not use the saved event cursor")
    metric = server_task["result"]["answer"]["claims"][0]["trace_metrics"]
    observed = report["observations"]
    if (metric != [{"field": "kernel_events", "value": 639, "unit": "count"}]
        or observed != {"model_fixture": True, "registered_tasks": len(report["registered_ids"]), "dispatch_requests": 1,
                        "client_process_interrupted": True, "store_unavailable_observed": True,
                        "initial_cursor": before[-1]["id"], "final_cursor": events[-1]["id"],
                        "event_kinds": [event["kind"] for event in events], "status": server_task["status"],
                        "trace_metric": metric[0], "offline_replay_matches": True, "model_calls": metrics["model_calls"]}):
        raise ValueError("Client recovery summary differs from the raw events and verified outcome")
    return {"initial_cursor": before[-1]["id"], "final_cursor": events[-1]["id"],
            "recovered_events": len(events) - len(before), "model_calls": metrics["model_calls"]}
