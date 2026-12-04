"""Export and verify one task's answer or failure receipts without a running service."""

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

from pydantic import ValidationError

from .eval_freeze import hash_bytes
from .evaluation_snapshot import encode
from .evidence import EvidenceError
from .observability import replay
from .release_evaluation import audit_answer
from .registered_receipts import RegisteredReceiptReplay
from .runtime import BUDGET_RECEIPT_REASONS
from .runtime_tools import TOOLS, TOOL_OPERATIONAL_ERRORS, ToolResult
from .scoped_evidence import named_timing_cohort
from .task_backup import private_file, readonly
from .task_client import TASK_ID
from .task_store import MODEL_RETRY_DELAYS, MODEL_RETRY_ERRORS, MODEL_RETRY_EXHAUSTED, QUEUE_WAIT_TIMEOUT
from .task_store import REUSABLE_RESULTS, TERMINAL, TaskSpec


FORMAT = "profiler-task-evidence/1"
FAILURE_FORMAT = "profiler-task-failure/1"
MAX_BYTES = 16 * 1024 * 1024


def read_journal(path):
    with closing(readonly(path)) as db:
        db.execute("BEGIN")
        task = db.execute("SELECT task_id, spec, final FROM task WHERE singleton=1").fetchone()
        if not task or not task[2]:
            raise ValueError("The journal has no terminal task result")
        if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='terminal_receipt' AND type='table'").fetchone():
            raise ValueError("The journal has no verified terminal event receipt")
        receipt = db.execute("SELECT count, cursor FROM terminal_receipt WHERE singleton=1").fetchone()
        if not receipt:
            raise ValueError("The journal has no verified terminal event receipt")
        count, cursor = receipt
        events = []
        for key, raw in db.execute("SELECT id, payload FROM events WHERE id<=? ORDER BY id", (cursor,)):
            event = json.loads(raw)
            if event["id"] != key:
                raise ValueError("A journal event differs from its SQLite key")
            events.append(event)
        final = json.loads(task[2])
        if task[0] != final.get("task_id"):
            raise ValueError("The saved answer belongs to a different task")
        return {"task": final, "spec": json.loads(task[1]), "events": events, "event_receipt": {"count": count, "cursor": cursor}}


def verify_history(events, event_receipt, task_status, reason):
    if not events or events[0]["kind"] != "created":
        raise ValueError("Task history is missing its registration event")
    if (set(event_receipt) != {"count", "cursor"} or any(type(value) is not int for value in event_receipt.values())
            or event_receipt != {"count": len(events), "cursor": events[-1]["id"]}):
        raise ValueError("Task history differs from its terminal event receipt")
    last = 0
    for row in events:
        if (set(row) != {"id", "kind", "at", "detail"} or type(row["id"]) is not int or not last < row["id"] < 2**63
                or not isinstance(row["kind"], str) or type(row["at"]) not in {int, float}
                or not math.isfinite(row["at"]) or not isinstance(row["detail"], dict)):
            raise ValueError("Task event sequence is invalid")
        last = row["id"]
    marker = ("finished", {"status": task_status, "reason": reason})
    if ((task_status, reason) in {("failed", QUEUE_WAIT_TIMEOUT), ("failed", "source_changed"), ("cancelled", "cancelled")}
            and not any(row["kind"] == "finished" for row in events)):
        marker = (reason, {})
    terminal = [index for index, row in enumerate(events) if row["kind"] == marker[0]]
    if (len(terminal) != 1 or events[terminal[0]]["detail"] != marker[1]
            or any(row["kind"] != "terminal_result_reused" for row in events[terminal[0] + 1:])):
        raise ValueError("The terminal event differs from the saved result")
    return events[:terminal[0]]


def verify_tools(history, trace):
    recorded = [row["detail"] for row in history if row["kind"] == "tool"]
    for index, row in enumerate(recorded, 1):
        if (set(row) != {"attempt", "name", "status", "error_code"} or type(row["attempt"]) is not int
                or row["attempt"] != index or row["name"] not in {*TOOLS, "unknown_tool"}
                or not ((row["status"] == "ok" and row["error_code"] is None)
                        or (row["status"] == "error" and isinstance(row["error_code"], str) and row["error_code"]))):
            raise ValueError("Saved SSE tool events have invalid attempts or outcomes")
    if trace is None:
        return recorded, []
    tools = [event for event in trace if event["event"] == "tool"]
    attempts = [{"attempt": index, "name": event["name"] if event["name"] in TOOLS else "unknown_tool",
                 "status": event["result"]["status"], "error_code": (event["result"].get("error") or {}).get("code")}
                for index, event in enumerate(tools, 1)]
    if recorded != attempts:
        raise ValueError("Saved SSE tool events differ from the raw tool receipts")
    return recorded, tools


def verify_window_execution(history, retry):
    """Check where the retry was queued and that resumes agree with saved graph checkpoints."""
    final_attempt = retry["retry_attempt"]
    attempts, node = 0, "model"
    started, awaiting_checkpoint = False, False
    resumptions = []
    pending_retry = None
    for event in history:
        kind, detail = event["kind"], event["detail"]
        if kind in {"started", "resumed"}:
            expected = {"cached_tool_attempts": attempts, "next_node": node}
            if (awaiting_checkpoint or (kind == "resumed") != started or detail != expected
                    or type(detail.get("cached_tool_attempts")) is not int):
                raise ValueError("The window diagnostic resume differs from its checkpoint")
            started = True
            if kind == "resumed":
                resumptions.append({"event_id": event["id"], **expected})
        elif kind == "tool":
            if not started or awaiting_checkpoint or (attempts and node != "tools"):
                raise ValueError("The window diagnostic tool started outside its checkpoint")
            attempts += 1
            awaiting_checkpoint = True
        elif kind == "checkpoint":
            if not started or (not awaiting_checkpoint and (attempts != final_attempt or node != "model")):
                raise ValueError("The window diagnostic checkpoint is out of sequence")
            if awaiting_checkpoint:
                node = "tools" if attempts < final_attempt else "model"
            else:
                node = "__end__"
            if (detail != {"tool_attempts": attempts, "next_node": node}
                    or type(detail.get("tool_attempts")) is not int):
                raise ValueError("The window diagnostic checkpoint differs from its tool attempts")
            if attempts == final_attempt - 1 and node == "tools":
                pending_retry = event["id"]
            awaiting_checkpoint = False
    if attempts != final_attempt or node != "__end__" or pending_retry is None or awaiting_checkpoint:
        raise ValueError("The window diagnostic retry is missing its terminal checkpoints")
    return {"retry_pending_checkpoint_event_id": pending_retry, "resumptions": resumptions}


def verify_scope(spec, result):
    saved = (result["question"], result["cohort"], result["required_sources"], result["document_version"],
             result["budget"], result["claim_verification"])
    expected = (spec.question, spec.cohort or named_timing_cohort(spec.question), sorted(set(spec.required_sources)),
                spec.docs_version, vars(spec.budget), spec.verify_claims)
    if saved != expected:
        raise ValueError("The saved result differs from its task scope")


def verify_execution_deadline(spec, result):
    elapsed = result.get("elapsed_seconds")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < spec.budget.total_seconds:
        raise ValueError("The saved execution deadline is inconsistent with the elapsed time and task budget")


def verify_retries(history):
    causes = []
    resumed = 0
    for index, row in enumerate(history):
        if row["kind"] == "resumed" and resumed < len(causes):
            resumed += 1
        if row["kind"] != "model_retry_scheduled":
            continue
        detail = row["detail"]
        code = detail["code"]
        if (set(detail) != {"attempt", "code", "not_before", "deadline"} or type(detail["attempt"]) is not int
                or detail["attempt"] != len(causes) + 1 or detail["attempt"] > len(MODEL_RETRY_DELAYS)
                or resumed != len(causes)
                or code not in MODEL_RETRY_ERRORS or index == 0
                or history[index - 1]["kind"] != "worker_error" or history[index - 1]["detail"] != {"code": code}
                or any(type(detail[key]) not in {int, float} or not math.isfinite(detail[key]) for key in ("not_before", "deadline"))
                or not 0 < detail["not_before"] <= detail["deadline"]):
            raise ValueError("Model retry history differs from the scheduler receipts")
        causes.append(code)
    return causes, resumed


def verify_failure(task, spec, result, history, recorded, tools):
    status, reason, trace = task["status"], result["stop_reason"], result.get("trace")
    cancelled = status == "cancelled"
    if (task["cancel_requested"] is not cancelled
            or cancelled != (reason == "cancelled")
            or cancelled != any(row["kind"] == "cancel_requested" for row in history)):
        raise ValueError("The cancellation flag differs from the recorded failure")
    causes, resumed = verify_retries(history)
    budget_receipt = None
    if trace is None:
        if (set(result) != {"answer", "stop_reason"} or result["answer"] is not None
                or reason not in {QUEUE_WAIT_TIMEOUT, "source_changed", "cancelled"}):
            raise ValueError("The terminal failure is missing its raw trace")
    else:
        if type(result.get("tool_calls")) is not int or result["tool_calls"] != len(tools):
            raise ValueError("The failure tool count differs from its raw receipts")
        if "question" in result:
            verify_scope(spec, result)
            answer = result["answer"]
            if (answer is not None and (cancelled or answer["status"] != "insufficient_evidence"
                    or any(answer.get(key) for key in ("claims", "citations", "references")))):
                raise ValueError("A failed task cannot present verified claims")
            budget_receipt = replay(result, require_references=spec.verify_claims)["outcome"].get("budget_receipt")
        else:
            if (set(result) - {"answer", "stop_reason", "trace", "tool_calls", "retryable", "last_model_error"}
                    or result["answer"] is not None or result.get("retryable") is not False):
                raise ValueError("The saved retry result has an invalid shape")
            sources = {}
            for step in tools:
                receipt = ToolResult.model_validate_json(encode(step["result"]))
                ids = [sources.setdefault(ref.source_id, f"E{len(sources) + 1}") for ref in receipt.sources]
                if step.get("reference_ids", []) != ids:
                    raise ValueError("Failure receipt evidence IDs differ from the raw receipts")
    model_errors = [row["code"] for row in (trace or []) if row["event"] == "model_error"]
    last_worker = next((row["detail"]["code"] for row in reversed(history) if row["kind"] == "worker_error"), None)
    if result.get("last_model_error") is not None and (result["last_model_error"] != last_worker
                                                      or last_worker not in MODEL_RETRY_ERRORS):
        raise ValueError("The last model error differs from the worker receipt")
    if reason == MODEL_RETRY_EXHAUSTED:
        if not (len(causes) == resumed == len(MODEL_RETRY_DELAYS)
                and last_worker in MODEL_RETRY_ERRORS and result.get("last_model_error") == last_worker):
            raise ValueError("Model retry history does not support exhaustion")
    elif reason == "time_budget_exhausted":
        if "question" in result:
            verify_execution_deadline(spec, result)
        elif not causes:
            raise ValueError("Model retry history does not support budget expiry")
    elif reason in TOOL_OPERATIONAL_ERRORS:
        if "question" not in result:
            raise ValueError("A tool failure must include the original runtime trace")
    elif reason in BUDGET_RECEIPT_REASONS:
        if budget_receipt is None:
            raise ValueError("A budget failure must include the original budget receipt")
    elif not cancelled and reason not in {QUEUE_WAIT_TIMEOUT, "source_changed"}:
        if not reason.startswith("model_") or not model_errors or model_errors[-1] != reason:
            raise ValueError("The terminal model failure differs from the raw trace")
    summary = {"stop_reason": reason, "tool_events": len(recorded), "trace_available": trace is not None,
               "model_retry_causes": causes, "resumed_retries": resumed, "model_errors": model_errors}
    if budget_receipt is not None:
        summary["budget_receipt"] = budget_receipt
    return summary


def verify_payload(payload, *, root=None):
    if set(payload) != {"task", "spec", "events", "event_receipt"}:
        raise ValueError("The task evidence payload has an unexpected shape")
    task = payload["task"]
    status = task["status"]
    if not TASK_ID.fullmatch(task["task_id"]) or status not in TERMINAL:
        raise ValueError("Task evidence requires a terminal result")
    spec = TaskSpec.model_validate_json(encode(payload["spec"]))
    result = task["result"]
    reason = result["stop_reason"]
    if not isinstance(reason, str) or not reason:
        raise ValueError("The task result has no terminal reason")
    history = verify_history(payload["events"], payload["event_receipt"], status, reason)
    if "trace" in result and not isinstance(result["trace"], list):
        raise ValueError("The task trace has an invalid shape")
    recorded, tools = verify_tools(history, result.get("trace"))
    summary = {"task_id": task["task_id"], "status": status, "events": len(payload["events"]),
               "event_cursor": payload["event_receipt"]["cursor"], "tool_receipts": len(tools),
               "references": 0}
    if status in REUSABLE_RESULTS:
        if (reason.startswith("model_") or reason in {QUEUE_WAIT_TIMEOUT, "source_changed", "cancelled"}
                or reason in TOOL_OPERATIONAL_ERRORS
                or (reason == "time_budget_exhausted" and (status != "insufficient_evidence" or
                    any(row["kind"] == "model_retry_scheduled" for row in history)))):
            raise ValueError("An operational failure cannot be verified as an answer")
        verify_scope(spec, result)
        if reason == "time_budget_exhausted":
            # Older services stored execution deadlines under insufficient_evidence.
            verify_execution_deadline(spec, result)
        if not spec.verify_claims or result["answer"]["status"] != status:
            raise ValueError("The saved answer differs from its claim verification or terminal status")
        outcome = replay(result, require_references=True)["outcome"]
        if outcome.get("budget_receipt") is not None:
            raise ValueError("A budget failure cannot be verified as an answer")
        if "clarification_kind" in outcome:
            summary["clarification_kind"] = outcome["clarification_kind"]
        if "window_coverage" in outcome:
            summary["window_coverage"] = outcome["window_coverage"]
        if "window_retry" in outcome:
            summary["window_retry"] = outcome["window_retry"]
            summary["window_execution"] = verify_window_execution(history, outcome["window_retry"])
        audit_answer(result)
        summary["references"] = len(result["answer"]["references"])
    else:
        summary.update(verify_failure(task, spec, result, history, recorded, tools))
    if root is not None:
        summary["registered_replay"] = replay_catalog(root, tools)
    return summary


def replay_catalog(root, tools):
    return RegisteredReceiptReplay(root).audit(tools)


def export(journal, output):
    payload = read_journal(journal)
    summary = verify_payload(payload)
    format_name = FORMAT if summary["status"] in REUSABLE_RESULTS else FAILURE_FORMAT
    raw = encode({"format": format_name, "payload": payload, "payload_sha256": hash_bytes(encode(payload))}) + b"\n"
    if len(raw) > MAX_BYTES:
        raise ValueError("The task evidence exceeds the portable file size limit")
    with private_file(output) as file:
        file.write(raw)
    return {**summary, "sha256": hash_bytes(raw)}


def verify(path, *, expected_sha256=None, root=None):
    with path.open("rb") as file:
        raw = file.read(MAX_BYTES + 1)
    return verify_bytes(raw, expected_sha256=expected_sha256, root=root)[1]


def verify_bytes(raw, *, expected_sha256=None, root=None):
    if len(raw) > MAX_BYTES:
        raise ValueError("The task evidence exceeds the portable file size limit")
    digest = hash_bytes(raw)
    if expected_sha256 and digest != expected_sha256.lower():
        raise ValueError("The evidence file differs from its externally recorded SHA-256")
    bundle = json.loads(raw)
    if (set(bundle) != {"format", "payload", "payload_sha256"} or bundle["format"] not in {FORMAT, FAILURE_FORMAT}
            or encode(bundle) + b"\n" != raw or hash_bytes(encode(bundle["payload"])) != bundle["payload_sha256"]):
        raise ValueError("The task evidence envelope or payload SHA-256 is invalid")
    summary = verify_payload(bundle["payload"], root=root)
    if (bundle["format"] == FORMAT) != (summary["status"] in REUSABLE_RESULTS):
        raise ValueError("The evidence format differs from the task outcome")
    return bundle["payload"], {**summary, "sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    save = actions.add_parser("export", help="Create a private evidence file from a terminal client journal")
    save.add_argument("--journal", type=Path, required=True)
    save.add_argument("--output", type=Path, required=True)
    check = actions.add_parser("verify", help="Verify and optionally repeat tool calls against a local evidence root")
    check.add_argument("--input", type=Path, required=True)
    check.add_argument("--expected-sha256")
    check.add_argument("--root", type=Path)
    args = parser.parse_args()
    try:
        report = (export(args.journal, args.output) if args.action == "export"
                  else verify(args.input, expected_sha256=args.expected_sha256, root=args.root))
    except ValidationError:
        parser.exit(2, "Task evidence verification failed: the saved task does not match its schema.\n")
    except (OSError, sqlite3.Error, EvidenceError, ValueError, KeyError, AttributeError, TypeError, OverflowError) as exc:
        parser.exit(2, f"Task evidence verification failed: {exc}\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
