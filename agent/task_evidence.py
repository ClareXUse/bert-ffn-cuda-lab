"""Export and verify the receipts of one completed task without a running service."""

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

from pydantic import ValidationError

from .eval_freeze import hash_bytes
from .evaluation_snapshot import encode
from .evidence import EvidenceCatalog, EvidenceError
from .observability import replay
from .release_evaluation import audit_answer
from .runtime_tools import TOOLS, dispatch
from .scoped_evidence import named_timing_cohort
from .task_backup import private_file, readonly
from .task_client import TASK_ID
from .task_store import REUSABLE_RESULTS, TaskSpec


FORMAT = "profiler-task-evidence/1"
MAX_BYTES = 16 * 1024 * 1024
REPLAYABLE_TOOL_ERRORS = {"no_runs", "no_match", "unknown_run", "config_conflict", "evidence_unavailable",
                          "unknown_evidence", "source_version_missing"}


def read_journal(path):
    with closing(readonly(path)) as db:
        db.execute("BEGIN")
        task = db.execute("SELECT task_id, spec, final FROM task WHERE singleton=1").fetchone()
        if not task or not task[2]:
            raise ValueError("The journal has no completed task answer")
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


def verify_history(events, event_receipt, task_status, reason, trace):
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
    finished = [index for index, row in enumerate(events) if row["kind"] == "finished"]
    if (len(finished) != 1 or events[finished[0]]["detail"] != {"status": task_status, "reason": reason}
            or any(row["kind"] == "tool" for row in events[finished[0] + 1:])):
        raise ValueError("The terminal event differs from the saved result")
    tools = [event for event in trace if event["event"] == "tool"]
    attempts = [{"attempt": index, "name": event["name"] if event["name"] in TOOLS else "unknown_tool",
                 "status": event["result"]["status"], "error_code": (event["result"].get("error") or {}).get("code")}
                for index, event in enumerate(tools, 1)]
    if [row["detail"] for row in events if row["kind"] == "tool"] != attempts:
        raise ValueError("Saved SSE tool events differ from the raw tool receipts")
    return tools


def verify_payload(payload, *, root=None):
    if set(payload) != {"task", "spec", "events", "event_receipt"}:
        raise ValueError("The task evidence payload has an unexpected shape")
    task = payload["task"]
    if not TASK_ID.fullmatch(task["task_id"]) or task["status"] not in REUSABLE_RESULTS:
        raise ValueError("Task evidence requires a completed answer with a replayable result")
    spec = TaskSpec.model_validate_json(encode(payload["spec"]))
    result = task["result"]
    saved_scope = (result["question"], result["cohort"], result["required_sources"], result["document_version"],
                   result["budget"], result["claim_verification"])
    expected_scope = (spec.question, spec.cohort or named_timing_cohort(spec.question), sorted(set(spec.required_sources)),
                      spec.docs_version, vars(spec.budget), True)
    if not spec.verify_claims or saved_scope != expected_scope or result["answer"]["status"] != task["status"]:
        raise ValueError("The saved result differs from its task scope or terminal status")
    replay(result, require_references=True)
    audit_answer(result)
    tools = verify_history(payload["events"], payload["event_receipt"], task["status"], result["stop_reason"], result["trace"])
    summary = {"task_id": task["task_id"], "status": task["status"], "events": len(payload["events"]),
               "event_cursor": payload["event_receipt"]["cursor"], "tool_receipts": len(tools),
               "references": len(result["answer"]["references"])}
    if root is not None:
        summary["registered_replay"] = replay_catalog(root, tools)
    return summary


def replay_catalog(root, tools):
    catalog = EvidenceCatalog(root, root / "evidence.sqlite")
    corpus = root / "corpus.sqlite"
    if not corpus.is_file():
        raise ValueError("The evidence root must include both registered SQLite indexes")
    checked = 0
    for index, event in enumerate(tools, 1):
        recorded = event["result"]
        code = (recorded.get("error") or {}).get("code")
        if recorded["status"] == "ok" or code in REPLAYABLE_TOOL_ERRORS:
            name = event["name"]
            expected = dispatch(catalog, corpus, name, event.get("effective_arguments", event["arguments"]))
            if encode(expected.model_dump(mode="json")) != encode(recorded):
                raise ValueError(f"Registered evidence differs at tool receipt {index} ({name})")
            checked += 1
    return {"matched_tool_receipts": checked, "skipped_non_catalog_failures": len(tools) - checked}


def export(journal, output):
    payload = read_journal(journal)
    summary = verify_payload(payload)
    raw = encode({"format": FORMAT, "payload": payload, "payload_sha256": hash_bytes(encode(payload))}) + b"\n"
    if len(raw) > MAX_BYTES:
        raise ValueError("The task evidence exceeds the portable file size limit")
    with private_file(output) as file:
        file.write(raw)
    return {**summary, "sha256": hash_bytes(raw)}


def verify(path, *, expected_sha256=None, root=None):
    with path.open("rb") as file:
        raw = file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("The task evidence exceeds the portable file size limit")
    digest = hash_bytes(raw)
    if expected_sha256 and digest != expected_sha256.lower():
        raise ValueError("The evidence file differs from its externally recorded SHA-256")
    bundle = json.loads(raw)
    if (set(bundle) != {"format", "payload", "payload_sha256"} or bundle["format"] != FORMAT
            or encode(bundle) + b"\n" != raw or hash_bytes(encode(bundle["payload"])) != bundle["payload_sha256"]):
        raise ValueError("The task evidence envelope or payload SHA-256 is invalid")
    return {**verify_payload(bundle["payload"], root=root), "sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    save = actions.add_parser("export", help="Create a private evidence file from a completed client journal")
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
