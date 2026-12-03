"""Export real task journals after shutdown and verify them against registered evidence."""

import argparse
from contextlib import closing
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

import httpx

REPO = Path.cwd().resolve()
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.audit_evidence_rebuild import EAGER, GRAPH
from agent.eval_freeze import hash_bytes
from agent.evaluation_snapshot import encode
from agent.model_outage_probe import RUN, service
from agent.model_retry_probe import model_fixture
from agent.task_evidence import FORMAT


TRACE = f"For trace {RUN}, report the recorded kernel event count"
TIMING = f"Compare baseline {EAGER} and treatment {GRAPH} using"
SCENARIOS = {
    "answered": f"{TRACE}. {TIMING} GPU Event P95.",
    "partial_answer": f"{TRACE}. {TIMING} E2E P99.9.",
    "insufficient_evidence": f"For trace {RUN}, report measured SM occupancy. {TIMING} E2E P99.9.",
}


def command(module, *args, token=None, expected=0):
    env = {**os.environ, "PROFILER_SESSION_TOKEN": token} if token is not None else None
    reply = subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=REPO, env=env, timeout=18,
                           capture_output=True, text=True, encoding="utf-8", check=False)
    if reply.returncode != expected:
        raise RuntimeError(f"{module} ended with {reply.returncode}: {reply.stderr.strip()}")
    return reply.stderr.strip() if expected else json.loads(reply.stdout)


def run_tasks(client, scratch, port):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    completed = {}
    for status, question in SCENARIOS.items():
        journal = scratch / f"{status}.sqlite"
        result = command("agent.task_client", "--journal", journal, "--port", port, "--question", question, token=token)
        task = result["task"]
        assert task["status"] == status and task["result"]["answer"]["status"] == status
        completed[status] = (journal, result)
    return completed, token


def write_mutation(file, payload):
    document = {"format": FORMAT, "payload": payload, "payload_sha256": hash_bytes(encode(payload))}
    file.write_bytes(encode(document) + b"\n")


def reject_tampering(root, scratch, bundle, digest):
    changed = deepcopy(bundle)
    changed["events"] = [row for row in changed["events"] if row["kind"] != "tool"]
    changed["event_receipt"]["count"] = len(changed["events"])
    file = scratch / "edited-events.json"
    write_mutation(file, changed)
    message = command("agent.task_evidence", "verify", "--input", file, expected=2)
    assert "tool events differ" in message

    changed = deepcopy(bundle)
    result = changed["task"]["result"]
    result["answer"]["refusal_evidence"]["timing_gap"]["requested_percentile"] = "p99"
    file = scratch / "edited-gap.json"
    write_mutation(file, changed)
    message = command("agent.task_evidence", "verify", "--input", file, expected=2)
    assert "Combined Trace and timing answer differs" in message

    changed = deepcopy(bundle)
    trace = next(row for row in changed["task"]["result"]["trace"] if row.get("name") == "summarize_trace")
    trace["result"]["data"]["notes"] = "Replaced source annotation."
    file = scratch / "edited-source-note.json"
    write_mutation(file, changed)
    command("agent.task_evidence", "verify", "--input", file)
    message = command("agent.task_evidence", "verify", "--input", file, "--expected-sha256", digest, expected=2)
    assert "externally recorded SHA-256" in message
    message = command("agent.task_evidence", "verify", "--input", file, "--root", root, expected=2)
    assert "Registered evidence differs at tool receipt" in message
    return {"dropped_tool_events_rejected": True, "edited_gap_rejected": True,
            "rewritten_source_rejected_by_registered_replay": True, "rewritten_file_rejected_by_expected_sha256": True}


def verify_offline(root, scratch, completed, token):
    cases = {}
    for status, (journal, captured) in completed.items():
        before = journal.read_bytes()
        file = scratch / f"{status}.json"
        exported = command("agent.task_evidence", "export", "--journal", journal, "--output", file)
        raw = file.read_bytes()
        bundle = json.loads(raw)["payload"]
        assert bundle["task"] == captured["task"] and bundle["event_receipt"]["cursor"] == captured["cursor"]
        assert set(bundle) == {"task", "spec", "event_receipt", "events"} and token.encode() not in raw
        assert journal.read_bytes() == before
        report = command("agent.task_evidence", "verify", "--input", file, "--expected-sha256", exported["sha256"], "--root", root)
        assert report["registered_replay"] == {"matched_tool_receipts": 2, "skipped_non_catalog_failures": 0}
        assert report["sha256"] == hash_bytes(raw) and report["status"] == status
        cases[status] = {"events": report["events"], "tool_receipts": report["tool_receipts"],
                         "references": report["references"], "registered_replay": report["registered_replay"],
                         "credential_not_exported": True, "journal_unchanged": True}
        if status == "partial_answer":
            cases[status]["controls"] = reject_tampering(root, scratch, bundle, report["sha256"])
            legacy = scratch / "legacy.sqlite"
            shutil.copyfile(journal, legacy)
            with closing(sqlite3.connect(legacy)) as connection, connection:
                connection.execute("DROP TABLE terminal_receipt")
            legacy_output = scratch / "legacy.json"
            message = command("agent.task_evidence", "export", "--journal", legacy, "--output", legacy_output, expected=2)
            assert "no verified terminal event receipt" in message and not legacy_output.exists()
            cases[status]["controls"]["legacy_without_receipt_rejected"] = True
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    with TemporaryDirectory(prefix="profiler-task-evidence-") as directory, model_fixture() as (model_port, model):
        model["mode"] = "ready"
        scratch = Path(directory)
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
            REPO, scratch, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(model_port)),
        ):
            completed, token = run_tasks(client, scratch, port)
        cases = verify_offline(root, scratch, completed, token)
        assert not model["calls"]
    write_json(args.output, {"cases": cases, "service_stopped_before_export": True, "model_calls": 0, "new_gpu_samples": 0})


if __name__ == "__main__":
    main()
