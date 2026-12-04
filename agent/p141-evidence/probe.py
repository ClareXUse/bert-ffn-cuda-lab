"""Validate explicit scope clarification through HTTP, the durable CLI and portable replay."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

import httpx

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.eval_freeze import hash_bytes
from agent.evaluation_snapshot import encode
from agent.model_outage_probe import service
from agent.observability import replay_task
from agent.task_evidence import export, verify_bytes
from agent.trace_documents import requested_document_versions
from live import specs


def reject_changed(payload):
    def replaced(text):
        text["task"]["result"]["answer"]["clarification"]["kind"] = "document_version"
        text["task"]["result"]["answer"]["clarification"]["requested"] = ["99.1"]

    def changed_message(text):
        text["task"]["result"]["answer"]["answer"] = "The request is satisfied."

    def removed(text):
        text["task"]["result"]["answer"].pop("clarification")

    def invalid_type(text):
        text["task"]["result"]["trace"][0]["scope_receipt_version"] = True

    edits = (replaced, changed_message, removed, invalid_type)
    for edit in edits:
        modified = deepcopy(payload)
        edit(modified)
        envelope = {"format": "profiler-task-evidence/1", "payload": modified,
                    "payload_sha256": hash_bytes(encode(modified))}
        try:
            verify_bytes(encode(envelope) + b"\n")
        except ValueError:
            continue
        raise AssertionError("An inconsistent clarification passed portable verification")
    return len(edits)


def run_http(root):
    cases = {}
    with TemporaryDirectory(prefix="profiler-scope-clarification-") as temp, socket.socket() as unavailable:
        directory = Path(temp)
        unavailable.bind(("127.0.0.1", 0))
        upstream = unavailable.getsockname()[1]
        with socket.socket() as private_port:
            private_port.bind(("127.0.0.1", 0))
            port = private_port.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
            REPO, directory, client, port, None, upstream, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(upstream)),
        ):
            owner = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = "Bearer " + owner
            for name, expected, settings in specs():
                if expected != "clarification":
                    continue
                spec_file, journal = directory / f"{name}.json", directory / f"{name}.sqlite"
                write_json(spec_file, settings)
                invocation = [sys.executable, "-m", "agent.task_client", "--spec", str(spec_file), "--journal",
                              str(journal), "--port", str(port)]
                called = subprocess.run(invocation, cwd=REPO, capture_output=True, timeout=35,
                                        env={**os.environ, "PROFILER_SESSION_TOKEN": owner, "PYTHONIOENCODING": "utf-8"})
                assert called.returncode == 0, (name, called.returncode, called.stderr.decode(errors="replace"))
                task = json.loads(called.stdout)["task"]
                response = client.get(f"/v1/tasks/{task['task_id']}").raise_for_status().json()
                assert response == task
                verified = directory / f"{name}-portable.json"
                exported = export(journal, verified)
                saved, audit = verify_bytes(verified.read_bytes(), expected_sha256=exported["sha256"], root=root)
                result = task["result"]
                receipt = result["answer"]["clarification"]
                assert saved["task"] == response and audit["clarification_kind"] == receipt["kind"]
                assert audit["status"] == "insufficient_evidence" and audit["tool_receipts"] == 0
                assert audit["registered_replay"]["matched_tool_receipts"] == 0
                assert saved["events"][-1]["detail"] == {"status": "insufficient_evidence", "reason": "insufficient_evidence"}
                public = replay_task(task)
                assert public["metrics"]["model_calls"] == public["metrics"]["tool_calls"] == 0
                assert public["outcome"]["clarification_kind"] == receipt["kind"] and "clarification" not in public["outcome"]
                cases[name] = {"terminal": task["status"], "clarification": receipt, "tool_calls": 0, "model_calls": 0,
                               "cli_exit": called.returncode, "mutations_rejected": reject_changed(saved)}
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for title, result in (
        ("Compare PyTorch versions 2.5 and 2.7.", ("2.5", "2.7")),
        ("Use PyTorch 2.7, rather than PyTorch 2.5.", ("2.7",)),
        ("Does PyTorch 2.7 distinguish 2.2 ms from 2.5 ms?", ("2.7",)),
        ("Is this code synced with PyTorch 2.5?", ("2.5",)),
    ):
        assert requested_document_versions(title, {"official_docs"}) == result
    assert not requested_document_versions("This experiment used PyTorch 2.5.", {"experiment"})
    write_json(args.output, {"cases": run_http(args.root.resolve(strict=True)), "version_wordings": 5,
                             "model_endpoint_started": False, "new_gpu_samples": 0})


if __name__ == "__main__":
    main()
