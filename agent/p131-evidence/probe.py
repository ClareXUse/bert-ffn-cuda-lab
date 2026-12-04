"""Observe durable deadline and evidence-refusal semantics through the real client and API."""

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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.evidence_dispatch_probe import slow_model, specification
from agent.eval_freeze import hash_bytes
from agent.evaluation_snapshot import encode
from agent.model_outage_probe import service
from agent.task_evidence import FAILURE_FORMAT, FORMAT, export, verify_bytes, verify_payload


SLOW_TOOL_BOOTSTRAP = """
from pathlib import Path
import sys
from agent.runtime import ToolTransport
from agent.service import main

stall = Path({flag!r})
execute = ToolTransport._execute

def slow_tool(command, request, timeout):
    if stall.is_file():
        command = [sys.executable, "-c", "import time; time.sleep(4)"]
    return execute(command, request, timeout)

ToolTransport._execute = staticmethod(slow_tool)
main()
"""


def run_client(*args, token, expected):
    env = {**os.environ, "PROFILER_SESSION_TOKEN": token, "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run([sys.executable, "-m", "agent.task_client", *map(str, args)], env=env, cwd=REPO,
                            capture_output=True, encoding="utf-8", timeout=30, check=False)
    if result.returncode != expected:
        raise RuntimeError(f"The task client exited with {result.returncode}, expected {expected}: {result.stderr}")
    return {"exit_code": result.returncode, "task": json.loads(result.stdout)["task"]}


def capture(spec, folder, name, client, port, token, baseline):
    expired = name != "registered-refusal"
    status = "failed" if expired and not baseline else "insufficient_evidence"
    reason = "time_budget_exhausted" if expired else "insufficient_evidence"
    expected_exit = 4 if status == "failed" else 0
    journal, path = folder / f"{name}.sqlite", folder / f"{name}.json"
    spec_file = folder / f"{name}-spec.json"
    write_json(spec_file, spec)
    cli = run_client("--journal", journal, "--port", port, "--spec", spec_file,
                     token=token, expected=expected_exit)
    task = cli["task"]
    assert (task["status"], task["result"]["stop_reason"]) == (status, reason), task
    task_url = f"/v1/tasks/{task['task_id']}"
    assert client.get(task_url).raise_for_status().json() == task
    saved = export(journal, path)
    raw = path.read_bytes()
    bundle = json.loads(raw)
    assert bundle["payload"]["task"] == task and token.encode() not in raw
    assert bundle["format"] == (FAILURE_FORMAT if status == "failed" else FORMAT)
    assert bundle["payload"]["events"][-1]["detail"] == {"status": status, "reason": reason}
    resume = client.post(f"{task_url}/resume").raise_for_status().json()
    if status == "failed":
        assert resume["scheduled"] is False and resume["status"] == status
    return {"cli_exit": cli["exit_code"], "resume_scheduled": resume["scheduled"],
            "receipt_sha256": saved["sha256"], "bundle": bundle}


def reject_changed_deadline(task, root):
    original = task["bundle"]["payload"]
    changed = deepcopy(original)
    changed["task"]["result"]["elapsed_seconds"] = changed["spec"]["budget"]["total_seconds"] * .5
    try:
        verify_payload(changed, root=root)
    except ValueError as exc:
        assert "execution deadline" in str(exc)
    else:
        raise AssertionError("An unexpired execution deadline was accepted")


def exercise(root, *, baseline, legacy):
    specs = specification()
    specs["stalled"]["budget"] = {"total_seconds": 2.5, "model_timeout": 10.0, "model_retries": 0}
    specs["evidence-sm"]["budget"] = {"total_seconds": .3, "tool_timeout": 8.0}
    names = {"model-deadline": specs["stalled"], "tool-deadline": specs["evidence-sm"],
             "registered-refusal": {"question": specs["evidence-sm"]["question"]}}
    recorded = {}
    with TemporaryDirectory(prefix="profiler-p131-") as temp, slow_model() as (upstream, entered, release, calls):
        folder = Path(temp)
        slow_tool = folder / "stall-tool"
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client, service(
            REPO, folder, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(upstream), "--no-separate-evidence-worker"),
            bootstrap=SLOW_TOOL_BOOTSTRAP.format(flag=str(slow_tool)),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {token}"
            for name, spec in names.items():
                if name == "tool-deadline":
                    slow_tool.touch()
                try:
                    recorded[name] = capture(spec, folder, name, client, port, token, baseline)
                finally:
                    slow_tool.unlink(missing_ok=True)
            assert entered.is_set() and calls == ["stalled"], calls
            release.set()
    # The service is gone. Verify separately against the rebuilt catalog.
    for name, task in recorded.items():
        raw = encode(task["bundle"]) + b"\n"
        _, checked = verify_bytes(raw, expected_sha256=task["receipt_sha256"], root=root)
        audit = checked["registered_replay"]
        assert checked["tool_receipts"] == 1, checked
        assert audit["matched_tool_receipts"] == (0 if name == "tool-deadline" else 1), checked
        tool = next(row for row in task["bundle"]["payload"]["task"]["result"]["trace"] if row["event"] == "tool")
        if name == "tool-deadline":
            assert tool["result"]["error"]["code"] == "tool_timeout", tool
        elif name == "registered-refusal":
            result = task["bundle"]["payload"]["task"]["result"]
            proof = result["answer"]["refusal_evidence"]
            assert proof["code"] == "requested_trace_measurement_unavailable" and proof["missing_metrics"] == ["sm_occupancy"]
        task["offline"] = {key: value for key, value in checked.items() if key not in {"task_id", "sha256", "event_cursor"}}
        if not baseline and name != "registered-refusal":
            reject_changed_deadline(task, root)
    if legacy:
        data = json.loads(legacy.read_bytes())
        for name in ("model-deadline", "tool-deadline"):
            task = data["cases"][name]
            raw = encode(task["bundle"]) + b"\n"
            _, checked = verify_bytes(raw, expected_sha256=task["receipt_sha256"], root=root)
            assert checked["status"] == "insufficient_evidence"
    return {"cases": recorded, "legacy_receipt_verified": legacy is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--legacy", type=Path)
    args = parser.parse_args()
    write_json(args.output, exercise(args.root.resolve(strict=True), baseline=args.baseline, legacy=args.legacy))


if __name__ == "__main__":
    main()
