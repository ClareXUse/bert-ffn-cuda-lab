"""Check operational tool failures and successful recovery through HTTP and the task journal."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.evaluation_snapshot import encode
from agent.model_outage_probe import RUN, service
from agent.ollama_local import DEFAULT_DIGEST, DEFAULT_MODEL
from agent.task_evidence import FAILURE_FORMAT, FORMAT, export, verify_bytes, verify_payload

SECOND = RUN.split("/", 1)[0] + "/048-encoder-b8-s32-profile-w100-p0"
MISSING = f"For profiler trace {RUN}, report the measured SM occupancy."
RECOVERY = "According to the PyTorch 2.7 profiler API, which activity values request CPU activity and CUDA kernel activity?"
TOOL_BOOTSTRAP = """
from pathlib import Path
import sys
from agent.runtime import ToolTransport
from agent.runtime_tools import failure
from agent.service import main

mode_file = Path({flag!r})
execute = ToolTransport._execute

def fault_tool(command, request, timeout):
    mode = mode_file.read_text().strip()
    args = request["arguments"]
    if mode == "timeout" or args.get("query") == "fault-injection-probe":
        command = [sys.executable, "-c", "import time; time.sleep(5)"]
    elif mode == "crash" and args.get("run_id") == {second!r}:
        command = [sys.executable, "-c", "raise SystemExit(7)"]
    elif mode == "busy":
        return failure("tool_busy", "All tool slots are busy; retry shortly")
    return execute(command, request, timeout)

ToolTransport._execute = staticmethod(fault_tool)
main()
"""


@contextmanager
def scripted_recovery():
    calls = []
    metadata = {
        "/api/ps": {"models": []},
        "/api/version": {"version": "tool-recovery-fixture"},
        "/api/tags": {"models": [{
            "name": DEFAULT_MODEL, "digest": DEFAULT_DIGEST,
            "details": {"format": "gguf", "quantization_level": "Q4_K_M"},
        }]},
        "/api/show": {"capabilities": ["tools"]},
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, data):
            raw = json.dumps(data).encode()
            self.send_response(200 if data else 404)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.respond(metadata.get(self.path))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/api/chat":
                return self.respond(metadata.get(self.path))
            if body["messages"][1]["content"] != RECOVERY:
                return self.respond(None)
            completed = sum(row["role"] == "tool" for row in body["messages"])
            calls.append(completed)
            if completed < 2:
                query = ("fault-injection-probe", "profiler activity groups")[completed]
                message = {"role": "assistant", "tool_calls": [{"function": {"name": "search_docs",
                           "arguments": {"kind": "official_docs", "version": "2.7", "query": query}}}]}
            else:
                claim = {"kind": "documentation", "fact": "profiler_activity_selection",
                         "version": "2.7", "citations": ["E2"]}
                message = {"role": "assistant", "content": json.dumps({"status": "answered", "claims": [claim]})}
            self.respond({"message": message, "eval_count": 1, "prompt_eval_count": 1})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server.server_port, calls
        finally:
            server.shutdown()
            worker.join()


CASES = {
    "single-timeout": (MISSING, "timeout", "tool_timeout", 1, 0),
    "second-tool-crash": (f"For traces {RUN} and {SECOND}, report only the kernel event count for each.",
                          "crash", "tool_failed", 2, 1),
    "worker-busy": (MISSING, "busy", "tool_busy", 1, 0),
    "registered-refusal": (MISSING, "ready", "insufficient_evidence", 1, 1),
    "alternate-query": (RECOVERY, "ready", "answered", 2, 1),
}


def capture(name, case, folder, token, port, *, baseline):
    question, _, reason, _, _ = case
    operational = reason in {"tool_timeout", "tool_failed", "tool_busy"}
    if baseline and operational:
        reason = "insufficient_evidence"
    status = "failed" if operational and not baseline else reason
    spec = {"question": question, "budget": {"total_seconds": 9.0, "tool_timeout": .7, "model_retries": 0}}
    if name == "alternate-query":
        spec.update(required_sources=["official_docs"], docs_version="2.7")
    else:
        spec["required_sources"] = ["experiment"]
    spec_path, journal = folder / "spec.json", folder / f"{name}.sqlite"
    spec_path.write_bytes(encode(spec))
    command = [sys.executable, "-m", "agent.task_client", "--journal", str(journal), "--port", str(port),
               "--spec", str(spec_path)]
    run = subprocess.run(command, cwd=REPO, env={**os.environ, "PROFILER_SESSION_TOKEN": token,
                         "PYTHONIOENCODING": "utf-8"}, capture_output=True, encoding="utf-8", timeout=30, check=False)
    expected_exit = 4 if status == "failed" else 0
    assert run.returncode == expected_exit, (run.returncode, expected_exit, run.stderr, run.stdout)
    task = json.loads(run.stdout)["task"]
    assert (task["status"], task["result"]["stop_reason"]) == (status, reason), task
    destination = folder / f"{name}.json"
    exported = export(journal, destination)
    raw = destination.read_bytes()
    assert token.encode() not in raw
    bundle = json.loads(raw)
    assert bundle["format"] == (FAILURE_FORMAT if status == "failed" else FORMAT)
    return {"cli_exit": run.returncode, "receipt_sha256": exported["sha256"], "bundle": bundle}


def recheck(case, artifact, root):
    _, _, expected, attempts, matched = case
    bundle = artifact["bundle"]
    payload, audit = verify_bytes(encode(bundle) + b"\n", expected_sha256=artifact["receipt_sha256"], root=root)
    task = payload["task"]
    answer = task["result"]["answer"]
    assert audit["tool_receipts"] == attempts and audit["registered_replay"]["matched_tool_receipts"] == matched, audit
    if task["status"] == "failed":
        witness = answer["tool_failure"]
        assert witness["code"] == expected and not answer.get("refusal_evidence") and not answer["claims"]
        assert task["result"]["elapsed_seconds"] < task["result"]["budget"]["total_seconds"]
        for edit in ("pointer", "reason"):
            changed = deepcopy(payload)
            result = changed["task"]["result"]
            if edit == "pointer":
                result["answer"]["tool_failure"]["trace_index"] = attempts + 8
            else:
                result["stop_reason"] = "tool_timeout" if expected != "tool_timeout" else "tool_failed"
                changed["events"][-1]["detail"]["reason"] = result["stop_reason"]
            try:
                verify_payload(changed, root=root)
            except ValueError as exc:
                assert "unresolved tool receipt" in str(exc), exc
            else:
                raise AssertionError("Offline replay accepted an incorrect tool failure")
    elif expected == "answered":
        assert answer["claims"][0]["claim"]["fact"] == "profiler_activity_selection"
        assert len(answer["references"]) == 1 and "tool_failure" not in answer
    elif expected == "insufficient_evidence":
        assert answer["refusal_evidence"]["missing_metrics"] == ["sm_occupancy"]
    artifact["offline"] = {key: value for key, value in audit.items()
                            if key not in {"task_id", "sha256", "event_cursor"}}


def exercise(root, *, baseline, legacy):
    cases = {}
    with TemporaryDirectory(prefix="profiler-tool-failure-") as scratch, scripted_recovery() as (upstream, calls):
        folder = Path(scratch)
        mode_path = folder / "tool-mode"
        mode_path.write_text("ready", encoding="ascii")
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client, service(
            REPO, folder, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(upstream), "--no-separate-evidence-worker"),
            bootstrap=TOOL_BOOTSTRAP.format(flag=str(mode_path), second=SECOND),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            for name, case in CASES.items():
                mode_path.write_text(case[1], encoding="ascii")
                cases[name] = capture(name, case, folder, token, port, baseline=baseline)
        assert calls == [0, 1, 2], calls
    for name, case in CASES.items():
        recheck(case, cases[name], root)
    if legacy:
        before = json.loads(legacy.read_bytes())["cases"]
        for name in ("single-timeout", "second-tool-crash", "worker-busy"):
            old = before[name]
            _, audit = verify_bytes(encode(old["bundle"]) + b"\n", expected_sha256=old["receipt_sha256"], root=root)
            assert audit["status"] == "insufficient_evidence"
    return {"cases": cases, "legacy_receipts_verified": legacy is not None}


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
