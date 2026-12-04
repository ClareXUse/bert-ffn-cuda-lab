"""Rehearse budget exhaustion through HTTP, the CLI and offline evidence export."""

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
PARTS = f"For traces {RUN} and {SECOND}, report only the kernel event count for each."
DOCS = "According to PyTorch 2.7, how does torch.profiler.schedule use skip_first_wait?"
MULTI = "Look for a registered trace and the official documentation. Audit both sources."
RERENDER = DOCS + " Retrieve the supporting documentation first."
CONTROL = DOCS + " Retrieve exactly one batch of supporting documentation."
QUERIES = {
    "paired-preflight": (PARTS, {"required_sources": ["experiment"], "budget": {"max_tools": 1}},
                         "tool_budget_exhausted", 0),
    "tool-budget-spent": (MULTI, {"budget": {"max_tools": 1}}, "tool_budget_exhausted", 1),
    "context-before-call": (DOCS, {"required_sources": ["official_docs"], "docs_version": "2.7",
                                   "budget": {"context_bytes": 4000}}, "context_budget_exhausted", 0),
    "context-after-tool": (RERENDER, {"required_sources": ["official_docs"], "docs_version": "2.7"},
                          "context_budget_exhausted", 1),
    "answer-at-tool-limit": (CONTROL, {"required_sources": ["official_docs"], "docs_version": "2.7",
                                       "budget": {"max_tools": 1}}, "answered", 1),
}


@contextmanager
def model_fixture():
    seen = []
    doc = {"function": {"name": "search_docs", "arguments": {
        "query": "torch.profiler.schedule skip_first_wait", "kind": "official_docs", "version": "2.7", "limit": 2,
    }}}
    trace = {"function": {"name": "summarize_trace", "arguments": {"run_id": RUN}}}
    meta = {
        "/api/ps": {"models": []}, "/api/version": {"version": "budget-receipt-fixture"},
        "/api/tags": {"models": [{"name": DEFAULT_MODEL, "digest": DEFAULT_DIGEST,
                                 "details": {"format": "gguf", "quantization_level": "Q4_K_M"}}]},
        "/api/show": {"capabilities": ["tools"]},
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, value):
            raw = json.dumps(value).encode()
            self.send_response(200 if value else 404)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.reply(meta.get(self.path))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/api/chat":
                self.reply(meta.get(self.path))
                return
            question = body["messages"][1]["content"]
            seen.append(question)
            reply_count = sum(row["role"] == "tool" for row in body["messages"])
            if question == MULTI and reply_count == 0:
                completion = {"tool_calls": [trace, doc]}
            elif question in {RERENDER, CONTROL} and reply_count == 0:
                completion = {"tool_calls": [doc]}
            elif question in {RERENDER, CONTROL} and reply_count == 1:
                completion = {"content": json.dumps({"status": "answered", "claims": [{
                    "kind": "documentation", "fact": "profiler_schedule_steps", "version": "2.7", "citations": ["E1"],
                }]})}
            else:
                self.reply(None)
                return
            self.reply({"message": {"role": "assistant", **completion}, "prompt_eval_count": 1, "eval_count": 1})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server.server_port, seen
        finally:
            server.shutdown()
            worker.join()


def capture(client, folder, port, token, name, case, *, baseline):
    question, settings, reason, tool_count = case
    expected = "answered" if reason == "answered" else "insufficient_evidence" if baseline else "failed"
    spec_file = folder / f"{name}-spec.json"
    journal = folder / f"{name}.sqlite"
    write_json(spec_file, {"question": question, **settings})
    run = subprocess.run([sys.executable, "-m", "agent.task_client", "--spec", str(spec_file), "--journal", str(journal),
                          "--port", str(port)], cwd=REPO, env={**os.environ, "PROFILER_SESSION_TOKEN": token,
                          "PYTHONIOENCODING": "utf-8"}, capture_output=True, encoding="utf-8", timeout=35)
    assert run.returncode == (4 if expected == "failed" else 0), (name, run.returncode, run.stderr, run.stdout)
    task = json.loads(run.stdout)["task"]
    assert (task["status"], task["result"]["stop_reason"], task["result"]["tool_calls"]) == (expected, reason, tool_count), task
    path = f"/v1/tasks/{task['task_id']}"
    assert client.get(path).raise_for_status().json() == task
    destination = folder / f"{name}.json"
    saved = export(journal, destination)
    raw = destination.read_bytes()
    assert token.encode() not in raw
    bundle = json.loads(raw)
    assert bundle["format"] == (FAILURE_FORMAT if expected == "failed" else FORMAT)
    assert bundle["payload"]["events"][-1]["detail"] == {"status": expected, "reason": reason}
    scheduled = client.post(path + "/resume").raise_for_status().json()["scheduled"]
    if expected == "failed":
        assert scheduled is False
    return {"bundle": bundle, "receipt_sha256": saved["sha256"], "cli_exit": run.returncode,
            "resume_scheduled": scheduled}


def verify_case(root, key, receipt, baseline):
    payload, audit = verify_bytes(encode(receipt["bundle"]) + b"\n", expected_sha256=receipt["receipt_sha256"], root=root)
    matched = audit["registered_replay"]["matched_tool_receipts"]
    assert matched == int(key in {"tool-budget-spent", "context-after-tool", "answer-at-tool-limit"}), audit
    if key == "answer-at-tool-limit":
        assert payload["task"]["result"]["answer"]["claims"][0]["claim"]["fact"] == "profiler_schedule_steps"
    elif not baseline:
        last = payload["task"]["result"]["trace"][-1]
        assert last["event"] == "answer_check" and last["code"] == QUERIES[key][2]
        for change in ("limit", "count", "removed", "relabelled"):
            forged = deepcopy(payload)
            task = forged["task"]
            trace = task["result"]["trace"]
            witness = trace[-1]
            if change == "limit":
                witness["limit"] += 1
            elif change == "count":
                field = "message_bytes" if "message_bytes" in witness else "used"
                witness[field] += 1
            elif change == "removed":
                trace.pop()
            else:
                task["status"] = "insufficient_evidence"
                forged["events"][-1]["detail"]["status"] = "insufficient_evidence"
            try:
                verify_payload(forged, root=root)
            except ValueError as exc:
                assert "budget receipt" in str(exc) or "budget failure" in str(exc), exc
            else:
                raise AssertionError(f"Offline verification accepted an inconsistent budget receipt: {change}")
        receipt["alterations_rejected"] = 4
    return {key: value for key, value in audit.items() if key not in {"task_id", "sha256", "event_cursor"}}


def exercise(root, *, baseline, legacy):
    saved = {}
    with TemporaryDirectory(prefix="profiler-budget-receipt-") as temp, model_fixture() as (upstream, seen):
        folder = Path(temp)
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client, service(
            REPO, folder, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(upstream), "--no-separate-evidence-worker"),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {token}"
            question, settings, _, _ = QUERIES["context-after-tool"]
            control = capture(client, folder, port, token, "context-calibration",
                              (question, settings, "answered", 1), baseline=baseline)
            trace = control["bundle"]["payload"]["task"]["result"]["trace"]
            initial, followup = [event["context_bytes"] for event in trace if event["event"] == "model"]
            assert 4000 <= initial < followup <= 28000, (initial, followup)
            for key, case in QUERIES.items():
                if key == "context-after-tool":
                    _, _, reason, required_calls = case
                    case = (question, {**settings, "budget": {"context_bytes": initial}}, reason, required_calls)
                saved[key] = capture(client, folder, port, token, key, case, baseline=baseline)
        assert seen == [RERENDER, RERENDER, MULTI, RERENDER, CONTROL, CONTROL], seen
    for key, receipt in saved.items():
        receipt["offline"] = verify_case(root, key, receipt, baseline)
    if legacy is not None:
        archived = json.loads(legacy.read_bytes())["cases"]
        for key, receipt in archived.items():
            checked = verify_case(root, key, receipt, True)
            assert checked["status"] == ("answered" if key == "answer-at-tool-limit" else "insufficient_evidence")
    return {"cases": saved, "legacy_receipts_verified": legacy is not None}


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
