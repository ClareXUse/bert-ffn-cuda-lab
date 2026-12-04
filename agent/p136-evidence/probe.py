"""Compare public replay with the verified terminal task and archived raw evaluation inputs."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.eval_freeze import Label, hash_bytes
from agent.evaluate_answers import REFUSAL_TERMINAL_VERSION, score
from agent.evaluation_snapshot import encode
from agent.observability import replay
from agent.task_evidence import verify_bytes
from agent.task_store import TaskSpec, TaskStore


CASES = (
    ("tool-budget", "135", "after", "tool-budget-spent"),
    ("context-budget", "135", "after", "context-after-tool"),
    ("time-budget", "131", "after", "model-deadline"),
    ("tool-timeout", "132", "after", "single-timeout"),
    ("registered-refusal", "131", "after", "registered-refusal"),
    ("answered-recovery", "132", "after", "alternate-query"),
    ("historical-budget", "135", "before", "tool-budget-spent"),
)


def invoke(folder, name, raw, *, checkout, expects_output=False):
    request, output = [folder / f"{name}-{kind}.json" for kind in ("input", "output")]
    request.write_bytes(raw)
    result = subprocess.run([sys.executable, "-m", "agent.observability",
                             "--receipt", str(request), "--output", str(output)],
                            cwd=checkout, capture_output=True, timeout=25)
    expected = 0 if expects_output else 2
    if result.returncode != expected and expects_output:
        raise AssertionError((name, result.returncode, result.stderr.decode(errors="replace")))
    if not output.exists():
        assert result.returncode != 0
        return result.returncode, None, result.stderr.decode(errors="replace")
    assert result.returncode == 0
    return result.returncode, json.loads(output.read_bytes()), ""


def archived_bundle(round_number, kind, case):
    path = REPO / "agent" / f"p{round_number}-evidence" / f"{kind}-windows.json"
    receipt = json.loads(path.read_bytes())["cases"][case]
    return encode(receipt["bundle"]) + b"\n"


def verdict(code, public):
    if not public:
        return {"exit": code}
    out = public["outcome"]
    return {"exit": code, "status": out["status"], "reason": out["stop_reason"],
            "answer_status": out.get("answer_status"), "category": out["failure_category"],
            "scope": public.get("trace_scope"), "verified_events": public.get("terminal_events_verified", False),
            "tool_calls": public["metrics"]["tool_calls"] if public["metrics"] is not None else None,
            "citations": len(out["citations"])}


def check_store(folder, checkout, *, baseline):
    clock = [10.0]
    database = folder / "store.sqlite"
    store = TaskStore(database, clock=lambda: clock[0])
    owner = store.new_session()
    task = store.create(owner, TaskSpec(question="Private verification request"), "queue-case")["task_id"]
    store.enqueue(owner, task, limit=1, queue_wait_seconds=1)
    clock[0] += 2
    assert store.expire_queued() == 1

    def run(token, filename):
        destination = folder / filename
        command = [sys.executable, "-m", "agent.observability", "--store", str(database),
                   "--task-id", task, "--output", str(destination)]
        result = subprocess.run(command, cwd=checkout, capture_output=True, timeout=25,
                                env={**os.environ, "PROFILER_SESSION_TOKEN": token})
        return result, json.loads(destination.read_bytes()) if destination.exists() else None

    own, report = run(owner, "queue-expiry.json")
    unauthorized, leaked = run(store.new_session(), "inaccessible.json")
    assert unauthorized.returncode == 2 and leaked is None and task.encode() not in unauthorized.stderr
    if not baseline:
        assert own.returncode == 0 and report["outcome"]["status"] == "failed"
        assert report["outcome"]["stop_reason"] == "queue_wait_timeout" and report["trace_scope"] == "unavailable"
        assert report["metrics"] is None and not report["steps"]
    return {"owner": verdict(own.returncode, report), "other_session_exit": unauthorized.returncode}


def exercise(compact, *, baseline, checkout):
    rows, controls = {}, {}
    with TemporaryDirectory(prefix="profiler-terminal-replay-") as temp:
        folder = Path(temp)
        bundles = {name: archived_bundle(round_number, kind, case) for name, round_number, kind, case in CASES}
        for name in ("retry_exhausted", "cancel_before_start", "cancel_during_retry", "model_http_failure"):
            bundles[name] = (compact / f"{name}.json").read_bytes()
        for name, raw in bundles.items():
            payload, audit = verify_bytes(raw)
            task = payload["task"]
            view = {"task": task, "cursor": payload["event_receipt"]["cursor"]}
            cli, reported, _ = invoke(folder, name, encode(view), checkout=checkout, expects_output=not baseline)
            code, portable, _ = invoke(folder, name + "-bundle", raw, checkout=checkout, expects_output=not baseline)
            direct, direct_report, _ = invoke(folder, name + "-http", encode(task), checkout=checkout,
                                              expects_output=not baseline)
            row = {"task": task["status"], "cli": verdict(cli, reported), "bundle": verdict(code, portable),
                   "http": verdict(direct, direct_report)}
            if not baseline:
                assert reported == direct_report
                assert reported["task_id"] == portable["task_id"] == task["task_id"]
                assert row["cli"]["status"] == row["bundle"]["status"] == task["status"], (name, row)
                assert row["cli"]["reason"] == row["bundle"]["reason"] == task["result"]["stop_reason"], (name, row)
                assert reported["outcome"] == portable["outcome"] and reported["steps"] == portable["steps"]
                assert reported["metrics"] == portable["metrics"]
                assert "terminal_events_verified" not in reported and portable["terminal_events_verified"] is True
                assert portable["trace_scope"] == ("unavailable" if not audit.get("trace_available", "trace" in task["result"])
                                                  else "runtime" if "question" in task["result"] else "checkpoint")
                if portable["metrics"] is None:
                    assert portable["trace_scope"] == "unavailable" and not portable["steps"]
                else:
                    assert portable["metrics"]["tool_calls"] == audit["tool_receipts"]
                for value in (task["result"].get("question"), task["result"].get("answer", {})):
                    sensitive = value.get("answer") if isinstance(value, dict) else value
                    if sensitive and len(sensitive) > 30:
                        assert sensitive not in json.dumps(portable, ensure_ascii=False)
            rows[name] = row

        budget = json.loads(bundles["tool-budget"])
        result = budget["payload"]["task"]["result"]
        code, raw_report, _ = invoke(folder, "raw-runtime", encode(result), checkout=checkout, expects_output=True)
        assert raw_report == json.loads(json.dumps(replay(result)))
        assert code == 0 and raw_report["outcome"]["status"] == "insufficient_evidence"
        label = Label(id="refusal", outcome="insufficient_evidence", reviewer_checks=["Check the evidence gap."])
        scored = score(label, result, evaluator_version=REFUSAL_TERMINAL_VERSION)
        assert not scored["deterministic_gate"] and scored["refusal_blocking_terminal"] == "tool_budget_exhausted"
        controls["historical_raw_and_current_scoring_preserved"] = True
        if not baseline:
            modified = deepcopy(budget["payload"]["task"])
            modified["status"] = "insufficient_evidence"
            assert invoke(folder, "changed-status", encode(modified), checkout=checkout)[0] == 2
            controls["relabeled_task_rejected"] = True
            modified = deepcopy(budget["payload"]["task"])
            modified["task_id"] = "sensitive-free-text-value"
            code, _, message = invoke(folder, "changed-id", encode(modified), checkout=checkout)
            assert code == 2 and modified["task_id"] not in message
            controls["malformed_identifier_redacted"] = True
            budget["payload"]["events"][-1]["detail"]["status"] = "answered"
            budget["payload_sha256"] = hash_bytes(encode(budget["payload"]))
            assert invoke(folder, "changed-portable-events", encode(budget) + b"\n", checkout=checkout)[0] == 2
            controls["inconsistent_events_rejected_with_recomputed_hash"] = True
            checkpoint = json.loads(bundles["retry_exhausted"])["payload"]["task"]
            checkpoint["result"]["tool_calls"] = 0
            assert invoke(folder, "changed-checkpoint-count", encode(checkpoint), checkout=checkout)[0] == 2
            controls["inconsistent_checkpoint_count_rejected"] = True
        store = check_store(folder, checkout, baseline=baseline)
    return {"cases": rows, "controls": controls, "store": store}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--checkout", default=REPO, type=Path)
    args = parser.parse_args()
    write_json(args.output, exercise(args.compact, baseline=args.baseline, checkout=args.checkout.resolve()))


if __name__ == "__main__":
    main()
