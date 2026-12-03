"""Measure exact per-run Trace evidence on the same public development questions."""

import argparse
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.claim_verification import trace_artifacts, trace_measurements
from agent.eval_freeze import Case, Label
from agent.evaluate_answers import run_case, score
from agent.evidence import EvidenceCatalog
from agent.model_outage_probe import RUN, service
from agent.model_retry_probe import wait_for
from agent.observability import ReplayError, replay
from agent.ollama_local import Ollama
from agent.release_evaluation import audit_answer
from agent.reviewer_preflight import comparison_label_issues
from agent.runtime import Budget, ToolTransport, run as run_query
from agent.runtime_tools import dispatch, failure
from agent.trace_requests import trace_pair


SECOND = RUN.split("/", 1)[0] + "/048-encoder-b8-s32-profile-w100-p0"
NO_TRACE = RUN.split("/", 1)[0] + "/045-encoder-b1-s512-precision-w100-p0"
SCENARIOS = {
    "count-both": (f"For traces {RUN} and {SECOND}, report only the kernel event count for each.",
                   (RUN, SECOND), ("kernel_events",)),
    "different-order-two-fields": (f"Trace {SECOND} 与 {RUN}，请分别给出 Kernel 事件数和区间并集。",
                                   (SECOND, RUN), ("kernel_events", "kernel_union_us")),
    "one-summary-missing": (f"For traces {RUN} and {NO_TRACE}, report only the kernel event count for each.",
                            (RUN, NO_TRACE), ("kernel_events",)),
}


class NoGeneration:
    def chat(self, *_args, **_kwargs):
        raise AssertionError("A fully scoped deterministic evidence lookup requested model generation")


def truth(catalog, runs, fields):
    available, missing = {}, {}
    for run in runs:
        reply = dispatch(catalog, None, "summarize_trace", {"run_id": run})
        if reply.status == "error":
            assert reply.error.code == "evidence_unavailable"
            missing[run] = reply.error.code
            continue
        metrics, _ = trace_measurements(reply.data)
        selected = [row for row in metrics if row["field"] in fields]
        assert set(fields) == {row["field"] for row in selected}
        required = {f"{run}/{file}" for file in trace_artifacts(run)}
        assert required <= {row.source_id for row in reply.sources}
        available[run] = {"metrics": selected, "sources": sorted(required)}
    return available, missing


def check(result, expected, missing):
    answer = result.get("answer") or {}
    rows = answer.get("claims", [])
    references = {row["id"]: row["source_id"] for row in answer.get("references", [])}
    measured = [{"run_id": row["claim"].get("run_id"), "metrics": row.get("trace_metrics"),
                 "sources": sorted(references[ref] for ref in row["citations"])} for row in rows
                if row["claim"]["kind"] == "trace_summary"]
    expected_rows = [{"run_id": run, **details} for run, details in expected.items()]
    outcome = "partial_answer" if missing else "answered"
    ordered = lambda items: sorted(items, key=lambda row: row["run_id"])
    return {"stop_reason": result["stop_reason"], "expected_status": outcome,
            "requested_run_and_field_claims_match": ordered(measured) == ordered(expected_rows) and len(rows) == len(measured),
            "pass": (result["stop_reason"] == answer.get("status") == outcome
                     and ordered(measured) == ordered(expected_rows) and len(rows) == len(measured)),
            "actual_claim_runs": [row["run_id"] for row in measured],
            "actual_fields": [row["field"] for claim in measured for row in claim["metrics"]],
            "tool_calls": result["tool_calls"], "model_generations": sum(row["event"] == "model" for row in result["trace"])}


def paired_label(case, expected, missing):
    return Label(id=case.id, outcome="partial_answer" if missing else "answered", exact_trace_fields=True,
                 source_ids=[source for details in expected.values() for source in details["sources"]],
                 trace_numbers=[{**metric, "run_id": run} for run, details in expected.items() for metric in details["metrics"]],
                 trace_pair_gaps=[{"run_id": run, "error": reason} for run, reason in missing.items()],
                 reviewer_checks=["Check the metric and the cited Trace artifacts for each exact run."])


def verify_rejections(result):
    altered = json.loads(json.dumps(result))
    claims = altered["answer"]["claims"]
    if len(claims) == 2:
        claims[0]["trace_metrics"], claims[1]["trace_metrics"] = claims[1]["trace_metrics"], claims[0]["trace_metrics"]
    else:
        altered["answer"]["refusal_evidence"]["trace_gaps"][0]["trace_index"] = 0
    try:
        replay(altered, require_references=True)
    except ReplayError:
        return
    raise AssertionError("Modified Trace pairing passed offline replay")


def verify_degraded(question, transport):
    def execute(adapter, budget=None):
        return run_query(question, NoGeneration(), adapter, budget=budget, required_sources=["experiment"],
                         verify_claims=True, grounded_diagnostics=True)

    class MissingResponse:
        def invoke(self, name, arguments, timeout):
            if arguments.get("run_id") == SECOND:
                return failure("tool_timeout", "Injected timeout")
            return transport.invoke(name, arguments, timeout)

    transient = execute(MissingResponse())
    assert transient["stop_reason"] == "insufficient_evidence" and not transient["answer"].get("refusal_evidence")
    limited = execute(transport, Budget(max_tools=1))
    assert limited["stop_reason"] == "tool_budget_exhausted" and limited["tool_calls"] == 0


def verify_http(root, catalog, receipts):
    with TemporaryDirectory(prefix="profiler-paired-trace-") as folder, socket.socket() as unused_model:
        unused_model.bind(("127.0.0.1", 0))
        model_port = unused_model.getsockname()[1]
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
            Path(__file__).resolve().parents[2], Path(folder), client, port, None, model_port, root,
            root / "evidence.sqlite", root / "corpus.sqlite", options=("--model-port", str(model_port)),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {token}"
            reports = {}
            for name, (question, runs, fields) in SCENARIOS.items():
                expected, missing = truth(catalog, runs, fields)
                spec = {"question": question, "required_sources": ["experiment"]}
                task = client.post("/v1/tasks", json={"request_id": name, "spec": spec}).raise_for_status().json()["task_id"]
                assert client.post(f"/v1/tasks/{task}/resume").raise_for_status().json()["scheduled"]
                saved = wait_for(client, task, "finished")
                assert check(saved["result"], expected, missing)["pass"]
                assert saved["result"]["answer"] == receipts[name]["result"]["answer"]
                assert sum(event["kind"] == "tool" for event in saved["events"]) == 2
                reports[name] = saved
            return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--require-passing", action="store_true")
    parser.add_argument("--service", action="store_true", help="Also rehearse accepted tasks through HTTP and SSE")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    catalog, transport = EvidenceCatalog(root, db), ToolTransport(root, db, corpus)
    adapter = Ollama(output_tokens=850) if args.live else NoGeneration()
    identity = adapter.admit(8) if args.live else None
    audited, receipts = {}, {}
    for name, (question, runs, fields) in SCENARIOS.items():
        case = Case(id=name, question=question, required_sources=["experiment"],
                    leakage_groups=["template:explicit-paired-trace", "experiment:3090-round02-encoder-traces"])
        expected, missing = truth(catalog, runs, fields)
        result = run_case(case, "agent_trace_documents", adapter, transport, None)
        comparison = check(result, expected, missing)
        if args.require_passing:
            assert comparison["pass"], (name, comparison)
            replay(result, require_references=True)
            audit_answer(result)
            verify_rejections(result)
            label = paired_label(case, expected, missing)
            assert score(label, result)["deterministic_gate"]
            assert not comparison_label_issues(catalog, case, label, corpus=corpus)
            fixed = run_case(case, "workflow_registered_candidates", NoGeneration(), transport, None)
            assert check(fixed, expected, missing)["pass"]
            assert score(label, fixed)["deterministic_gate"]
            assert fixed["answer"] == result["answer"]
        audited[name] = comparison
        receipts[name] = {"result": result, "expected": expected, "missing": missing}
    summary = {"cases": audited, "passed": sum(row["pass"] for row in audited.values()), "new_gpu_samples": 0}
    if args.require_passing:
        question = SCENARIOS["count-both"][0]
        for unsupported in (question.replace("for each.", "for each and estimate the speedup."),
                            question.replace("count", "count and energy per token"), question.replace(SECOND, RUN)):
            assert not trace_pair(unsupported, None, {"experiment"}, 8, {"summarize_trace"})
        assert not trace_pair(question, None, {"experiment"}, 1, {"summarize_trace"})
        verify_degraded(question, transport)
        summary.update(fixed_workflow_parity=True, exact_fields_and_gap_preflight=True,
                       altered_receipts_rejected=True, unsupported_requests_not_prefetched=True,
                       transient_timeout_and_short_budget_handled=True)
    if args.service:
        receipts["http"] = verify_http(root, catalog, receipts)
        summary["http_sse_cases"] = len(receipts["http"])
    if identity:
        summary["model_identity"] = identity
    if args.raw_output:
        write_json(args.raw_output, receipts)
    write_json(args.output, summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
