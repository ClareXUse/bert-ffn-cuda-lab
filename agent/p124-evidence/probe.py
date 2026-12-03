"""Audit different requested metrics from two registered Trace runs."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.claim_verification import trace_artifacts, trace_measurements
from agent.eval_freeze import Case, Label
from agent.evaluate_answers import RELEASE_AGENT, run_case, score
from agent.evidence import EvidenceCatalog
from agent.model_outage_probe import RUN, service
from agent.model_retry_probe import wait_for
from agent.observability import ReplayError, replay
from agent.ollama_local import Ollama
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_answer
from agent.reviewer_preflight import comparison_label_issues
from agent.runtime import ToolTransport
from agent.runtime_tools import dispatch
from agent.trace_requests import PARTIAL_ANSWER, TRACE_REFUSAL_CODE, trace_pair


SECOND = RUN.split("/", 1)[0] + "/048-encoder-b8-s32-profile-w100-p0"
NO_TRACE = RUN.split("/", 1)[0] + "/045-encoder-b1-s512-precision-w100-p0"
CASES = {
    "scoped-trace-two-en": (
        f"For trace {RUN}, report only the kernel event count; for trace {SECOND}, report the kernel interval union.",
        ((RUN, ("kernel_events",)), (SECOND, ("kernel_union_us",))),
    ),
    "scoped-trace-two-zh": (
        f"Trace {SECOND}，请给出 kernel 持续时间总和与区间并集。Trace {RUN}，请给出空档时长。",
        ((SECOND, ("kernel_duration_sum_us", "kernel_union_us")), (RUN, ("gaps_within_kernel_span_us",))),
    ),
    "scoped-trace-two-field-gaps": (
        f"For trace {RUN}, report kernel event count and SM occupancy; "
        f"for trace {SECOND}, report peak GPU memory.",
        ((RUN, ("kernel_events", "sm_occupancy")), (SECOND, ("peak_gpu_memory",))),
    ),
    "scoped-trace-two-missing-summary": (
        f"For trace {NO_TRACE}, report kernel interval union. For trace {RUN}, report kernel event count.",
        ((NO_TRACE, ("kernel_union_us",)), (RUN, ("kernel_events",))),
    ),
}


class NoGeneration:
    def chat(self, *_args, **_kwargs):
        raise AssertionError("The registered trace projections should not use a model")


def truth(catalog, case, scopes):
    claims, gaps, targets = {}, {}, []
    for run_id, fields in scopes:
        result = dispatch(catalog, None, "summarize_trace", {"run_id": run_id}).model_dump(mode="json")
        available = []
        if result["status"] == "ok":
            rows, digest = trace_measurements(result["data"])
            available = [row for row in rows if row["field"] in fields]
            if absent := set(fields) - {row["field"] for row in available}:
                gaps[run_id] = {"code": TRACE_REFUSAL_CODE, "missing_metrics": sorted(absent)}
                targets.append({"run_id": run_id, "missing_metrics": sorted(absent), "original_trace_sha256": digest})
        else:
            assert result["error"]["code"] == "evidence_unavailable"
            gaps[run_id] = {"code": "evidence_unavailable", "missing_metrics": sorted(fields)}
            targets.append({"run_id": run_id, "error": "evidence_unavailable"})
        if available:
            claims[run_id] = {"metrics": available, "sources": sorted(f"{run_id}/{file}" for file in trace_artifacts(run_id))}
    outcome = (PARTIAL_ANSWER if claims else "insufficient_evidence") if gaps else "answered"
    label = Label(id=case.id, outcome=outcome, exact_trace_fields=bool(claims),
                  source_ids=sorted({source for row in claims.values() for source in row["sources"]}),
                  trace_numbers=[{"run_id": run_id, **row} for run_id, claim in claims.items() for row in claim["metrics"]],
                  trace_pair_gaps=targets, reviewer_checks=["Check each run independently for exactly the fields requested."])
    return claims, gaps, label


def check(result, claims, gaps, outcome):
    answer = result["answer"]
    refs = {row["id"]: row["source_id"] for row in answer["references"]}
    traced = [row for row in answer["claims"] if row["claim"]["kind"] == "trace_summary"]
    observed = {row["claim"]["run_id"]: {"metrics": row["trace_metrics"],
                                        "sources": sorted(refs[ref] for ref in row["citations"])} for row in traced}
    proof = answer.get("refusal_evidence") or {}
    missing = {row["run_id"]: {key: row.get(key) for key in ("code", "missing_metrics")}
               for row in proof.get("trace_gaps", ())}
    pass_checks = {
        "exact_measurements_and_citations": observed == claims and len(traced) == len(answer["claims"]) == len(claims),
        "exact_gaps": missing == gaps,
        "exact_outcome": result["stop_reason"] == answer["status"] == outcome,
    }
    return {**pass_checks, "passed": all(pass_checks.values()),
            "observed_fields": {key: [row["field"] for row in val["metrics"]] for key, val in observed.items()},
            "answer_status": answer["status"], "stop_reason": result["stop_reason"],
            "tools": result["tool_calls"], "generations": sum(row["event"] == "model" for row in result["trace"])}


def verify_failures(receipts):
    first = deepcopy(receipts["scoped-trace-two-en"]["result"])
    claims = first["answer"]["claims"]
    claims[0]["trace_metrics"], claims[1]["trace_metrics"] = claims[1]["trace_metrics"], claims[0]["trace_metrics"]
    gap = deepcopy(receipts["scoped-trace-two-field-gaps"]["result"])
    gap["answer"]["refusal_evidence"]["trace_gaps"][1]["missing_metrics"] = ["sm_occupancy"]
    for altered in (first, gap):
        try:
            replay(altered, require_references=True)
        except ReplayError:
            continue
        raise AssertionError("An altered per-run metric or gap passed replay")


def verify_http(root, receipts):
    with TemporaryDirectory(prefix="profiler-distinct-traces-") as scratch, socket.socket() as model:
        model.bind(("127.0.0.1", 0))
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=8, trust_env=False) as client, service(
            REPO, Path(scratch), client, port, None, model.getsockname()[1], root,
            root / "evidence.sqlite", root / "corpus.sqlite", options=("--model-port", str(model.getsockname()[1])),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {token}"
            for name, (question, _) in CASES.items():
                spec = {"question": question, "required_sources": ["experiment"]}
                task = client.post("/v1/tasks", json={"request_id": name, "spec": spec}).raise_for_status().json()["task_id"]
                assert client.post(f"/v1/tasks/{task}/resume").raise_for_status().json()["scheduled"]
                saved = wait_for(client, task, "finished")
                assert saved["result"]["answer"] == receipts[name]["result"]["answer"]
                assert all(event["kind"] != "model" for event in saved["events"])
                assert sum(event["kind"] == "tool" for event in saved["events"]) == 2
                receipts[name]["http"] = saved


def exercise(root, *, baseline, verify_service):
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    catalog, transport = EvidenceCatalog(root, db), ToolTransport(root, db, corpus)
    registered = RegisteredReceiptReplay(root, db=db, corpus=corpus)
    receipts, reports, questions, labels = {}, {}, [], []
    model = Ollama(output_tokens=850) if baseline else NoGeneration()
    identity = model.admit(8) if baseline else None
    for name, (question, scopes) in CASES.items():
        case = Case(id=name, question=question, required_sources=["experiment"],
                    leakage_groups=["template:distinct-trace-field-requests", "experiment:3090-round02-encoder-traces"])
        claims, gaps, label = truth(catalog, case, scopes)
        result = run_case(case, RELEASE_AGENT, model, transport, None)
        report = check(result, claims, gaps, label.outcome)
        reports[name] = report
        receipts[name] = {"expected_claims": claims, "expected_gaps": gaps, "result": result}
        questions.append(case.model_dump(exclude_defaults=True))
        labels.append(label.model_dump(exclude_defaults=True))
        if not baseline:
            assert report["passed"], (name, report)
            assert score(label, result)["deterministic_gate"]
            assert not comparison_label_issues(catalog, case, label, corpus=corpus)
            audit_answer(result)
            audit = registered.audit(row for row in result["trace"] if row["event"] == "tool")
            assert audit == {"matched_tool_receipts": 2, "skipped_non_catalog_failures": 0}
            fixed = run_case(case, "workflow_registered_candidates", model, transport, None)
            assert score(label, fixed)["deterministic_gate"] and fixed["answer"] == result["answer"]
    if not baseline:
        verify_failures(receipts)
        question = CASES["scoped-trace-two-en"][0]
        for unsupported in (question.replace("the kernel interval union.", "the kernel interval union and estimate speedup."),
                            question.replace("report the kernel interval union", "compare the kernel interval union"),
                            question.replace(SECOND, RUN)):
            assert not trace_pair(unsupported, None, {"experiment"}, 8, {"summarize_trace"})
        assert not trace_pair(question, None, {"experiment"}, 1, {"summarize_trace"})
    if verify_service:
        verify_http(root, receipts)
    return ({"cases": reports, "passed": sum(row["passed"] for row in reports.values()), "new_gpu_samples": 0,
             "source_backed_audit_cases": 0 if baseline else len(questions),
             "http_sse_cases": len(questions) if verify_service else 0},
            {"cases": receipts, "model_identity": identity}, questions, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--before-live", action="store_true")
    parser.add_argument("--service", action="store_true")
    args = parser.parse_args()
    if args.before_live and args.service:
        parser.error("Use the model baseline and the evidence-only service rehearsal separately")
    report, receipts, questions, labels = exercise(args.root.resolve(strict=True),
                                                   baseline=args.before_live, verify_service=args.service)
    if args.raw_output:
        write_json(args.raw_output, receipts)
    if args.bundle:
        args.bundle.mkdir(parents=True, exist_ok=True)
        write_json(args.bundle / "questions.json", questions)
        write_json(args.bundle / "labels.json", labels)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
