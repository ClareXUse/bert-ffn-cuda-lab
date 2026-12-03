"""Check that separate protocol comparisons use separate eager denominators."""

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
from agent.audit_eval_numbers import audit
from agent.claim_verification import CONTROLLED, LEGACY
from agent.demo import make_request
from agent.eval_freeze import Case, Label
from agent.evaluate_answers import RELEASE_AGENT, run_case, score
from agent.evidence import EvidenceCatalog
from agent.model_outage_probe import service
from agent.observability import ReplayError, replay
from agent.ollama_local import Ollama
from agent.registered_receipts import RegisteredReceiptReplay
from agent.runtime import ToolTransport
from agent.runtime_tools import dispatch, failure


CASES = (
    ("separate-protocol-p50",
     "For each of the legacy protocol and P00, compare eager and CUDA Graph GPU Event P50 "
     "for FP16 encoder B1/S128 at warmup 100.",
     "encoder-b1-s128-fp16", "p50"),
    ("separate-protocol-p95-zh",
     "请分别在旧协议和 P00 批次内比较 FP32 FFN B8/S512 的 eager 和 CUDA Graph 的 GPU Event P95，100 次预热。",
     "ffn-b8-s512", "p95"),
    ("separate-protocol-missing",
     "For each of the legacy protocol and P00, compare eager and CUDA Graph GPU Event P50 "
     "for FP32 FFN B1/S128 at warmup 100.",
     "ffn-b1-s128", None),
    ("cross-protocol-control",
     "Round 2 eager encoder B1/S128 FP16 W100 versus P00 Graph encoder B1/S128 FP16 W100. Compare speedup.",
     "encoder-b1-s128-fp16", None),
)


class NoGeneration:
    def chat(self, *_args, **_kwargs):
        raise AssertionError("The protocol comparison should use registered evidence directly")


def exemplars(catalog, cohort, shape):
    return {mode: next(row["id"] for row in catalog.list_runs() if
                      (row["cohort"], row["case"], row["warmup"], row["mode"]) == (cohort, shape, 100, mode))
            for mode in ("eager", "graph")}


def label_for(catalog, name, shape, percentile):
    if name == "separate-protocol-missing":
        return Label(id=name, outcome="insufficient_evidence",
                     reviewer_checks=["Verify the requested shape has no P00 runs with warmup 100."],
                     refusal_receipts=[{"tool": "list_runs", "error": "no_runs",
                                        "arguments": {"cohort": [CONTROLLED], "case": [shape], "warmup": [100]}}])
    if name == "cross-protocol-control":
        base, graph = exemplars(catalog, LEGACY, shape)["eager"], exemplars(catalog, CONTROLLED, shape)["graph"]
        return Label(id=name, outcome="insufficient_evidence", reviewer_checks=["Verify the two runs cannot be paired."],
                     refusal_receipts=[{"tool": "compare_runs", "error": "config_conflict",
                                        "arguments": {"baseline_id": [base], "treatment_id": [graph]}}])
    numbers, sources, evidence_groups = [], [], []
    for cohort in (LEGACY, CONTROLLED):
        pair = exemplars(catalog, cohort, shape)
        receipt = dispatch(catalog, None, "compare_runs", {"baseline_id": pair["eager"], "treatment_id": pair["graph"]})
        assert receipt.status == "ok"
        group = sorted(row.source_id for row in receipt.sources)
        sources.extend(group)
        evidence_groups.append(group)
        change = "relative_change_percent" if percentile == "p50" else "relative_p95_change_percent"
        for field in (f"baseline_{percentile}", f"treatment_{percentile}", change):
            ratio = field == change
            numbers.append({"cohort": cohort, "case": shape, "warmup": 100, "field": field,
                            "value": "0.000000", "unit": "%" if ratio else "ms",
                            "denominator_ms": "0.000000" if ratio else None})
    label = Label(id=name, outcome="answered", numbers=numbers, source_ids=sources, evidence_groups=evidence_groups,
                  reviewer_checks=["Check each protocol, its independent process medians and its own eager denominator."])
    audit(catalog, [label])
    return label


def check(name, result, label):
    answer = result["answer"]
    pairs = [step for step in result["trace"] if step.get("name") == "compare_runs"]
    cohorts = sorted({row["claim"]["cohort"] for row in answer["claims"] if "cohort" in row["claim"]})
    passes = score(label, result)["deterministic_gate"]
    if label.outcome == "answered":
        passes = (passes and cohorts == sorted((LEGACY, CONTROLLED)) and len(pairs) == 2
                  and all(step["result"]["status"] == "ok" for step in pairs))
    elif name == "separate-protocol-missing":
        refusal = answer.get("refusal_evidence") or {}
        passes = (passes and not pairs and refusal.get("unavailable") == [
            {"cohort": CONTROLLED, "trace_index": 1, "tool": "list_runs", "code": "no_runs"}])
    return {"passed": bool(passes), "status": result["stop_reason"], "cohorts": cohorts,
            "tool_calls": result["tool_calls"], "model_calls": sum(row["event"] in {"model", "model_error"} for row in result["trace"])}


def verify_http(root, records, cases, checks):
    with TemporaryDirectory(prefix="profiler-dual-protocol-", ignore_cleanup_errors=True) as scratch, socket.socket() as model:
        model.bind(("127.0.0.1", 0))
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15, trust_env=False) as client, service(
            REPO, Path(scratch), client, port, None, model.getsockname()[1], root,
            root / "evidence.sqlite", root / "corpus.sqlite", options=("--model-port", str(model.getsockname()[1])),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {token}"
            for case, label in cases:
                _, result, events = make_request(client, case.id, {"question": case.question,
                                                                    "required_sources": case.required_sources})
                assert check(case.id, result, label) == checks[case.id]
                assert result["answer"] == records[case.id]["result"]["answer"]
                assert events[0]["kind"] == "created" and events[-1]["kind"] == "finished"
                records[case.id]["http"] = {"result": result, "events": events}


def verify_failure_paths(transport, cases, records):
    for name, mutate in (
        ("separate-protocol-p50", lambda row: row["answer"]["claims"][0]["measurements"][-1].update(denominator_ms="1.0000")),
        ("separate-protocol-missing", lambda row: row["answer"]["refusal_evidence"]["unavailable"][0].update(trace_index=0)),
    ):
        changed = deepcopy(records[name]["result"])
        mutate(changed)
        try:
            replay(changed, require_references=True)
        except ReplayError:
            continue
        raise AssertionError("Altered protocol evidence passed replay")

    class Timeout:
        def invoke(self, name, args, timeout):
            if name == "list_runs" and args.get("cohort") == CONTROLLED:
                return failure("tool_timeout", "Injected timeout while obtaining the P00 roster")
            return transport.invoke(name, args, timeout)

    case = cases[0][0]
    result = run_case(case, RELEASE_AGENT, NoGeneration(), Timeout(), None)
    assert result["stop_reason"] == "insufficient_evidence" and not result["answer"].get("refusal_evidence")
    assert all(row["name"] == "list_runs" for row in result["trace"] if row["event"] == "tool")


def exercise(root, *, baseline, http):
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    catalog, transport = EvidenceCatalog(root, db), ToolTransport(root, db, corpus)
    registered = RegisteredReceiptReplay(root, db=db, corpus=corpus)
    model = Ollama(output_tokens=850) if baseline else NoGeneration()
    identity = model.admit(8) if baseline else None
    reports, records, cases = {}, {}, []
    for name, question, shape, percentile in CASES:
        case = Case(id=name, question=question, required_sources=["experiment"],
                    leakage_groups=["template:separate-protocol-comparisons", "experiment:3090-legacy-p00-comparison"])
        label = label_for(catalog, name, shape, percentile)
        result = run_case(case, RELEASE_AGENT, model, transport, None)
        reports[name] = check(name, result, label)
        records[name] = {"result": result, "label": label.model_dump(exclude_defaults=True)}
        cases.append((case, label))
        if not baseline:
            assert reports[name]["passed"] and reports[name]["model_calls"] == 0, (name, reports[name], result["answer"])
            replay(result, require_references=True)
            audit_result = registered.audit(row for row in result["trace"] if row["event"] == "tool")
            assert audit_result["matched_tool_receipts"] == result["tool_calls"]
    if not baseline:
        verify_failure_paths(transport, cases, records)
    if http:
        verify_http(root, records, cases, reports)
    return {"cases": reports, "passed": sum(row["passed"] for row in reports.values()), "new_gpu_samples": 0,
            "http_sse_cases": len(cases) if http else 0}, {"cases": records, "model": identity}, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "output", "raw-output", "bundle"):
        parser.add_argument("--" + option, type=Path, required=option in {"root", "output"})
    parser.add_argument("--before-live", action="store_true")
    parser.add_argument("--service", action="store_true")
    args = parser.parse_args()
    if args.before_live and args.service:
        parser.error("Run the old model baseline and candidate service separately")
    report, receipts, cases = exercise(args.root.resolve(strict=True), baseline=args.before_live, http=args.service)
    if args.raw_output:
        write_json(args.raw_output, receipts)
    if args.bundle:
        args.bundle.mkdir(parents=True, exist_ok=True)
        public = [(case, label) for case, label in cases if case.id != "cross-protocol-control"]
        for name, rows in (("questions", (case for case, _ in public)), ("labels", (label for _, label in public))):
            write_json(args.bundle / (name + ".json"), [row.model_dump(exclude_defaults=True) for row in rows])
    write_json(args.output, report)


if __name__ == "__main__":
    main()
