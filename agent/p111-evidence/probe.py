"""Compare compound Trace, timing and official-documentation requests through HTTP."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from runpy import run_path
import socket
import sys
from tempfile import TemporaryDirectory

import httpx

REPO = Path.cwd().resolve()
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.audit_evidence_rebuild import EAGER, GRAPH
from agent.claim_verification import CONTROLLED, GPU_EVENT, official_facts, trace_measurements
from agent.demo import make_request
from agent.eval_freeze import Case, Label
from agent.evaluate_answers import run_case, score
from agent.evidence import EvidenceCatalog
from agent.model_outage_probe import RUN, service
from agent.model_retry_probe import model_fixture
from agent.observability import ReplayError, replay
from agent.ollama_local import Ollama
from agent.release_evaluation import audit_answer
from agent.reviewer_preflight import comparison_label_issues
from agent.runtime import ToolTransport
from agent.runtime_tools import TOOLS, dispatch
from agent.trace_timing import trace_timing


TRACE = f"For trace {RUN}, report the recorded kernel event count."
OCCUPANCY = f"For trace {RUN}, report measured SM occupancy."
TIMING = f"Compare baseline {EAGER} and treatment {GRAPH} using GPU Event P95."
TAIL = f"Compare baseline {EAGER} and treatment {GRAPH} using E2E P99.9."
EXPORT = "According to PyTorch 2.7, what file does export_chrome_trace produce?"
OLD_DOCS = "According to PyTorch 2.5, explain export_chrome_trace and record_shapes."
TWO_DOCS = "According to PyTorch 2.7, explain export_chrome_trace and record_shapes."
EXPORT_FACT = "profiler_export_trace"
SHAPES_FACT = "profiler_record_shapes_overhead"


@dataclass(frozen=True)
class Scenario:
    question: str
    trace: bool = True
    timing: bool = True
    facts: tuple[str, ...] = (EXPORT_FACT,)
    docs_version: str | None = None
    unavailable_version: str | None = None

    @property
    def outcome(self):
        if not (self.trace or self.timing or self.facts):
            return "insufficient_evidence"
        if not (self.trace and self.timing and self.facts):
            return "partial_answer"
        return "answered"


SCENARIOS = {
    "triple-complete": Scenario(f"{TRACE} {TIMING} {EXPORT}"),
    "triple-named-bilingual": Scenario(
        f"核对 Trace {RUN} 的 Kernel 事件数。在批次 {CONTROLLED} 比较 encoder B1/S128 FP16 "
        "正式预热 100 次的 eager 和 CUDA Graph 的 GPU Event P95。根据官方文档，说明 export_chrome_trace 和 record_shapes。",
        facts=(EXPORT_FACT, SHAPES_FACT), docs_version="2.7"),
    "triple-document-version-missing": Scenario(f"{TRACE} {TIMING} {OLD_DOCS}", facts=(), unavailable_version="2.5"),
    "triple-trace-missing": Scenario(f"{OCCUPANCY} {TIMING} {EXPORT}", trace=False),
    "triple-percentile-missing": Scenario(f"{TRACE} {TAIL} {EXPORT}", timing=False),
    "triple-only-documents": Scenario(f"{OCCUPANCY} {TAIL} {TWO_DOCS}", trace=False, timing=False,
                                      facts=(EXPORT_FACT, SHAPES_FACT)),
    "triple-all-missing": Scenario(f"{OCCUPANCY} {TAIL} {OLD_DOCS}", trace=False, timing=False, facts=(),
                                   unavailable_version="2.5"),
}


def case_for(name, scenario):
    return Case(id=name, question=scenario.question, docs_version=scenario.docs_version,
                required_sources=["experiment", "official_docs"],
                leakage_groups=["template:trace-timing-documents", "experiment:3090-round02-20261201-01-encoder-b1-s512",
                                "experiment:3090-p00-20261202-02-encoder-b1-s128", "document:profiler-chrome-export",
                                "document:profiler-record-shapes-overhead"])


def labels_for(root, catalog, cases):
    raw_numbers = run_path(str(REPO / "agent/p105-evidence/probe.py"))["raw_numbers"](root)
    doc_facts = official_facts()
    trace_receipt = dispatch(catalog, None, "summarize_trace", {"run_id": RUN})
    recorded, trace_sha = trace_measurements(trace_receipt.data)
    trace_count = next(row for row in recorded if row["field"] == "kernel_events")
    timing_inputs = raw_numbers[CONTROLLED, "encoder-b1-s128-fp16", 100, GPU_EVENT]
    output = {}
    for case in cases:
        expected = SCENARIOS[case.id]
        refs = {row.source_id for row in trace_receipt.sources} if expected.trace else set()
        timing = []
        if expected.timing:
            for field in ("baseline_p95", "treatment_p95", "relative_p95_change_percent"):
                timing.append({"field": field, "cohort": CONTROLLED, "case": "encoder-b1-s128-fp16",
                               "warmup": 100, "basis": GPU_EVENT, "value": f"{timing_inputs[field]:.15f}",
                               "unit": "%" if field.startswith("relative_") else "ms",
                               "denominator_ms": f"{timing_inputs['baseline_p95']:.15f}" if field.startswith("relative_") else None})
            refs.update(row["source_id"] for side in timing_inputs["inputs"].values() for row in side)
        for fact in expected.facts:
            refs.update(row["id"] for row in doc_facts[fact]["proofs"])
        gaps = {}
        if not expected.trace:
            gaps["trace"] = {"run_id": RUN, "original_trace_sha256": trace_sha, "missing_metrics": ["sm_occupancy"]}
        if not expected.timing:
            gaps["timing"] = {"baseline_id": EAGER, "treatment_id": GRAPH,
                              "metrics": [{"basis": "request_latency", "percentile": "p99.9"}]}
        if expected.unavailable_version:
            gaps["documentation"] = [{"fact": fact, "version": expected.unavailable_version}
                                     for fact in (EXPORT_FACT, SHAPES_FACT)]
        output[case.id] = Label(id=case.id, outcome=expected.outcome, source_ids=sorted(refs), numbers=timing,
                                trace_numbers=[{**trace_count, "run_id": RUN}] if expected.trace else [],
                                exact_trace_fields=expected.trace, facts=list(expected.facts), trace_timing_gap=gaps or None,
                                reviewer_checks=["Check each requested scope using the registered tool receipts."])
    return output


def controls(catalog, corpus, case, label, result):
    changed = deepcopy(result)
    changed["answer"]["refusal_evidence"]["documentation_gaps"][0]["trace_index"] = 0
    try:
        replay(changed, require_references=True)
    except ReplayError:
        pass
    else:
        raise AssertionError("A replaced documentation receipt passed replay")
    wrong = label.model_copy(deep=True)
    wrong.trace_timing_gap.documentation[0].version = "2.6"
    assert comparison_label_issues(catalog, case, wrong, corpus=corpus) == {"trace_timing_evidence_mismatch"}
    for question in (case.question.replace("and record_shapes", "and an unsupported API"),
                     case.question.replace("explain export_chrome_trace", "prove this speedup using export_chrome_trace")):
        assert trace_timing(question, None, set(case.required_sources), 8, set(TOOLS)) is None
    assert trace_timing(case.question, None, set(case.required_sources), 3, set(TOOLS)) is None
    return {"rebound_document_receipt_rejected": True, "wrong_document_version_label_rejected": True,
            "unrecognized_scope_and_short_budget_not_routed": True}


def exercise(client, root, cases, labels, baseline, receipts):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = f"Bearer {token}"
    catalog = EvidenceCatalog(root, root / "evidence.sqlite")
    corpus = root / "corpus.sqlite"
    transport = ToolTransport(root, root / "evidence.sqlite", corpus)
    reports = {}
    for case in cases:
        expected = SCENARIOS[case.id]
        label = labels.get(case.id)
        _, result, events = make_request(client, case.id, {"question": case.question,
                                     "required_sources": case.required_sources, "docs_version": case.docs_version})
        audit = replay(result, require_references=True)
        answer = result["answer"]
        claims = [entry["claim"] for entry in answer.get("claims", ())]
        facts = [row["fact"] for row in claims if row["kind"] == "documentation"]
        kinds = [row["kind"] for row in claims]
        report = {"status": answer["status"], "stop_reason": result["stop_reason"],
                  "claims": kinds, "facts": facts, "model_calls": audit["metrics"]["model_calls"],
                  "tools": [event["name"] for event in result["trace"] if event["event"] == "tool"],
                  "proof": answer.get("refusal_evidence")}
        assert events[-1]["kind"] == "finished"
        if baseline:
            report["passed"] = (answer["status"] == expected.outcome and set(facts) == set(expected.facts)
                                and ("trace_summary" in kinds) == expected.trace and ("timing_summary" in kinds) == expected.timing
                                and {"summarize_trace", "compare_runs", "search_docs"} <= set(report["tools"])
                                and (expected.outcome != "partial_answer" or "trace_timing_partial" == (report["proof"] or {}).get("code")))
        else:
            audit_answer(result)
            report["passed"] = score(label, result)["deterministic_gate"]
            assert report["model_calls"] == 0 and report["tools"][:1] == ["summarize_trace"], (case.id, report)
            assert set(facts) == set(expected.facts)
            assert ("trace_summary" in kinds) == expected.trace and ("timing_summary" in kinds) == expected.timing
            assert not comparison_label_issues(catalog, case, label, corpus=corpus)
            fixed = run_case(case, "workflow_registered_candidates", None, transport, None)
            assert fixed["answer"] == answer and score(label, fixed)["deterministic_gate"]
            report["fixed_workflow_matches"] = True
            if case.id == "triple-document-version-missing":
                report["controls"] = controls(catalog, corpus, case, label, result)
        reports[case.id] = report
        if receipts is not None:
            receipts[case.id] = {"result": result, "events": events}
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observe-baseline", action="store_true")
    parser.add_argument("--live-model-port", type=int)
    parser.add_argument("--case", action="append", choices=SCENARIOS)
    parser.add_argument("--publish-labels", type=Path, help="Write the independently derived public development inputs")
    parser.add_argument("--raw-output", type=Path, help="Save raw tool traces and SSE events from the selected public cases")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    cases = [case_for(name, row) for name, row in SCENARIOS.items() if not args.case or name in args.case]
    catalog = EvidenceCatalog(root, root / "evidence.sqlite")
    labels = {} if args.observe_baseline else labels_for(root, catalog, cases)
    receipts = {} if args.raw_output else None
    live = Ollama(output_tokens=850, port=args.live_model_port) if args.live_model_port else None
    metadata = live.describe() if live else None
    fixture = nullcontext((args.live_model_port, None)) if live else model_fixture(select_all_candidates=True)
    with TemporaryDirectory(prefix="profiler-trace-timing-docs-") as directory, fixture as (model_port, state):
        if state is not None:
            state["mode"] = "ready"
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
            REPO, Path(directory), client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(model_port)),
        ):
            reports = exercise(client, root, cases, labels, args.observe_baseline, receipts)
    report = {"cases": reports, "passed": sum(row["passed"] for row in reports.values()),
              "model_fixture": live is None, "independent_questions": 0, "new_gpu_samples": 0}
    if live:
        assert live.describe() == metadata
        report["model"] = {"name": metadata["name"], "digest": metadata["digest"]}
    write_json(args.output, report)
    if not args.observe_baseline and report["passed"] != len(cases):
        raise RuntimeError(f"Unexpected result in {args.output}")
    if args.publish_labels:
        write_json(args.publish_labels / "questions.json", [row.model_dump(exclude_defaults=True) for row in cases])
        write_json(args.publish_labels / "labels.json", [row.model_dump(exclude_defaults=True) for row in labels.values()])
    if args.raw_output:
        write_json(args.raw_output, receipts)


if __name__ == "__main__":
    main()
