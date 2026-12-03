"""Verify that compound partial answers preserve only the registered results."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from runpy import run_path
import socket
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx

REPO = Path.cwd().resolve()
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.audit_evidence_rebuild import EAGER, GRAPH, OLD_EAGER
from agent.claim_verification import CONTROLLED, GPU_EVENT, trace_measurements
from agent.demo import make_request
from agent.eval_freeze import Case, Label
from agent.evaluate_answers import run_case, score
from agent.evidence import EvidenceCatalog
from agent.model_outage_probe import RUN, service
from agent.observability import ReplayError, replay
from agent.ollama_local import Ollama
from agent.reviewer_preflight import comparison_label_issues
from agent.runtime import ToolTransport, run
from agent.runtime_tools import dispatch, failure


TRACE = f"For trace {RUN}, report the recorded kernel event count"
TRACE_BOTH = f"For trace {RUN}, report the recorded kernel event count and measured SM occupancy"
TIMING = f"Compare baseline {EAGER} and treatment {GRAPH} using GPU Event P95"
TAIL = f"Compare baseline {EAGER} and treatment {GRAPH} using E2E P99.9"
MIXED = f"Compare baseline {EAGER} and treatment {GRAPH} using GPU Event P50 and E2E P99.9"
CASES = {
    "missing-endpoint-tail": (f"{TRACE}. {TAIL}.", True, None, None, "latency"),
    "missing-occupancy": (f"For trace {RUN}, report measured SM occupancy. {TIMING}.", False, "p95", "occupancy", None),
    "missing-occupancy-keep-count": (f"{TRACE_BOTH}. {TIMING}.", True, "p95", "occupancy", None),
    "both-sides-partial": (f"{TRACE_BOTH}. {MIXED}.", True, "p50", "occupancy", "latency"),
    "missing-trace-file": (f"For trace {EAGER}, report kernel event count. {TIMING}.", False, "p95", "trace_file", None),
    "incompatible-timing": (f"{TRACE}. Compare baseline {OLD_EAGER} and treatment {GRAPH} using GPU Event P95.",
                            True, None, None, "conflict"),
    "both-unavailable": (f"For trace {RUN}, report measured SM occupancy. {TAIL}.", False, None, None, None),
    "both-supported": (f"{TRACE}. {TIMING}.", True, "p95", None, None),
}


def frozen_label(name, raw, catalog, baseline):
    question, keep_trace, percentile, trace_gap, timing_gap = CASES[name]
    case = Case(id=name, question=question, leakage_groups=["template:compound-measurements", "experiment:public-p107"])
    trace_receipt = dispatch(catalog, None, "summarize_trace", {"run_id": RUN})
    metrics, trace_sha = trace_measurements(trace_receipt.data)
    trace_count = next(row for row in metrics if row["field"] == "kernel_events")
    sources = {item.source_id for item in trace_receipt.sources} if keep_trace else set()
    targets = []
    if percentile:
        cohort, condition, warmup = CONTROLLED, "encoder-b1-s128-fp16", 100
        numbers = raw[cohort, condition, warmup, GPU_EVENT]
        fields = [f"baseline_{percentile}", f"treatment_{percentile}",
                  "relative_change_percent" if percentile == "p50" else "relative_p95_change_percent"]
        for field in fields:
            relative = field.endswith("_percent")
            targets.append({"field": field, "cohort": cohort, "case": condition, "warmup": warmup, "basis": GPU_EVENT,
                            "value": f"{numbers[field]:.15f}", "unit": "%" if relative else "ms",
                            "denominator_ms": f"{numbers[f'baseline_{percentile}']:.15f}" if relative else None})
        sources.update(row["source_id"] for side in numbers["inputs"].values() for row in side)
    gaps = {}
    if trace_gap == "occupancy":
        gaps["trace"] = {"run_id": RUN, "original_trace_sha256": trace_sha, "missing_metrics": ["sm_occupancy"]}
    elif trace_gap == "trace_file":
        gaps["trace"] = {"run_id": EAGER, "error": "evidence_unavailable"}
    if timing_gap == "latency":
        gaps["timing"] = {"baseline_id": EAGER, "treatment_id": GRAPH,
                          "metrics": [{"basis": "request_latency", "percentile": "p99.9"}]}
    elif timing_gap == "conflict":
        gaps["timing"] = {"baseline_id": OLD_EAGER, "treatment_id": GRAPH, "error": "config_conflict"}
    status = "partial_answer" if gaps else "answered" if sources else "insufficient_evidence"
    if baseline:
        return case, SimpleNamespace(outcome=status)
    label = Label(id=name, outcome=status, source_ids=sorted(sources), numbers=targets,
                  trace_numbers=[{**trace_count, "run_id": RUN}] if keep_trace else [], exact_trace_fields=keep_trace,
                  trace_timing_gap=gaps or None, reviewer_checks=["Check both scopes against their registered tool events."])
    return case, label


def exercise(client, root, cases, selected, baseline):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + token
    catalog = EvidenceCatalog(root, root / "evidence.sqlite")
    raw = cases["raw_numbers"](root)
    reports = {}
    transport = ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")
    for name in CASES:
        if name not in selected:
            continue
        case, label = frozen_label(name, raw, catalog, baseline)
        _, result, events = make_request(client, name, {"question": case.question})
        checked = score(label, result) if not baseline else None
        captured = replay(result, require_references=True)
        row = {"status": result["answer"]["status"], "model_calls": captured["metrics"]["model_calls"],
               "passed": checked["deterministic_gate"] if checked else result["answer"]["status"] == label.outcome,
               "claims": [claim["claim"]["kind"] for claim in result["answer"]["claims"]],
               "proof": result["answer"].get("refusal_evidence"),
               "tools": [event["name"] for event in result["trace"] if event["event"] == "tool"]}
        assert events[-1]["kind"] == "finished"
        if not baseline:
            assert row["model_calls"] == 0
            fixed = run_case(case, "workflow_registered_candidates", None, transport, None)
            assert fixed["answer"] == result["answer"] and score(label, fixed)["deterministic_gate"]
            assert not comparison_label_issues(catalog, case, label)
            row["fixed_workflow_matches"] = True
            if name == "missing-endpoint-tail":
                wrong = label.model_copy(deep=True)
                wrong.trace_timing_gap.timing.metrics[0].percentile = "p99"
                assert comparison_label_issues(catalog, case, wrong) == {"trace_timing_evidence_mismatch"}
                row["mislabel_rejected_before_freeze"] = True
            if label.trace_timing_gap:
                unbound = deepcopy(result)
                proof = unbound["answer"]["refusal_evidence"]
                proof[next(key for key in proof if key.endswith("_gap"))]["trace_index"] = 99
                try:
                    replay(unbound, require_references=True)
                except ReplayError:
                    row["altered_gap_rejected"] = True
                else:
                    raise AssertionError("Rebound gap passed the compound replay")
        reports[name] = row
    return reports


def timeout_control(root):
    transport = ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")

    class TimingTimeout:
        def invoke(self, name, arguments, timeout):
            return failure("tool_timeout", "Test fixture timed out") if name == "compare_runs" else transport.invoke(name, arguments, timeout)

    trace = run(f"{TRACE}. {TIMING}.", None, TimingTimeout(), verify_claims=True, bind_explicit_runs=True)
    replay(trace, require_references=True)
    assert trace["stop_reason"] == "insufficient_evidence" and trace["answer"]["claims"] == []
    assert not trace["answer"].get("refusal_evidence")
    return trace["stop_reason"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--observe-baseline", action="store_true")
    parser.add_argument("--live-model-port", type=int)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    selected = set(args.case or CASES)
    probe = run_path(str(Path(__file__).resolve().parents[1] / "p105-evidence/probe.py"))
    live = Ollama(output_tokens=850, port=args.live_model_port) if args.live_model_port else None
    metadata = live.describe() if live else None
    fixture = nullcontext((args.live_model_port, None)) if live else probe["shared_model_fixture"]()
    with TemporaryDirectory(prefix="profiler-trace-timing-partial-") as scratch, fixture as (model_port, model):
        if model is not None:
            model["mode"] = "ready"
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
            REPO, Path(scratch), client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(model_port)),
        ):
            cases = exercise(client, root, probe, selected, args.observe_baseline)
    report = {"cases": cases, "passed": sum(row["passed"] for row in cases.values()), "model_fixture": live is None,
              "independent_questions": 0, "new_gpu_samples": 0}
    if live:
        assert live.describe() == metadata
        report["model"] = {"name": metadata["name"], "digest": metadata["digest"]}
    if not args.observe_baseline:
        report["tool_timeout_control"] = timeout_control(root)
    write_json(args.output, report)
    if not args.observe_baseline and report["passed"] != len(selected):
        raise RuntimeError(f"Unexpected compound partial result in {args.output}")


if __name__ == "__main__":
    main()
