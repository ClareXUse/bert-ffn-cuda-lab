"""Exercise joint Trace and timing queries through the normal HTTP task service."""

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
from agent.audit_evidence_rebuild import EAGER, GRAPH
from agent.claim_verification import CONTROLLED, GPU_EVENT, SYNCHRONIZED_WALL, trace_measurements
from agent.demo import make_request
from agent.evidence import EvidenceCatalog
from agent.evaluate_answers import run_case
from agent.model_outage_probe import RUN, service
from agent.observability import ReplayError, replay
from agent.ollama_local import Ollama
from agent.runtime import ToolTransport
from agent.runtime_tools import dispatch


TRACE = f"For trace {RUN}, report the recorded kernel event count"
COMPARE = f"Compare baseline {EAGER} and treatment {GRAPH} using GPU Event P95"
CASES = {
    "explicit-cross-cohort": (f"{TRACE}. {COMPARE}.", "kernel_events", GPU_EVENT, True, True),
    "named-shape-zh": (f"核对 Trace {RUN} 的 Kernel 事件数。在批次 {CONTROLLED} 比较 encoder B1/S128 FP16 "
                        "eager 和 Graph，100 次预热，GPU Event P95。", "kernel_events", GPU_EVENT, True, True),
    "reciprocal-order": (f"{COMPARE}. For trace {RUN}, report the sum of kernel durations.",
                         "kernel_duration_sum_us", GPU_EVENT, True, True),
    "same-sentence-wall": (f"{TRACE} and compare baseline {EAGER} and treatment {GRAPH} using synchronized wall P95.",
                           "kernel_events", SYNCHRONIZED_WALL, True, True),
    "missing-timing-metric": (f"{TRACE}. Compare baseline {EAGER} and treatment {GRAPH} using E2E P99.9.",
                              None, None, False, True),
    "missing-trace-metric": (f"For trace {RUN}, report measured SM occupancy. {COMPARE}.", None, None, False, True),
    "missing-trace-file": (f"For trace {EAGER}, report the recorded kernel event count. {COMPARE}.", None, None, False, True),
    "control-trace-only": (f"{TRACE}.", "kernel_events", None, True, False),
    "control-timing-only": (f"{COMPARE}.", None, GPU_EVENT, True, False),
}


def exercise(client, root, numeric_probe, selected):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + token
    catalog = EvidenceCatalog(root, root / "evidence.sqlite")
    trace_receipt = dispatch(catalog, None, "summarize_trace", {"run_id": RUN})
    expected_trace, original_sha = trace_measurements(trace_receipt.data)
    by_field = {row["field"]: row for row in expected_trace}
    raw = numeric_probe["raw_numbers"](root)
    reports = {}
    for case, (question, trace_field, basis, answered, compound) in CASES.items():
        if case not in selected:
            continue
        sources = ["experiment"] if case == "control-trace-only" else []
        _, result, events = make_request(client, case, {"question": question, "required_sources": sources})
        row, fields, _ = numeric_probe["observed"](result, raw)
        traces = [claim for claim in result["answer"]["claims"] if claim["claim"]["kind"] == "trace_summary"]
        observed_trace = [metric for claim in traces for metric in claim["trace_metrics"]]
        if traces:
            assert all(claim["claim"]["run_id"] == RUN and claim["original_trace_sha256"] == original_sha for claim in traces)
        wanted_trace = [by_field[trace_field]] if trace_field else []
        wanted_fields = {(basis, field) for field in ("baseline_p95", "treatment_p95", "relative_p95_change_percent")} if basis else set()
        tools = [event["name"] for event in result["trace"] if event["event"] == "tool"]
        evidence_checks = [event["code"] for event in result["trace"] if event["event"] == "answer_check"]
        has_both = "summarize_trace" in tools and "compare_runs" in tools
        correct_status = row["status"] == ("answered" if answered else "insufficient_evidence")
        intervals = [row["source_id"] for row in result["answer"]["references"] if row["source_id"].startswith(RUN + "/")]
        sources_match = not (answered and compound) or (intervals and any(
            ref["source_id"].startswith(CONTROLLED + "/") and ref["source_id"].endswith("/raw.csv")
            for ref in result["answer"]["references"]))
        row.update({"trace_metrics": observed_trace, "tools": tools, "answer_checks": evidence_checks,
                    "passed": bool(correct_status and fields == wanted_fields and observed_trace == wanted_trace
                                   and sources_match and (not compound or has_both)),
                    "terminal_sse": events[-1]["kind"]})
        if case == "missing-timing-metric":
            row["passed"] &= "P99.9" in result["answer"]["answer"]
        if any(code in {"trace_timing_verified", "trace_timing_unavailable"} for code in evidence_checks):
            altered = deepcopy(result)
            altered["answer"]["answer"] += " Changed after recording."
            try:
                replay(altered, require_references=True)
            except ReplayError as exc:
                assert "Combined Trace and timing answer" in str(exc)
                row["altered_answer_rejected"] = True
            else:
                raise AssertionError("A modified compound answer passed the replay")
        assert row["terminal_sse"] == "finished"
        reports[case] = row
    return {"passed": sum(row["passed"] for row in reports.values()), "cases": reports,
            "independent_questions": 0, "new_gpu_samples": 0}


def fixed_parity(root, numeric_probe, reports):
    transport = ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")
    raw = numeric_probe["raw_numbers"](root)
    matches = []
    for name, expected in reports.items():
        question, _, _, _, compound = CASES[name]
        if not compound:
            continue
        case = SimpleNamespace(question=question, cohort=None, docs_version=None, required_sources=[])
        result = run_case(case, "workflow_registered_candidates", None, transport, None)
        actual = numeric_probe["observed"](result, raw)[0]
        assert all(actual[key] == expected[key] for key in actual), name
        assert [metric for claim in result["answer"]["claims"] for metric in claim.get("trace_metrics", ())] == expected["trace_metrics"]
        matches.append(name)
    return {"cases": sorted(matches), "matched_http_results": len(matches)}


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
    numeric_probe = run_path(str(Path(__file__).resolve().parents[1] / "p105-evidence/probe.py"))
    live = Ollama(output_tokens=850, port=args.live_model_port) if args.live_model_port else None
    if live:
        metadata = live.describe()
        fixture = nullcontext((args.live_model_port, None))
    else:
        fixture = numeric_probe["shared_model_fixture"]()
    with TemporaryDirectory(prefix="profiler-trace-timing-") as scratch, fixture as (model_port, model):
        if model is not None:
            model["mode"] = "ready"
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
            REPO, Path(scratch), client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(model_port)),
        ):
            report = exercise(client, root, numeric_probe, selected)
    report["model_fixture"] = live is None
    if live:
        assert live.describe() == metadata
        report["model"] = {"name": metadata["name"], "digest": metadata["digest"]}
    if not args.observe_baseline and not live:
        report["registered_workflow"] = fixed_parity(root, numeric_probe, report["cases"])
    write_json(args.output, report)
    if not args.observe_baseline and (report["passed"] != len(selected) or any(
        row["model_calls"] for name, row in report["cases"].items() if CASES[name][-1])):
        raise RuntimeError(f"Compound receipt validation failed in {args.output}")


if __name__ == "__main__":
    main()
