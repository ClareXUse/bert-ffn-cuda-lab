"""Reproduce partial protocol comparisons against registered receipts and HTTP/SSE."""

import argparse
from copy import deepcopy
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
from agent.registered_receipts import RegisteredReceiptReplay
from agent.reviewer_preflight import comparison_label_issues
from agent.runtime import ToolTransport
from agent.runtime_tools import dispatch, failure


PAIR = "For each of the legacy protocol and P00, compare eager and CUDA Graph GPU Event P50 for FP32 FFN B1/S128 at warmup 100."
OPT_IN = " Report the available results if some evidence is missing."
METRICS = "For each of the legacy protocol and P00, compare eager and CUDA Graph {} for FP16 encoder B1/S128 at warmup 100."
FFN, ENCODER = "ffn-b1-s128", "encoder-b1-s128-fp16"
GAPS = tuple({"cohort": cohort, "code": "requested_comparison_metric_unavailable",
              "missing_metrics": [{"basis": "gpu_event", "percentile": "p99"}]} for cohort in (LEGACY, CONTROLLED))
ROSTER_GAP = {"cohort": CONTROLLED, "code": "no_runs"}

CASES = (
    ("available-protocol-pair", PAIR + OPT_IN, FFN, (LEGACY,), "gpu_event", "p50", (ROSTER_GAP,)),
    ("available-gpu-p50", METRICS.format("GPU Event P50 and P99") + OPT_IN, ENCODER, (LEGACY, CONTROLLED),
     "gpu_event", "p50", GAPS),
    ("available-wall-p95-zh", "请分别在旧协议和 P00 批次内比较 FP16 encoder B1/S128 的 eager 和 CUDA Graph 的 GPU Event P99 和同步墙钟 P95，100 次预热。保留已核验的结果。",
     ENCODER, (LEGACY, CONTROLLED), "synchronized_wall", "p95", GAPS),
    ("complete-required", PAIR, FFN, (), None, None, (ROSTER_GAP,)),
    ("no-metrics-available", METRICS.format("GPU Event P99") + OPT_IN, ENCODER, (), None, None, GAPS),
)


class NoGeneration:
    def chat(self, *_args, **_kwargs):
        raise AssertionError("The evidence comparison must complete without generation")


def label_for(catalog, name, shape, measured, basis, percentile, gaps):
    if not measured:
        return Label(id=name, outcome="insufficient_evidence", reviewer_checks=["Verify the registered evidence gaps."])
    numbers, groups = [], []
    for cohort in measured:
        pair = {mode: next(row["id"] for row in catalog.list_runs() if
                          (row["cohort"], row["case"], row["warmup"], row["mode"]) == (cohort, shape, 100, mode))
                for mode in ("eager", "graph")}
        receipt = dispatch(catalog, None, "compare_runs", {"baseline_id": pair["eager"], "treatment_id": pair["graph"]})
        assert receipt.status == "ok"
        groups.append(sorted(row.source_id for row in receipt.sources))
        change = "relative_change_percent" if percentile == "p50" else "relative_p95_change_percent"
        for field in (f"baseline_{percentile}", f"treatment_{percentile}", change):
            ratio = field == change
            numbers.append({"cohort": cohort, "case": shape, "warmup": 100, "basis": basis, "field": field,
                            "value": "0.000000", "unit": "%" if ratio else "ms",
                            "denominator_ms": "0.000000" if ratio else None})
    label = Label(id=name, outcome="partial_answer", numbers=numbers, source_ids=sorted({item for group in groups for item in group}),
                  evidence_groups=groups, within_protocol_gaps=list(gaps),
                  reviewer_checks=["Verify the published timing denominators and the receipt for every missing cohort or metric."])
    audit(catalog, [label])
    return label


def verify_http(root, records, cases):
    with TemporaryDirectory(prefix="profiler-partial-protocol-", ignore_cleanup_errors=True) as scratch, socket.socket() as model:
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
            for case, _ in cases:
                _, result, events = make_request(client, case.id, {"question": case.question,
                                                                    "required_sources": case.required_sources})
                expected = records[case.id]["result"]
                assert (result["answer"], result["stop_reason"], result["tool_calls"]) == (
                    expected["answer"], expected["stop_reason"], expected["tool_calls"])
                assert events[0]["kind"] == "created" and events[-1]["kind"] == "finished"
                replay(result, require_references=True)
                records[case.id]["http"] = {"result": result, "events": events}


def verify_failure_paths(transport, catalog, cases, records):
    for name, mutate in (
        ("available-protocol-pair", lambda row: row["answer"]["refusal_evidence"]["unavailable"][0].update(trace_index=0)),
        ("available-gpu-p50", lambda row: row["answer"]["refusal_evidence"]["unavailable"][0]["missing_metrics"][0].update(
            basis="synchronized_wall")),
    ):
        changed = deepcopy(records[name]["result"])
        mutate(changed)
        try:
            replay(changed, require_references=True)
        except ReplayError:
            continue
        raise AssertionError("Replay accepted a mismatched gap")
    case, label = cases[1]
    wrong_gap = label.model_copy(deep=True)
    wrong_gap.within_protocol_gaps[0].missing_metrics[0].basis = "synchronized_wall"
    assert comparison_label_issues(catalog, case, wrong_gap) == {"within_protocol_evidence_mismatch"}

    class Fault:
        def __init__(self, tool, error):
            self.tool = tool
            self.error = error

        def invoke(self, name, args, timeout):
            receipt = transport.invoke(name, args, timeout)
            if name != self.tool:
                return receipt
            if name == "list_runs" and args.get("cohort") == CONTROLLED:
                if self.error == "truncated":
                    return receipt.model_copy(update={"data": receipt.data | {"matches": receipt.data["matches"] + 1}})
                return failure(self.error, "Injected roster failure")
            if name == "compare_runs" and args["baseline_id"].startswith(CONTROLLED + "/"):
                return failure(self.error, "Injected comparison failure")
            return receipt

    comparisons = records[case.id]["result"]["trace"]
    assert any(row.get("name") == "compare_runs" and row["arguments"]["baseline_id"].startswith(CONTROLLED + "/")
               for row in comparisons)
    failures = (("list_runs", "tool_timeout"), ("list_runs", "truncated"), ("compare_runs", "tool_timeout"))
    for tool, error in failures:
        result = run_case(case, RELEASE_AGENT, NoGeneration(), Fault(tool, error), None)
        assert result["stop_reason"] == ("insufficient_evidence" if error == "truncated" else error), (
            tool, error, result["answer"])
        assert not result["answer"]["claims"] and not result["answer"].get("refusal_evidence")
    return {"altered_receipts_rejected": 2, "incorrect_label_rejected": 1, "unproven_gaps_rejected": len(failures)}


def exercise(root, *, http):
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    catalog, transport = EvidenceCatalog(root, db), ToolTransport(root, db, corpus)
    registered = RegisteredReceiptReplay(root, db=db, corpus=corpus)
    checks, records, cases = {}, {}, []
    for name, question, shape, measured, basis, percentile, gaps in CASES:
        case = Case(id=name, question=question, required_sources=["experiment"],
                    leakage_groups=["template:partial-protocol-comparisons", "experiment:3090-legacy-p00-comparison"])
        label = label_for(catalog, name, shape, measured, basis, percentile, gaps)
        result = run_case(case, RELEASE_AGENT, NoGeneration(), transport, None)
        answer = result["answer"]
        observed = [{key: value for key, value in row.items() if key not in {"trace_index", "tool"}}
                    for row in (answer.get("refusal_evidence") or {}).get("unavailable", ())]
        assert observed == list(gaps), (name, answer)
        assert score(label, result)["deterministic_gate"], (name, answer)
        assert not comparison_label_issues(catalog, case, label), name
        model_calls = sum(row["event"] in {"model", "model_error"} for row in result["trace"])
        assert model_calls == 0
        replay(result, require_references=True)
        matched = registered.audit(row for row in result["trace"] if row["event"] == "tool")
        assert matched["matched_tool_receipts"] == result["tool_calls"]
        checks[name] = {"status": result["stop_reason"], "claims": len(answer["claims"]), "gaps": observed,
                        "matched_tool_receipts": result["tool_calls"], "model_calls": model_calls}
        records[name] = {"result": result, "label": label.model_dump(exclude_defaults=True)}
        cases.append((case, label))
    faults = verify_failure_paths(transport, catalog, cases, records)
    if http:
        verify_http(root, records, cases)
    return {"cases": checks, "passed": len(checks), "http_sse_cases": len(cases) if http else 0,
            "fault_checks": faults, "new_gpu_samples": 0}, {"cases": records}, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "output", "raw-output", "bundle"):
        parser.add_argument("--" + option, type=Path, required=option in {"root", "output"})
    parser.add_argument("--service", action="store_true")
    args = parser.parse_args()
    summary, receipts, cases = exercise(args.root.resolve(strict=True), http=args.service)
    if args.raw_output:
        write_json(args.raw_output, receipts)
    if args.bundle:
        args.bundle.mkdir(parents=True, exist_ok=True)
        public = [(case, label) for case, label in cases if label.outcome == "partial_answer"]
        for name, rows in (("questions", (case for case, _ in public)), ("labels", (label for _, label in public))):
            write_json(args.bundle / (name + ".json"), [row.model_dump(exclude_defaults=True) for row in rows])
    write_json(args.output, summary)


if __name__ == "__main__":
    main()
