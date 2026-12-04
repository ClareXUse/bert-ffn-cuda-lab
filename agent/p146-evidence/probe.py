"""Compare failure evidence and successful Trace metrics in registered RTX 3090 captures."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import httpx

REPO = Path(__file__).resolve().parents[2]
WINDOWS = "3090-windows-20261201-01/024-ffn-b1-s128-fp32-profile-w10-p0"
WSL = "3090-wsl-20261201-01/025-ffn-b1-s128-fp32-profile-w10-p0"
ENCODER = "3090-wsl-20261201-01/024-encoder-b1-s128-fp32-profile-w10-p0"
SPECS = {
    "ffn-counts": f"For traces {WINDOWS} and {WSL}, report only the kernel event count for each.",
    "reverse-zh": f"Trace {WSL} 与 {WINDOWS}，请分别给出 Kernel 事件数和持续时间之和。",
    "duration-only": f"For traces {WINDOWS} and {WSL}, report only cumulative kernel duration for both.",
    "encoder-control": f"For traces {WINDOWS} and {ENCODER}, report the kernel event count for each.",
}


class NoModel:
    def chat(self, *args, **kwargs):
        raise AssertionError("The explicit capture pair requested model generation")


def raw_record(root):
    windows = json.loads((root / "reports/home-3090-windows-20261201/profile-native-failed/trace-manifest.json").read_bytes())
    wsl = json.loads((root / "reports/home-3090-wsl-20261201/profile/trace-manifest.json").read_bytes())
    return {WINDOWS: windows, WSL: next(row for row in wsl if row["file"].startswith("ffn-")),
            ENCODER: next(row for row in wsl if row["file"].startswith("encoder-"))}


def summarize(result, registry):
    from agent.observability import replay
    from agent.release_evaluation import audit_answer

    view = replay(result, require_references=True)
    audit_answer(result)
    assert view["metrics"]["model_calls"] == 0
    tools = [row for row in result["trace"] if row["event"] == "tool"]
    assert registry.audit(tools)["matched_tool_receipts"] == len(tools)
    answer = result["answer"]
    gaps = answer.get("refusal_evidence", {}).get("trace_gaps", [])
    return {"status": answer["status"], "display": answer["answer"],
            "capture": answer.get("capture_observation"), "gaps": gaps,
            "metrics_by_run": {row["claim"]["run_id"]: row["trace_metrics"]
                               for row in answer["claims"] if row["claim"]["kind"] == "trace_summary"},
            "sources": [row["source_id"] for row in answer["references"]],
            "tools": [row["name"] for row in tools]}


def reject_tampering(result):
    from agent.observability import ReplayError, replay

    def changed_capture(row):
        row["answer"]["capture_observation"]["recorded_cuda_kernel_events"] = 15

    def changed_value_type(row):
        row["answer"]["capture_observation"]["recorded_cuda_kernel_events"] = False

    def removed_capture(row):
        row["answer"].pop("capture_observation")

    def changed_wsl_summary(row):
        next(claim for claim in row["answer"]["claims"] if claim["claim"]["kind"] == "trace_summary")["trace_metrics"][0]["value"] = "0"

    def moved_evidence(row):
        row["answer"]["refusal_evidence"]["trace_gaps"][0]["trace_index"] = 1

    checks = (changed_capture, changed_value_type, removed_capture, changed_wsl_summary, moved_evidence)
    for mutate in checks:
        alternative = deepcopy(result)
        mutate(alternative)
        try:
            replay(alternative, require_references=True)
        except ReplayError:
            continue
        raise AssertionError(f"Modified capture passed replay: {mutate.__name__}")
    return len(checks)


def check_scoring(result):
    from agent.eval_freeze import Label
    from agent.evaluate_answers import score

    sources = [row["source_id"] for row in result["answer"]["references"]]
    truth = {"run_id": WSL, "field": "kernel_events", "value": 15, "unit": "count"}
    label = Label(id="capture-control", outcome="partial_answer", exact_trace_fields=True, source_ids=sources,
                  trace_numbers=[truth], trace_pair_gaps=[{"run_id": WINDOWS, "error": "evidence_unavailable"}],
                  reviewer_checks=["Check the WSL measurement and capture-status receipt independently."])
    assert score(label, result)["deterministic_gate"]
    false_zero = {**truth, "run_id": WINDOWS, "value": 0}
    other = Label.model_validate({**label.model_dump(), "trace_numbers": [truth, false_zero]})
    assert not score(other, result)["deterministic_gate"]
    return True


def check_http(root, registry, expected):
    from agent.demo import make_request
    from agent.model_outage_probe import service
    from agent.runtime import Budget

    with TemporaryDirectory(prefix="paired-native-capture-", ignore_cleanup_errors=True) as scratch, socket.socket() as model:
        model.bind(("127.0.0.1", 0))
        model_port = model.getsockname()[1]
        with socket.socket() as port:
            port.bind(("127.0.0.1", 0))
            service_port = port.getsockname()[1]
        options = ("--model-port", str(model_port), "--separate-evidence-worker")
        with httpx.Client(base_url=f"http://127.0.0.1:{service_port}", timeout=12, trust_env=False) as client, service(
                REPO, Path(scratch), client, service_port, None, model_port, root, root / "evidence.sqlite",
                root / "corpus.sqlite", options=options):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = "Bearer " + token
            selected = ("ffn-counts", "reverse-zh", "duration-only")
            for name in selected:
                _, result, events = make_request(client, name, {"question": SPECS[name], "required_sources": ["experiment"],
                                                                "budget": Budget(max_tools=2)})
                assert summarize(result, registry) == expected[name]
                assert events[-1]["kind"] == "finished" and events[-1]["detail"]["status"] == "partial_answer"
                assert [event["detail"]["name"] for event in events if event["kind"] == "tool"] == expected[name]["tools"]
    return len(selected)


def exercise(root, *, legacy, with_service):
    from agent.registered_receipts import RegisteredReceiptReplay
    from agent.runtime import Budget, ToolTransport, run
    from agent.runtime_tools import TOOLS, failure

    transport = ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")
    registry = RegisteredReceiptReplay(root)

    def query(question, adapter=transport, **kwargs):
        return run(question, NoModel(), adapter, budget=Budget(max_tools=2), required_sources=["experiment"],
                   verify_claims=True, grounded_diagnostics=True, **kwargs)

    actual = {name: query(question) for name, question in SPECS.items()}
    values = {name: summarize(result, registry) for name, result in actual.items()}
    registry_values = raw_record(root)
    for name, report in values.items():
        assert report["status"] == "partial_answer" and len(report["tools"]) == 2
        assert report["gaps"][0]["run_id"] == WINDOWS
        assert len(report["metrics_by_run"]) == 1
        run_id, metrics = next(iter(report["metrics_by_run"].items()))
        expected_run = ENCODER if name == "encoder-control" else WSL
        assert run_id == expected_run
        if name != "duration-only":
            count = next(item for item in metrics if item["field"] == "kernel_events")
            assert int(count["value"]) == registry_values[run_id]["cuda_kernel_events"]
        if legacy or name == "duration-only":
            assert not report["capture"] and report["tools"] == ["summarize_trace"] * 2
        else:
            assert report["capture"]["run_id"] == WINDOWS and report["capture"]["status"] == "failed"
            assert report["capture"]["recorded_cuda_kernel_events"] == registry_values[WINDOWS]["cuda_kernel_events"]
            assert report["tools"].count("get_run_config") == 1
            assert f"{WINDOWS}/trace-manifest.json" in report["sources"]
    if legacy:
        return {"legacy": values}

    class TimedOut:
        def invoke(self, name, arguments, timeout):
            if name == "get_run_config":
                return failure("tool_timeout", "Injected capture evidence timeout")
            return transport.invoke(name, arguments, timeout)

    timeout = query(SPECS["ffn-counts"], TimedOut())
    assert timeout["stop_reason"] == "tool_timeout" and not timeout["answer"].get("capture_observation")
    restricted = query(SPECS["ffn-counts"], tool_names=set(TOOLS) - {"get_run_config"})
    fallback = summarize(restricted, registry)
    assert fallback["tools"] == ["summarize_trace", "summarize_trace"] and not fallback["capture"]
    report = {"current": values, "http_sse_checks": check_http(root, registry, values) if with_service else 0,
              "replay_mutations_rejected": reject_tampering(actual["ffn-counts"]),
              "capture_observation_is_not_a_gpu_metric": check_scoring(actual["ffn-counts"]),
              "restricted_tools_legacy_behavior": True, "capture_timeout": timeout["stop_reason"],
              "new_gpu_samples": 0, "new_independent_cases": 0}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkout", type=Path, default=REPO)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--http", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout.resolve(strict=True)))
    from agent.assemble_development import write_json
    write_json(args.output, exercise(args.root.resolve(strict=True), legacy=args.legacy, with_service=args.http))


if __name__ == "__main__":
    main()
