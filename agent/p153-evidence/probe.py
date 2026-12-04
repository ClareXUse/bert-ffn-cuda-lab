"""Verify joined Trace-window and exact-version documentation answers."""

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
from agent.demo import make_request
from agent.model_outage_probe import service
from agent.observability import ReplayError, replay
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_answer
from agent.runtime import Budget, ToolTransport, run


FFN = "3090-wsl-20261201-01/025-ffn-b1-s128-fp32-profile-w10-p0"
ENCODER = "3090-wsl-20261201-01/024-encoder-b1-s128-fp32-profile-w10-p0"
WINDOW = f"For {FFN}, report the capture window and the bert_ffn host marker."
EXPORT_27 = "According to PyTorch 2.7 official docs, what does export_chrome_trace export?"
EXPORT_26 = EXPORT_27.replace("2.7", "2.6")
FULL = f"{WINDOW} {EXPORT_27}"
MISSING_WINDOW = WINDOW.replace("bert_ffn", "bert_encoder")
CASES = {
    "export": (FULL, 8, "answered", "verified", ("verified",)),
    "two_facts": (
        f"请核对 {ENCODER} 的采集窗口和 bert_encoder 主机标记。"
        "根据 PyTorch 2.7 官方文档说明 ProfilerActivity 如何选择活动，以及 export_chrome_trace 导出什么。",
        8, "answered", "verified", ("verified", "verified"),
    ),
    "missing_version": (f"{WINDOW} {EXPORT_26}", 8, "partial_answer", "verified", ("source_version_missing",)),
    "missing_window": (f"{MISSING_WINDOW} {EXPORT_27}", 8, "partial_answer", "evidence_unavailable", ("verified",)),
    "missing_both": (
        f"{MISSING_WINDOW} {EXPORT_26}", 8, "insufficient_evidence", "evidence_unavailable", ("source_version_missing",),
    ),
    "strict": (
        f"{WINDOW} {EXPORT_26} Only answer if both parts are verified.",
        8, "insufficient_evidence", "verified", ("source_version_missing",),
    ),
    "causal_question": (
        f"{WINDOW} Why did this capture end early? {EXPORT_27}", 8, "partial_answer", "verified", ("verified",),
    ),
    "budget": (FULL, 1, "tool_budget_exhausted", None, ()),
}


class NoModel:
    def chat(self, *_args, **_kwargs):
        raise AssertionError("Trace and documentation verification should finish without model generation")


def execute(root, question, max_tools):
    transport = ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")
    return run(question, NoModel(), transport, budget=Budget(max_tools=max_tools), verify_claims=True,
               complete_sources=True, grounded_diagnostics=True, bind_trace_docs=True, bind_explicit_runs=True)


def check_result(result, receipts, expected):
    status, trace_status, document_statuses = expected
    answer = result["answer"]
    assert result["stop_reason"] == status
    assert replay(result, require_references=True)["metrics"]["model_calls"] == 0
    audit_answer(result)
    tools = [row for row in result["trace"] if row["event"] == "tool"]
    assert receipts.audit(tools) == {"matched_tool_receipts": len(tools), "skipped_non_catalog_failures": 0}
    summary = {"status": status, "verified_sources": len(answer["references"]),
               "tool_calls": len(tools), "model_calls": 0}
    if trace_status is None:
        assert not tools and not answer["references"]
        assert result["trace"][-1]["required_calls"] == 2
        return summary
    coverage = answer["window_coverage"]
    assert coverage["trace"]["status"] == trace_status
    assert tuple(row["status"] for row in coverage["documents"]) == document_statuses
    assert all(row["result"]["status"] == "ok" or not row["reference_ids"] for row in tools)
    assert len(tools) == 1 + len(document_statuses)
    assert tools[0]["arguments"]["view"] == "window"
    expected_kinds = {"trace_window"} if trace_status == "verified" else set()
    if "verified" in document_statuses:
        expected_kinds.add("documentation")
    kinds = {row["claim"]["kind"] for row in answer["claims"]}
    assert kinds == (set() if status == "insufficient_evidence" else expected_kinds)
    if "documentation" in kinds:
        requested = {row["fact"]: row["version"] for row in coverage["documents"] if row["status"] == "verified"}
        actual = {row["claim"]["fact"]: row["claim"]["version"] for row in answer["claims"]
                  if row["claim"]["kind"] == "documentation"}
        assert actual == requested
    for claim in answer["claims"]:
        if claim["claim"]["kind"] == "trace_window":
            audit = claim["trace_window"]
            summary["linked_kernels"] = audit["host_range"]["linked_kernels"]
            summary["has_original_trace_hash"] = bool(audit["original_trace_sha256"])
    summary.update(trace_status=trace_status, documents=coverage["documents"])
    return summary


def check_http(root, cases):
    with TemporaryDirectory(prefix="profiler-window-docs-") as folder, socket.socket() as model, socket.socket() as port:
        model.bind(("127.0.0.1", 0))
        model_port = model.getsockname()[1]
        port.bind(("127.0.0.1", 0))
        api_port = port.getsockname()[1]
        port.close()
        with httpx.Client(base_url=f"http://127.0.0.1:{api_port}", timeout=12, trust_env=False) as client, service(
            REPO, Path(folder), client, api_port, None, model_port, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(model_port), "--separate-evidence-worker"),
        ):
            owner = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = "Bearer " + owner
            for name in cases:
                _, result, events = make_request(client, "window-docs-" + name.replace("_", "-"),
                                                 {"question": CASES[name][0]})
                assert result["answer"] == cases[name]["answer"] and events[-1]["kind"] == "finished"
                assert replay(result, require_references=True)["metrics"]["model_calls"] == 0


def audit(root, expanded, http):
    receipts = RegisteredReceiptReplay(root)
    results, summaries = {}, {}
    for key, (question, max_tools, *expected) in CASES.items():
        results[key] = execute(root, question, max_tools)
        summaries[key] = check_result(results[key], receipts, expected)
    assert summaries["export"]["linked_kernels"] == 15 and summaries["two_facts"]["linked_kernels"] == 639
    assert "仍需当次运行配置" in results["causal_question"]["answer"]["answer"]
    mutations = (
        lambda row: row["trace"][0]["arguments"].pop("view"),
        lambda row: row["trace"][1]["arguments"].update(version="2.6"),
        lambda row: row["answer"]["window_coverage"]["documents"][0].update(version="2.6"),
        lambda row: row["answer"]["window_coverage"]["trace"].update(trace_index=1),
        lambda row: row["answer"]["claims"][-1]["claim"].update(citations=["E1"]),
    )
    for mutate in mutations:
        changed = deepcopy(results["export"])
        mutate(changed)
        try:
            replay(changed, require_references=True)
        except ReplayError:
            continue
        raise AssertionError("Replay accepted a changed compound receipt or answer")
    expanded_version = check_result(execute(expanded, f"{WINDOW} {EXPORT_26}", 8), RegisteredReceiptReplay(expanded),
                                    ("answered", "verified", ("verified",)))
    assert expanded_version["documents"][0]["version"] == "2.6"
    interface_cases = ("export", "missing_version", "missing_window", "strict")
    if http:
        check_http(root, {name: results[name] for name in interface_cases})
    return {"cases": summaries, "supplemental_release": expanded_version,
            "offline_mutations_rejected": len(mutations), "http_cases": len(interface_cases) if http else 0,
            "new_model_generations": 0, "new_gpu_measurements": 0, "independent_cases": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--expanded", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--http", action="store_true")
    args = parser.parse_args()
    write_json(args.output, audit(args.root.resolve(), args.expanded.resolve(), args.http))


if __name__ == "__main__":
    main()
