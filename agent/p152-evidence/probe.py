"""Replay registered trace-window answers and their failures through the normal entry points."""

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
from agent.evidence import EvidenceCatalog, NATIVE_LAPTOP
from agent.model_outage_probe import service
from agent.observability import ReplayError, replay
from agent.profile_window_diagnosis import profile_window
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_answer
from agent.runtime import Budget, ToolTransport, run
from agent.runtime_tools import dispatch
from agent.trace_window_evidence import registry


ENCODER = "3090-wsl-20261201-01/024-encoder-b1-s128-fp32-profile-w10-p0"
FFN = "3090-wsl-20261201-01/025-ffn-b1-s128-fp32-profile-w10-p0"
WINDOWS = "3090-windows-20261201-01/024-ffn-b1-s128-fp32-profile-w10-p0"
QUESTIONS = {
    "encoder": f"在 {ENCODER} 的采集窗口内，核对 bert_encoder 主机标记和对应 kernel 的重叠与越界。",
    "standalone_ffn": f"报告 {FFN} 的采集边界和 bert_ffn 主机标记结束后才启动的 kernel 数。",
    "layer": f"Report the capture window and the bert.layer.11.ffn host marker overlap in {ENCODER}.",
    "windows": f"For {WINDOWS}, show the capture window and bert_ffn host marker records.",
    "cause": f"在 {FFN} 的采集窗口与 bert_ffn 主机标记中，能证明提前结束的原因吗？",
    "wrong_marker": f"在 {FFN} 的采集边界内，核对 bert_encoder 主机标记。",
    "missing_layer": f"Report the capture boundary and bert.layer.12.ffn host marker overlaps in {ENCODER}.",
}


class NoModel:
    def chat(self, *_args, **_kwargs):
        raise AssertionError("A registered window question should finish without a model")


def check_http(root, expected):
    with TemporaryDirectory(prefix="profiler-window-api-") as folder, socket.socket() as model, socket.socket() as port:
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
            for key in ("standalone_ffn", "windows", "wrong_marker", "cause"):
                _, result, events = make_request(client, "window-" + key.replace("_", "-"),
                                                 {"question": QUESTIONS[key], "required_sources": ["experiment"]})
                assert result["answer"] == expected[key]["answer"] and events[-1]["kind"] == "finished"
                assert replay(result, require_references=True)["metrics"]["model_calls"] == 0


def check_tool_edges(root, catalog, corpus):
    plain = dispatch(catalog, corpus, "summarize_trace", {"run_id": FFN}).data
    assert plain["kernel_events"] == 15 and "capture_window" not in plain
    assert dispatch(catalog, corpus, "summarize_trace",
                    {"run_id": FFN, "annotation": "bert_ffn"}).error.code == "invalid_arguments"
    assert dispatch(catalog, corpus, "summarize_trace",
                    {"run_id": FFN, "view": "window", "annotation": "../trace"}).error.code == "invalid_arguments"
    assert dispatch(catalog, corpus, "summarize_trace",
                    {"run_id": ENCODER, "view": "window", "annotation": "bert.layer.100.ffn"}).error.code == "evidence_unavailable"
    for query in (QUESTIONS["encoder"] + "同时报告端到端 P95。",
                  QUESTIONS["layer"].replace("bert.layer.11.ffn", "bert.layer.11")):
        assert profile_window(query, None, None, {"experiment"}, {"summarize_trace"}) is None
    laptop_run = next(row["id"] for row in catalog.list_runs()
                      if row["cohort"] == NATIVE_LAPTOP and row["mode"] == "profile")
    assert dispatch(catalog, corpus, "summarize_trace",
                    {"run_id": laptop_run, "view": "window"}).error.code == "evidence_unavailable"
    with TemporaryDirectory(prefix="profiler-window-modified-") as folder:
        target = Path(folder)
        report = registry()["report"]["path"]
        (target / report).parent.mkdir(parents=True)
        (target / report).write_bytes((root / report).read_bytes() + b" ")
        bad_catalog = EvidenceCatalog(target, catalog.db_path)
        assert dispatch(bad_catalog, corpus, "summarize_trace",
                        {"run_id": FFN, "view": "window"}).error.code == "integrity_error"
    return {"default_summary_kernel_events": 15, "invalid_arguments_rejected": 2, "non_window_queries_skipped": 2,
            "unregistered_windows_rejected": 2, "tampered_artifact_rejected": True}


def audit(root, *, http):
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    catalog = EvidenceCatalog(root, db)
    tools = ToolTransport(root, db, corpus)
    registered = RegisteredReceiptReplay(root)
    results, compact = {}, {}
    for key, question in QUESTIONS.items():
        result = run(question, NoModel(), tools, budget=Budget(max_tools=1),
                     verify_claims=True, bind_trace_docs=True, required_sources=["experiment"])
        audit_answer(result)
        assert replay(result, require_references=True)["metrics"]["model_calls"] == 0
        assert registered.audit(result["trace"][:1]) == {"matched_tool_receipts": 1, "skipped_non_catalog_failures": 0}
        evidence = result["answer"]
        results[key] = result
        summary = {"status": result["stop_reason"], "tool_calls": result["tool_calls"],
                   "verified_sources": len(evidence["references"]), "model_calls": 0}
        if evidence["claims"]:
            audit_row = evidence["claims"][0]["trace_window"]
            host = audit_row["host_range"]
            summary["original_trace_sha256"] = audit_row["original_trace_sha256"]
            summary["capture_status"] = audit_row["status"]
            summary["capture_us"] = audit_row["capture_window"]["duration_us"]
            summary["annotation"] = host["name"]
            summary["kernel_events"] = audit_row["recorded_events"]["kernels"]
            summary["linked_overlapping_after"] = [host[field] for field in (
                "linked_kernels", "linked_kernel_intervals_overlapping_host_range",
                "linked_kernels_starting_at_or_after_host_range_end")]
        else:
            summary["gap"] = evidence["refusal_evidence"]["code"]
        compact[key] = summary
    assert compact["encoder"]["linked_overlapping_after"] == [639, 585, 54]
    assert compact["standalone_ffn"]["linked_overlapping_after"] == compact["layer"]["linked_overlapping_after"] == [15, 0, 15]
    assert compact["layer"]["annotation"] == "bert.layer.11.ffn"
    assert compact["windows"]["capture_status"].startswith("failed") and not compact["windows"]["kernel_events"]
    assert compact["cause"]["status"] == "partial_answer"
    assert "原因仍需" in results["cause"]["answer"]["answer"]
    for key in ("wrong_marker", "missing_layer"):
        assert compact[key]["status"] == "insufficient_evidence" and compact[key]["gap"] == "evidence_unavailable"

    for mutate in (
        lambda row: row["answer"]["claims"][0]["trace_window"]["capture_window"].update(duration_us=1.0),
        lambda row: row["trace"][0]["result"]["data"]["host_range"].update(linked_kernels=16),
        lambda row: row["trace"][0]["arguments"].update(annotation="bert_encoder"),
        lambda row: row["trace"].pop(),
    ):
        changed = deepcopy(results["standalone_ffn"])
        mutate(changed)
        try:
            replay(changed, require_references=True)
        except ReplayError:
            continue
        raise AssertionError("A modified window answer or receipt passed offline replay")
    edges = check_tool_edges(root, catalog, corpus)
    if http:
        check_http(root, results)
    return {"cases": compact, "tool_edges": edges, "offline_mutations_rejected": 4,
            "http_roundtrips": 4 if http else 0, "new_gpu_measurements": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--http", action="store_true")
    args = parser.parse_args()
    write_json(args.output, audit(args.root.resolve(), http=args.http))


if __name__ == "__main__":
    main()
