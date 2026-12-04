"""Rebuild and inspect a locally served release candidate in one command."""

import argparse
import json
from pathlib import Path
import socket
from sqlite3 import DatabaseError
from subprocess import SubprocessError

import httpx

from .assemble_development import write_json
from .audit_evidence_rebuild import EAGER, GRAPH
from .comparison_refusals import CODE as COMPARISON_GAP
from .demo import demo_cases, make_request, passed
from .eval_freeze import hash_bytes
from .evaluation_snapshot import encode
from .evidence import EvidenceError, NATIVE_WSL
from .model_outage_probe import service
from .observability import replay
from .prepare_demo import prepare
from .preview_report import write_report
from .release_preflight import REPO, verify_release
from .service_smoke import COMPARE, check


def save_case(client, output, name, spec):
    _, result, events = make_request(client, name, spec)
    report = replay(result, require_references=True)
    check(events[0]["kind"] == "created" and events[-1]["kind"] == "finished", "SSE reached a terminal event")
    name_path = f"{name}.json"
    path = output / name_path
    write_json(path, {"result": result, "events": events})
    return result, {"stop_reason": result["stop_reason"], "tool_calls": report["metrics"]["tool_calls"],
                    "model_calls": report["metrics"]["model_calls"], "sse_end": events[-1]["kind"],
                    "receipt": f"receipts/{name_path}", "sha256": hash_bytes(path.read_bytes())}


def inspect_tasks(client, output, preflight, with_model):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + token
    result, missing = save_case(client, output, "unregistered-p99", {
        "question": "For cohort 3090-p00-20261202-02, compare GPU Event P99 for encoder B1/S128 FP16 "
                    "eager and Graph at warmup 100.", "required_sources": ["experiment"]})
    proof = result["answer"]["refusal_evidence"]
    check((result["stop_reason"], proof["code"], proof["requested_basis"], proof["requested_percentile"]) ==
          ("insufficient_evidence", COMPARISON_GAP, "gpu_event", "p99")
          and (missing["tool_calls"], missing["model_calls"]) == (2, 0), "P99 refusal is backed by comparison data")

    profiles = preflight["native_baseline"]["platforms"][NATIVE_WSL]["profile_captures"]
    target = next(row for row in profiles if "-encoder-" in row["run_id"])
    run_id = target["run_id"]
    expected = next(row for row in target["metrics"] if row["field"] == "kernel_events")
    result, trace = save_case(client, output, "partial-trace", {
        "question": f"Trace {run_id}: kernel event count and kernel interval union?", "required_sources": ["experiment"]})
    answer = result["answer"]
    proof = answer["refusal_evidence"]
    check(result["stop_reason"] == "partial_answer" and (trace["tool_calls"], trace["model_calls"]) == (1, 0)
          and proof["missing_metrics"] == ["kernel_union_us"]
          and proof["original_trace_sha256"] == target["original_trace_sha256"]
          and answer["claims"][0]["trace_metrics"] == [expected], "partial Trace is bound to the registered digest")
    cases = {"unregistered-p99": missing, "partial-trace": trace}
    if with_model:
        result, joint = save_case(client, output, "joint-p00", demo_cases()["joint-p00"])
        check(passed("joint-p00", result) and joint["model_calls"] > 0, "the actual model returned verified three-source evidence")
        cases["joint-p00"] = joint
    return cases


def preview(output, *, evidence=None, doc_cache=None, with_model=False):
    output = output.resolve()
    output.mkdir(parents=True)
    if evidence is None:
        root = output / "evidence"
        prepare(REPO, root, doc_cache or output / "doc-cache", offline=doc_cache is not None,
                docs_via_curl=doc_cache is None)
    else:
        root = evidence.resolve(strict=True)
    receipts = output / "receipts"
    receipts.mkdir()
    work = output / "service"
    work.mkdir()
    with socket.socket() as unavailable:
        unavailable.bind(("127.0.0.1", 0))
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        model_gate = work / "local-model-unavailable"
        if not with_model:
            model_gate.touch()
        location = f"http://127.0.0.1:{port}"
        with httpx.Client(base_url=location, timeout=40, trust_env=False) as client, service(
                REPO, work, client, port, model_gate, unavailable.getsockname()[1], root, root / "evidence.sqlite",
                root / "corpus.sqlite"):
            preflight = verify_release(root, output / "preflight", check_model=with_model, service_url=location)
            cases = inspect_tasks(client, receipts, preflight, with_model)
            comparison = client.post("/v1/tools/compare_runs", json=COMPARE).raise_for_status().json()
            expected = next(row["sha256"] for row in preflight["tool_receipts"]
                            if row["tool"] == "compare_runs" and row["error"] is None
                            and row["arguments"] == {"baseline_id": EAGER, "treatment_id": GRAPH})
            check(hash_bytes(encode(comparison)) == expected, "saved positive comparison matches the pinned receipt")
            write_json(receipts / "registered-comparison.json", comparison)
    summary = {"format": "profiler-reviewer-preview/1", "scope": "public release preview",
               "evaluator_version": preflight["evaluator_version"], "public_cases": preflight["development_bundle"]["count"],
               "source_snapshot": preflight["portable_source_snapshot"], "service": preflight["service"],
               "model_enabled": with_model, "model_calls": sum(row["model_calls"] for row in cases.values()),
               "registered_comparison": {"receipt": "receipts/registered-comparison.json",
                    "sha256": hash_bytes((receipts / "registered-comparison.json").read_bytes())},
               "cases": cases, "independent_cases": 0, "human_ratings": 0}
    data = comparison["data"]
    titles = {"unregistered-p99": "未登记的 GPU Event P99", "partial-trace": "部分 Trace 指标",
              "joint-p00": "模型三源联合核对"}
    lines = ["# Profiler Agent 预览", "",
             f"已核验并导出 {summary['public_cases']} 道公开开发题的评测包。"
             " HTTP 和 MCP 返回相同的比较与文档结果。独立留出评测另行执行。", "",
             f"P00 的 eager 和 Graph 进程 P50 中位数分别为 {data['baseline']['process_p50_median']:.4f} ms"
             f" 和 {data['treatment']['process_p50_median']:.4f} ms。"
             f"以 eager 为分母的相对变化为 {data['relative_change_percent']:+.4f}%。"
             " [比较回执](receipts/registered-comparison.json)", "",
             "| 场景 | 终态 | 工具调用 | 模型调用 |", "| --- | --- | ---: | ---: |"]
    lines.extend(f"| [{titles[name]}]({row['receipt']}) | `{row['stop_reason']}` | "
                 f"{row['tool_calls']} | {row['model_calls']} |" for name, row in cases.items())
    lines.extend(["", "[预检报告](preflight/preflight.json) · [评测配置](preflight/evaluation-config.json)", ""])
    with (output / "PREVIEW.md").open("x", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(lines))
    write_json(output / "preview.json", summary)
    write_report(output, output / "PREVIEW.html")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--evidence", type=Path, help="Use an existing prepared evidence directory")
    inputs.add_argument("--doc-cache", type=Path, help="Rebuild from a previously verified document cache")
    parser.add_argument("--with-model", action="store_true", help="Verify and use the pinned local Ollama model")
    args = parser.parse_args()
    try:
        report = preview(args.output, evidence=args.evidence, doc_cache=args.doc_cache, with_model=args.with_model)
    except (OSError, SubprocessError, DatabaseError, EvidenceError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        parser.exit(2, f"Release preview failed: {exc}\n")
    print(json.dumps({key: report[key] for key in ("public_cases", "model_calls", "service")}))


if __name__ == "__main__":
    main()
