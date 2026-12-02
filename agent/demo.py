"""Run the profiler release demonstrations and record verifiable results."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time

import httpx

from .claim_verification import CONTROLLED, LEGACY
from .joint_evidence import GRAPH_QUERY
from .observability import replay
from .ollama_local import Ollama
from .runtime import Budget, run
from .service_smoke import read_events
from .smoke_runtime import DelayFirstDocument
from .task_store import TERMINAL, TaskSpec

DEMO_BUDGET = Budget(total_seconds=120, model_timeout=40, tool_timeout=10)


def demo_cases():
    guide = Path(__file__).parent / "eval" / "guided-questions.json"
    joint = next(row for row in json.loads(guide.read_bytes()) if row["id"] == "joint-legacy-ffn")
    return {
        "mentor-warmup": {
            "question": "核对 RTX 3090 旧批次 FP16 encoder B1/S128 的预热案例。先取旧批 Graph 运行的元数据。"
                        "在 scripts/round2_probe.py 的 run 中分别查 graph.replay warmup 和 writer.writerow assert_close。"
                        "核对额外预热和采样间操作。只提交 legacy_sequence，引用实际运行及两段源码。",
            "cohort": LEGACY, "required_sources": ["experiment", "code"],
        },
        "joint-legacy": {key: joint[key] for key in ("question", "cohort", "docs_version", "required_sources")},
        "joint-p00": {
            "question": "For P00 encoder B1/S128 FP16 at warmup 100, compare eager and CUDA Graph process P50s "
                        "and relative change. What does the implementation do around sampling, and why can replay "
                        "affect CPU submission according to PyTorch 2.7?",
            "cohort": CONTROLLED, "docs_version": "2.7", "required_sources": ["experiment", "code", "official_docs"],
        },
        "missing-version": {
            "question": "实际用 search_docs 找 PyTorch 2.5 的 CUDAGraph capture 依据。只接受指定版本，缺失就说明证据不足。",
            "docs_version": "2.5", "required_sources": ["official_docs"],
        },
        "tool-recovery": {
            "question": "根据 PyTorch 2.7 文档说明 CUDA Graph replay 如何减少主机提交开销，引用机制章节。",
            "docs_version": "2.7", "required_sources": ["official_docs"],
        },
    }


def make_request(client, case, configuration):
    spec = TaskSpec.model_validate(configuration).model_dump(mode="json")
    spec["budget"] = vars(DEMO_BUDGET)
    response = client.post("/v1/tasks", json={"request_id": case, "spec": spec})
    task_id = response.raise_for_status().json()["task_id"]
    path = f"/v1/tasks/{task_id}"
    events = read_events(client, task_id, first_only=True)
    if len(events) != 1 or events[0]["kind"] != "created":
        raise RuntimeError("Missing initial SSE event")
    client.post(path + "/resume").raise_for_status()
    deadline = time.monotonic() + 145
    while time.monotonic() < deadline:
        after = events[-1]["id"]
        batch = read_events(client, task_id, after)
        if any(event["id"] <= after for event in batch):
            raise RuntimeError("SSE reconnect repeated an already read event")
        events.extend(batch)
        if any(event["kind"] == "worker_error" for event in batch):
            raise RuntimeError("HTTP worker failed before completing the demo")
        task = client.get(path).raise_for_status().json()
        if task["status"] in TERMINAL:
            return task_id, task["result"], events
    raise RuntimeError("HTTP demo task did not finish")


def one_retry():
    initial = yield "search_docs", {"query": "CUDA Graph replay host submission", "kind": "official_docs", "limit": 2}
    if initial.error and initial.error.code == "tool_timeout":
        yield "search_docs", {"query": GRAPH_QUERY, "kind": "official_docs", "limit": 2}


def tool_recovery(conf, model, root, db, corpus):
    result = run(conf["question"], model, DelayFirstDocument(root, db, corpus), budget=DEMO_BUDGET,
                 docs_version=conf["docs_version"], required_sources=conf["required_sources"],
                 verify_claims=True, workflow=one_retry())
    return None, result, []


def passed(case, result):
    answer = result["answer"]
    claims = [row["claim"] for row in answer.get("claims", []) if row["check_status"] == "deterministic_checks_passed"]
    facts = {item.get("fact") for item in claims}
    tools = [event for event in result["trace"] if event["event"] == "tool"]
    codes = [(event["result"].get("error") or {}).get("code") for event in tools]
    if case == "missing-version":
        return answer["status"] == "insufficient_evidence" and "source_version_missing" in codes and not answer["citations"]
    if answer["status"] != "answered":
        return False
    sources = {ref["kind"] for ref in answer["references"]}
    if case == "mentor-warmup":
        return "legacy_sequence" in facts and {"experiment", "code"} <= sources
    if case == "tool-recovery":
        return ("cuda_graph_launch" in facts and len(tools) == 2 and codes == ["tool_timeout", None]
                and tools[0]["arguments"]["query"] != tools[1]["arguments"]["query"])
    sequence = "legacy_sequence" if case == "joint-legacy" else "controlled_sequence"
    return (sources == {"experiment", "code", "official_docs"} and {sequence, "cuda_graph_launch"} <= facts
            and any(item["kind"] == "timing_summary" for item in claims))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = demo_cases()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    for name in ("root", "db", "corpus", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--case", action="append", choices=cases)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    raw = args.output / "raw"
    raw.mkdir()
    summary = {}
    model = Ollama(output_tokens=850)
    details = model.describe()
    try:
        with httpx.Client(base_url=args.url, timeout=40, trust_env=False) as client:
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = "Bearer " + token
            for case in args.case or cases:
                if case == "tool-recovery":
                    task_id, result, events = tool_recovery(cases[case], model, args.root, args.db, args.corpus)
                else:
                    task_id, result, events = make_request(client, case, cases[case])
                path = raw / f"{case}.json"
                write(path, {"task_id": task_id, "result": result, "events": events})
                summary[case] = {"passed": passed(case, result), "stop_reason": result["stop_reason"],
                                 "injected_fault": "first_distinct_document_call_times_out" if case == "tool-recovery" else None,
                                 "tool_origins": [row["name"] for row in result["trace"]
                                                  if row.get("origin") == "required_source_completion"]}
                write(args.output / f"{case}.json", {"case": case, **summary[case],
                      "raw_sha256": sha256(path.read_bytes()).hexdigest(), "answer": result["answer"],
                      "sse_kinds": [event["kind"] for event in events], "replay": replay(result)})
                print(case, summary[case], flush=True)
    finally:
        write(args.output / "summary.json", {"executed_utc": datetime.now(timezone.utc).isoformat(),
                                             "model": details, "scope": "targeted development demonstration",
                                             "cases": summary})
    return 0 if all(item["passed"] for item in summary.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
