"""Check Trace field scope and source receipts through the HTTP service."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

import httpx

from .assemble_development import write_json
from .claim_verification import trace_artifacts
from .demo import make_request
from .evidence_dispatch_probe import slow_model
from .eval_freeze import hash_bytes
from .evaluation_snapshot import encode
from .model_outage_probe import RUN, service
from .observability import replay
from .ollama_local import Ollama
from .trace_requests import checked_trace_gap


COUNT = "kernel_events"
UNION = "kernel_union_us"
ELAPSED = "kernel_duration_sum_us"
GAP = "gaps_within_kernel_span_us"
OCCUPANCY = "sm_occupancy"
CASES = (
    ("record-en", f"For profiler trace {RUN}, record the kernel event count.", (COUNT,), ()),
    ("record-context", f"For trace {RUN} record the total kernel duration.", (ELAPSED,), ()),
    ("show-en", f"Could you show the kernel event count for trace {RUN}?", (COUNT,), ()),
    ("return-en", f"Trace {RUN}: return the kernel interval union.", (UNION,), ()),
    ("display-en", f"Display the gap time for trace {RUN}.", (GAP,), ()),
    ("retrieve-en", f"Retrieve the kernel event count from trace {RUN}.", (COUNT,), ()),
    ("record-zh", f"Trace {RUN}，请只记录 Kernel 事件数。", (COUNT,), ()),
    ("return-zh", f"Trace {RUN}，返回 Kernel 事件数和区间并集。", (COUNT, UNION), ()),
    ("excluded-en", f"Trace {RUN}: record the kernel event count, excluding gap time.", (COUNT,), ()),
    ("excluded-zh", f"Trace {RUN}，记录 Kernel 事件数，不要区间并集。", (COUNT,), ()),
    ("partial-en", f"Trace {RUN}: record the kernel event count and SM occupancy.", (COUNT,), (OCCUPANCY,)),
    ("partial-zh", f"Trace {RUN}，请显示 Kernel 事件数和 SM 占用率。", (COUNT,), (OCCUPANCY,)),
    ("missing-en", f"Display the measured SM occupancy for trace {RUN}.", (), (OCCUPANCY,)),
    ("broad-control", f"Summarize the kernel interval metrics for trace {RUN}.", (COUNT, ELAPSED, UNION, GAP), ()),
    ("report-control", f"Report the kernel event count for trace {RUN}.", (COUNT,), ()),
)


def exercise(client):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + token
    direct = client.post("/v1/tools/summarize_trace", json={"run_id": RUN}).raise_for_status().json()
    source_hashes = {row["source_id"]: row["sha256"] for row in direct["sources"]}
    expected_sources = {f"{RUN}/{name}": source_hashes[f"{RUN}/{name}"] for name in trace_artifacts(RUN)}
    cases = {}
    for name, question, fields, missing in CASES:
        question += " Probe model-first."
        _, result, events = make_request(client, name, {"question": question, "required_sources": ["experiment"]})
        replay(result, require_references=True)
        answer = result["answer"]
        metrics = [metric for claim in answer.get("claims", []) for metric in claim.get("trace_metrics", [])]
        shown = {metric["field"]: metric["value"] for metric in metrics}
        tools = [step for step in result["trace"] if step["event"] == "tool"]
        generations = sum(step["event"] == "model" for step in result["trace"])
        status = "partial_answer" if fields and missing else "insufficient_evidence" if missing else "answered"
        answer_sources = {row["source_id"]: row["sha256"] for row in answer["references"]}
        passed = (len(metrics) == len(fields) and set(shown) == set(fields)
                  and all(metric["unit"] == ("count" if metric["field"] == COUNT else "us") for metric in metrics)
                  and all(value == direct["data"][field] for field, value in shown.items())
                  and answer["status"] == result["stop_reason"] == status
                  and answer_sources == (expected_sources if fields else {})
                  and (not missing or (not generations and checked_trace_gap(result, RUN, missing))))
        if (len(tools) != 1 or tools[0]["name"] != "summarize_trace" or tools[0]["result"] != direct
            or events[0]["kind"] != "created" or events[-1]["kind"] != "finished"):
            raise ValueError(f"The service did not preserve the registered tool receipt and SSE events for {name}")
        cases[name] = {"passed": passed, "expected_fields": fields, "expected_missing": missing,
                       "reported_fields": sorted(shown), "status": result["stop_reason"], "model_calls": generations,
                       "result": result, "events": events}
        print(name, cases[name]["status"], passed, flush=True)
    return {"trace_receipt_sha256": hash_bytes(encode(direct)), "cases": cases,
            "passed": sum(row["passed"] for row in cases.values()), "total": len(cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Prepared evidence snapshot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=Path.cwd(), help="Checkout that runs the HTTP service")
    parser.add_argument("--with-model", action="store_true", help="Use the pinned locally running Qwen model")
    parser.add_argument("--observe", action="store_true", help="Save results from a baseline with scope gaps")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    root = args.root.resolve(strict=True)
    model = Ollama(output_tokens=850).describe() if args.with_model else None
    upstream = nullcontext((0, None, None, [])) if args.with_model else slow_model()
    with TemporaryDirectory(prefix="profiler-trace-wording-", ignore_cleanup_errors=True) as folder, upstream as fixture:
        temp = Path(folder)
        flag = temp / "model-fixture"
        if not args.with_model:
            flag.touch()
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=40, trust_env=False) as client, service(
            args.workdir, temp, client, port, flag, fixture[0], root, root / "evidence.sqlite", root / "corpus.sqlite"
        ):
            output = exercise(client)
    if model is not None and model != Ollama(output_tokens=850).describe():
        raise ValueError("The pinned model changed during the probe")
    write_json(args.output, {"model": model, **output})
    print(json.dumps({key: output[key] for key in ("passed", "total")}))
    return 0 if args.observe or output["passed"] == output["total"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
