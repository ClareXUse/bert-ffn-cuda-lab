"""Check mixed timing and attribution questions through the live HTTP/SSE service."""

import argparse
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

import httpx

from .assemble_development import write_json
from .audit_evidence_rebuild import EAGER, GRAPH, OLD_EAGER, OLD_GRAPH
from .claim_verification import CONTROLLED, LEGACY
from .comparison_attribution import CODE, METRIC_PARTIAL
from .comparison_refusals import CODE as METRIC_GAP
from .demo import demo_cases, make_request, passed as demo_passed
from .eval_freeze import hash_bytes
from .evaluation_snapshot import encode
from .model_outage_probe import service
from .observability import replay
from .ollama_local import Ollama
from .release_evaluation import audit_answer


SHAPE = (f"For cohort {CONTROLLED}, compare GPU Event P50 for encoder B1/S128 FP16 "
         "eager and Graph at warmup 100.")
EXACT = f"Compare baseline {EAGER} and treatment {GRAPH} using"
CASES = {
    "background": (SHAPE + " Which background GPU process caused the gap?", ("background_gpu_activity",), "p50"),
    "host-two-clocks": (EXACT + " GPU Event P50 and synchronized wall P95. Did host submission alone cause the gap?",
                        ("host_submission",), "p50-wall-p95"),
    "warmup-zh": (f"在批次 {LEGACY} 比较 encoder B1/S128 FP16 eager 和 Graph，100 次预热，GPU Event P50。"
                  "能否证明额外 replay 预热导致差异？", ("warmup_history",), "p50"),
    "two-topics": (SHAPE + " Can this prove host submission caused the difference? Was it due to background GPU activity?",
                   ("background_gpu_activity", "host_submission"), "p50"),
    "incompatible": (f"Compare baseline {OLD_EAGER} and treatment {GRAPH} using GPU Event P50. "
                     "Did host submission cause the gap?", (), "config_conflict"),
    "only-unavailable": (EXACT + " GPU Event P99. Did extra warmup cause the gap?", (), METRIC_GAP),
    "negated-control": (EXACT + " GPU Event P50. Do not attribute the gap to background GPU activity.", (), "p50"),
    "joint-p00": (demo_cases()["joint-p00"]["question"], (), "joint"),
    "gpu-partial": (SHAPE.replace("P50", "P50 and P99"), (), "mixed"),
    "wall-request-partial": (EXACT + " synchronized wall P95 and end-to-end request P95.",
                             (), "mixed"),
    "compound-zh": (f"在批次 {CONTROLLED} 比较 encoder B1/S128 FP16 eager 和 Graph，100 次预热，"
                    "GPU Event P50 和 P99，能否证明背景负载导致差异？", ("background_gpu_activity",), "mixed"),
    "legacy-wall-partial": (f"Compare baseline {OLD_EAGER} and treatment {OLD_GRAPH} using GPU Event P50 and P99 "
                            "and synchronized wall P95. Did extra replay warmup cause the gap?", ("warmup_history",), "mixed"),
}
MODEL_CASES = {"negated-control", "joint-p00"}
MIXED = {
    "gpu-partial": ([("gpu_event", ("p50",))], [{"basis": "gpu_event", "percentile": "p99"}]),
    "wall-request-partial": ([("synchronized_wall", ("p95",))], [{"basis": "request_latency", "percentile": "p95"}]),
    "compound-zh": ([("gpu_event", ("p50",))], [{"basis": "gpu_event", "percentile": "p99"}]),
    "legacy-wall-partial": ([("gpu_event", ("p50",)), ("synchronized_wall", ("p95",))],
                            [{"basis": "gpu_event", "percentile": "p99"}]),
}


def exercise(client, with_model):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + token
    comparison_hashes = {}
    for cohort, base, treatment in ((CONTROLLED, EAGER, GRAPH), (LEGACY, OLD_EAGER, OLD_GRAPH)):
        reply = client.post("/v1/tools/compare_runs", json={"baseline_id": base, "treatment_id": treatment})
        comparison_hashes[cohort] = hash_bytes(encode(reply.raise_for_status().json()))
    results = {}
    for name, (question, topics, target) in CASES.items():
        if name in MODEL_CASES and not with_model:
            continue
        spec = demo_cases()[name] if name == "joint-p00" else {"question": question, "required_sources": ["experiment"]}
        _, result, events = make_request(client, name, spec)
        checked = replay(result, require_references=True)["metrics"]
        audit_answer(result)
        answer = result["answer"]
        proof = answer.get("refusal_evidence", {})
        claims = answer["claims"]
        tools = [step for step in result["trace"] if step["event"] == "tool" and step["name"] == "compare_runs"]
        observed = next((hash_bytes(encode(step["result"])) for step in tools if step["result"]["status"] == "ok"), None)
        cohort = LEGACY if name in {"warmup-zh", "legacy-wall-partial"} else CONTROLLED
        expected = [("gpu_event", ("p50",))] + ([("synchronized_wall", ("p95",))] if target == "p50-wall-p95" else [])
        actual = [(row["claim"].get("basis", "gpu_event"), tuple(row["claim"].get("percentiles", ["p50"])))
                  for row in claims if row["claim"]["kind"] == "timing_summary"]
        if target == "mixed":
            wanted, missing = MIXED[name]
            passed = (answer["status"] == result["stop_reason"] == "partial_answer" and proof.get("code") == METRIC_PARTIAL
                      and proof.get("missing_metrics") == missing and tuple(proof.get("topics", ())) == topics
                      and actual == wanted and len(claims) == len(wanted)
                      and observed == comparison_hashes[cohort] and not checked["model_calls"])
        elif topics:
            passed = (answer["status"] == result["stop_reason"] == "partial_answer" and proof.get("code") == CODE
                      and tuple(proof.get("topics", ())) == topics and actual == expected and len(claims) == len(actual)
                      and observed == comparison_hashes[cohort] and not checked["model_calls"])
        elif target in {"config_conflict", METRIC_GAP}:
            passed = answer["status"] == result["stop_reason"] == "insufficient_evidence" and proof.get("code") == target
        elif target == "joint":
            passed = demo_passed(name, result) and checked["model_calls"] > 0
        else:
            passed = answer["status"] == "answered" and not proof and actual == expected
        if events[0]["kind"] != "created" or events[-1]["kind"] != "finished" or result["question"] != question:
            raise ValueError("Saved attribution question or task events did not match the HTTP request")
        results[name] = {"passed": passed, "comparison_sha256": observed, "model_calls": checked["model_calls"],
                         "status": result["stop_reason"], "result": result, "events": events}
        print(name, result["stop_reason"], passed, flush=True)
    return {"cases": results, "registered_comparisons": comparison_hashes,
            "passed": sum(row["passed"] for row in results.values()), "total": len(results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--with-model", action="store_true")
    parser.add_argument("--observe", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    root = args.root.resolve(strict=True)
    model = Ollama(output_tokens=850).describe() if args.with_model else None
    with TemporaryDirectory(prefix="profiler-attribution-", ignore_cleanup_errors=True) as folder, socket.socket() as blocked:
        temp = Path(folder)
        blocked.bind(("127.0.0.1", 0))
        flag = temp / "offline-model"
        if not args.with_model:
            flag.touch()
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=40, trust_env=False) as client, service(
            args.workdir, temp, client, port, flag, blocked.getsockname()[1], root, root / "evidence.sqlite", root / "corpus.sqlite"
        ):
            report = exercise(client, args.with_model)
    if model is not None and Ollama(output_tokens=850).describe() != model:
        raise ValueError("The model configuration changed during the attribution probe")
    write_json(args.output, {"model": model, **report})
    print(json.dumps({key: report[key] for key in ("passed", "total")}))
    return 0 if args.observe or report["passed"] == report["total"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
