"""Check bilingual percentile requests against registered measurements and gaps over HTTP/SSE."""

import argparse
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx

REPO = Path.cwd().resolve()
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.audit_eval_numbers import targets
from agent.audit_evidence_rebuild import EAGER, GRAPH
from agent.claim_verification import CONTROLLED, GPU_EVENT, SYNCHRONIZED_WALL, rounded, timing_basis
from agent.comparison_attribution import METRIC_PARTIAL
from agent.comparison_refusals import CODE as METRIC_GAP
from agent.demo import make_request
from agent.evidence import EvidenceCatalog
from agent.model_outage_probe import service
from agent.observability import replay
from agent.ollama_local import Ollama
from agent.release_evaluation import audit_answer


EXACT = f"Compare baseline {EAGER} and treatment {GRAPH} using"
EXACT_ZH = f"比较基线 {EAGER} 和处理组 {GRAPH} 的"
P50 = (GPU_EVENT, "p50")
P95 = (GPU_EVENT, "p95")
P99 = (GPU_EVENT, "p99")
P999 = (GPU_EVENT, "p99.9")
WALL95 = (SYNCHRONIZED_WALL, "p95")
LATENCY95 = ("request_latency", "p95")
CASES = {
    "english-percentile": (f"{EXACT} GPU Event 95th percentile.", (P95,), ()),
    "chinese-percentile": (f"{EXACT_ZH}同步墙钟第 95 百分位数。", (WALL95,), ()),
    "fractional-tail": (f"{EXACT} GPU Event P99.9.", (), (P999,)),
    "fractional-tail-words": (f"{EXACT} GPU Event 99.95th percentile.", (), ((GPU_EVENT, "p99.95"),)),
    "two-clocks-in-words": (f"{EXACT} GPU Event 50th percentile and synchronized wall 95th percentile.", (P50, WALL95), ()),
    "mixed-request-in-words": (f"{EXACT} GPU Event 50th percentile and E2E latency 99.9th percentile.",
                               (P50,), (("request_latency", "p99.9"),)),
    "named-batch-fullwidth": (f"在批次 {CONTROLLED} 比较 encoder B1/S128 FP16 eager 和 Graph，"
                              "100 次预热，CUDA Event 第９５百分位。", (P95,), ()),
    "request-tail-default-sources": (f"{EXACT} E2E P95.", (), (LATENCY95,)),
    "control-gpu-p95": (f"{EXACT} GPU Event P95.", (P95,), ()),
    "control-gpu-p99": (f"{EXACT} GPU Event P99.", (), (P99,)),
    "control-mixed": (f"{EXACT} synchronized wall P95 and end-to-end request P95.", (WALL95,), (LATENCY95,)),
}


def raw_numbers(root):
    catalog = EvidenceCatalog(root, root / "evidence.sqlite")
    fields = [SimpleNamespace(cohort=CONTROLLED, case="encoder-b1-s128-fp16", warmup=100,
                              basis=basis, field="baseline_p95") for basis in (GPU_EVENT, SYNCHRONIZED_WALL)]
    return targets(catalog, [SimpleNamespace(numbers=fields)])


def shared_model_fixture():
    source = Path(__file__).resolve().parents[1] / "model_retry_probe.py"
    spec = spec_from_file_location("agent.p105_model_fixture", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.model_fixture(select_all_candidates=True)


def observed(result, raw):
    metrics = replay(result, require_references=True)["metrics"]
    audit_answer(result)
    checked = {}
    for row in result["answer"]["claims"]:
        items = row.get("measurements", [row["claim"]] if row["claim"]["kind"] == "measurement" else [])
        for item in items:
            basis, field = timing_basis(item.get("basis")), item["field"]
            registered = raw.get((item["cohort"], item["case"], item["warmup"], basis))
            if registered is None:
                raise ValueError("A displayed timing value is outside the target cohort and condition")
            unit = "%" if field.endswith("_percent") else "ms"
            denominator = item["denominator_ms"]
            base = "baseline_p95" if "p95" in field else "baseline_p50"
            assert rounded(registered[field], item["display"]) and item["unit"] == unit
            assert rounded(registered[base], denominator) if unit == "%" else denominator is None
            checked[basis, field] = {"basis": basis, "field": field, "display": item["display"],
                                     "unit": unit, "denominator_ms": denominator}
    answer = result["answer"]
    proof = answer.get("refusal_evidence", {})
    if proof.get("code") == METRIC_PARTIAL:
        gaps = [(row["basis"], row["percentile"]) for row in proof["missing_metrics"]]
    elif proof.get("code") == METRIC_GAP:
        gaps = [(proof["requested_basis"], proof["requested_percentile"])]
    else:
        gaps = []
    if gaps:
        event = result["trace"][proof["trace_index"]]
        assert event["name"] == "compare_runs" and event["result"]["data"]["condition"]["cohort"] == CONTROLLED
    return {"status": answer["status"], "measurements": list(checked.values()), "reported_gaps": sorted(gaps),
            "model_calls": metrics["model_calls"], "tool_calls": metrics["tool_calls"],
            "citations": len(answer["references"])}, set(checked), set(gaps)


def exercise(client, raw, selected):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + token
    rows = {}
    for case, (question, expected, missing) in CASES.items():
        if case not in selected:
            continue
        sources = ["experiment"] if case.startswith("control-") or case in {"fractional-tail", "english-percentile"} else []
        _, result, events = make_request(client, case, {"question": question, "required_sources": sources})
        row, actual, gaps = observed(result, raw)
        expected_status = "partial_answer" if expected and missing else "answered" if expected else "insufficient_evidence"
        fields = {(basis, field) for basis, p in expected for field in (
            f"baseline_{p}", f"treatment_{p}", "relative_change_percent" if p == "p50" else "relative_p95_change_percent")}
        row["passed"] = row["status"] == expected_status and actual == fields and gaps == set(missing)
        assert events[0]["kind"] == "created" and events[-1]["kind"] == "finished"
        rows[case] = row
    return {"cases": rows, "passed": sum(row["passed"] for row in rows.values()),
            "independent_questions": 0, "new_gpu_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observe-baseline", action="store_true")
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--live-model-port", type=int)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    selected = set(args.case or CASES)
    live = Ollama(output_tokens=850, port=args.live_model_port) if args.live_model_port else None
    if live:
        metadata = live.describe()
        fixture = nullcontext((args.live_model_port, None))
    else:
        fixture = shared_model_fixture()
    with TemporaryDirectory(prefix="profiler-percentile-requests-") as scratch, fixture as (model_port, model):
        if model is not None:
            model["mode"] = "ready"
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
            REPO, Path(scratch), client, port, None, None, root, root / "evidence.sqlite",
            root / "corpus.sqlite", options=("--model-port", str(model_port)),
        ):
            report = exercise(client, raw_numbers(root), selected)
    report["model_fixture"] = live is None
    if live:
        assert live.describe() == metadata
        report["model"] = {"name": metadata["name"], "digest": metadata["digest"]}
    if not args.observe_baseline and report["passed"] != len(selected):
        raise RuntimeError(f"Unexpected percentile results: {[name for name, row in report['cases'].items() if not row['passed']]}")
    write_json(args.output, report)


if __name__ == "__main__":
    main()
