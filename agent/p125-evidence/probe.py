"""Verify labeled native timing rounds from ordinary English and Chinese requests."""

import argparse
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.demo import make_request
from agent.eval_freeze import Case, Label
from agent.evaluate_answers import RELEASE_AGENT, run_case, score
from agent.evidence import EvidenceCatalog
from agent.model_outage_probe import service
from agent.native_timing_probe import GPU, WALL, WIN, WSL, recompute
from agent.observability import replay
from agent.ollama_local import Ollama
from agent.registered_receipts import RegisteredReceiptReplay
from agent.runtime import ToolTransport


CASES = (
    ("native-first-second-clocks",
     "WSL encoder B1/S128 FP32: first round GPU Event P50 and second round synchronized wall P95.",
     WSL, ((0, GPU, "p50"), (1, WALL, "p95"))),
    ("native-second-only",
     "Windows encoder B1/S128 FP32: report second round synchronized wall P95.",
     WIN, ((1, WALL, "p95"),)),
    ("native-first-both-clocks",
     "WSL encoder B1/S128 FP32: in the first round, report GPU Event P50 and synchronized wall P95.",
     WSL, ((0, GPU, "p50"), (0, WALL, "p95"))),
    ("native-long-shape-en",
     "Windows FP32 encoder with batch size 1 and sequence length 128: report GPU Event P95 for the first round.",
     WIN, ((0, GPU, "p95"),)),
    ("native-long-shape-zh",
     "WSL FP32 编码器，批量大小 1、序列长度 128，给出首轮 GPU Event P95 和次轮同步墙钟 P50。",
     WSL, ((0, GPU, "p95"), (1, WALL, "p50"))),
    ("native-third-round-absent",
     "Windows encoder B1/S128 FP32: report third round GPU Event P50.",
     WIN, ()),
)


class NoGeneration:
    def chat(self, *_args, **_kwargs):
        raise AssertionError("A scoped native timing lookup requested model generation")


def observe(result, label):
    answer = result["answer"]
    refs = {row["source_id"] for row in answer["references"]}
    observed = [claim["claim"]["run_id"] + f"/{row['round']}/{row['basis']}/{row['percentile']}"
                for claim in answer["claims"] for row in claim.get("native_metrics", ())]
    expected = [row.run_id + f"/{row.round}/{row.basis}/{row.percentile}" for row in label.native_timings]
    calculated = score(label, result)
    return {"passed": calculated["deterministic_gate"] and sorted(observed) == sorted(expected) and refs == set(label.source_ids),
            "observed": sorted(observed), "expected": sorted(expected), "status": result["stop_reason"],
            "answer_status": answer["status"], "tools": result["tool_calls"],
            "model_calls": sum(row["event"] in {"model", "model_error"} for row in result["trace"])}


def build_label(root, catalog, name, run_id, scope):
    measurements = recompute(root, catalog, run_id, scope)
    if not measurements:
        return Label(id=name, outcome="insufficient_evidence",
                     reviewer_checks=["The selected native baseline has only two recorded rounds."])
    return Label(id=name, outcome="answered", exact_native_fields=True,
                 source_ids=[f"{run_id}/{file}" for file in ("metadata.json", "raw.csv", "summary.csv")],
                 native_timings=[{"run_id": run_id, "round": round_, "basis": basis, "percentile": percentile,
                                  "value": value, "unit": "ms"}
                                 for (round_, basis, percentile), value in measurements.items()],
                 reviewer_checks=["Check the platform, round, clock, unit, and value against the raw CSV."])


def verify_http(root, cases, records):
    with TemporaryDirectory(prefix="profiler-native-ordinals-", ignore_cleanup_errors=True) as scratch, socket.socket() as blocked:
        blocked.bind(("127.0.0.1", 0))
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15, trust_env=False) as client, service(
            REPO, Path(scratch), client, port, None, blocked.getsockname()[1], root,
            root / "evidence.sqlite", root / "corpus.sqlite", options=("--model-port", str(blocked.getsockname()[1])),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {token}"
            for case in cases:
                _, result, events = make_request(client, case.id, {"question": case.question,
                                                                    "required_sources": case.required_sources})
                assert result["answer"] == records[case.id]["result"]["answer"]
                assert events[0]["kind"] == "created" and events[-1]["kind"] == "finished"
                assert not any(row["event"] in {"model", "model_error"} for row in result["trace"])
                records[case.id]["http"] = {"result": result, "events": events}


def run(root, *, baseline, through_service):
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    catalog, transport = EvidenceCatalog(root, db), ToolTransport(root, db, corpus)
    registered = RegisteredReceiptReplay(root, db=db, corpus=corpus)
    backend = Ollama(output_tokens=850) if baseline else NoGeneration()
    identity = backend.admit(8) if baseline else None
    cases, labels, reports, records = [], [], {}, {}
    for name, question, run_id, scope in CASES:
        case = Case(id=name, question=question, required_sources=["experiment"],
                    leakage_groups=["template:native-ordinary-round-phrasing", f"experiment:{run_id.split('/')[0]}-fp32"])
        label = build_label(root, catalog, name, run_id, scope)
        result = run_case(case, RELEASE_AGENT, backend, transport, None)
        checks = observe(result, label)
        reports[name] = checks
        records[name] = {"result": result, "label": label.model_dump(exclude_defaults=True)}
        cases.append(case)
        labels.append(label)
        if not baseline:
            assert checks["passed"] and checks["model_calls"] == 0, (name, checks)
            audit = registered.audit(row for row in result["trace"] if row["event"] == "tool")
            assert audit == {"matched_tool_receipts": 2, "skipped_non_catalog_failures": 0}
            replay(result, require_references=True)
    if through_service:
        verify_http(root, cases, records)
    return ({"cases": reports, "passed": sum(row["passed"] for row in reports.values()),
             "http_sse_cases": len(cases) if through_service else 0, "new_gpu_samples": 0},
            {"model": identity, "cases": records}, cases, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--before-live", action="store_true")
    parser.add_argument("--service", action="store_true")
    args = parser.parse_args()
    if args.before_live and args.service:
        parser.error("Run the old model baseline and the evidence-only service check separately")
    report, receipts, cases, labels = run(args.root.resolve(strict=True), baseline=args.before_live,
                                          through_service=args.service)
    if args.raw_output:
        write_json(args.raw_output, receipts)
    if args.bundle:
        args.bundle.mkdir(parents=True, exist_ok=True)
        write_json(args.bundle / "questions.json", [case.model_dump(exclude_defaults=True) for case in cases])
        write_json(args.bundle / "labels.json", [label.model_dump(exclude_defaults=True) for label in labels])
    write_json(args.output, report)


if __name__ == "__main__":
    main()
