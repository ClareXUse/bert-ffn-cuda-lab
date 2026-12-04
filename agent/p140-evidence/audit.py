"""Validate ambiguity controls and replay the last complete public model run."""

import argparse
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import httpx
from pydantic import TypeAdapter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.audit_citation_replay import open_archive
from agent.demo import DEMO_BUDGET, make_request
from agent.eval_freeze import Case, Label
from agent.model_outage_probe import service
from agent.observability import ReplayError, replay
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_scored_cells
from agent.scoped_evidence import (TIMING_CLOCK_BINDING_AMBIGUOUS, explicit_percentiles,
                                  timing_basis_requests, timing_request_percentiles)
from agent.task_evidence import verify_payload
from agent.task_store import TaskSpec


TIMING = "Compare P00 encoder B1/S128 FP16 eager and Graph at W100. "
AMBIGUOUS = TIMING + "Using GPU Event and synchronized wall, report P50 or P95 for both modes."
RESOLVED = TIMING + "Report GPU Event P50 and synchronized wall P95."


def parse_controls():
    gpu, wall = "gpu_event", "synchronized_wall"
    cases = {
        "reference_ambiguity": (AMBIGUOUS, ()),
        "explicit_shared": (TIMING + "Report P50 and P95 in both clocks, GPU Event and synchronized wall.",
                            ((gpu, ("p50", "p95")), (wall, ("p50", "p95")))),
        "exclude_unsupported": (TIMING + "Report GPU Event P95, but ignore synchronized wall P99.", ((gpu, ("p95",)),)),
        "keep_conjoined_percentiles": (TIMING + "Report GPU Event P50 and P99 / synchronized wall P95.",
                                       ((gpu, ("p50", "p99")), (wall, ("p95",)))),
        "reversed_clock_phrases": (TIMING + "P50 from GPU Event / P95 from synchronized wall.",
                                   ((gpu, ("p50",)), (wall, ("p95",)))),
    }
    for name, (question, expected) in cases.items():
        parsed = timing_basis_requests(question, explicit_percentiles(question))
        assert parsed == expected, (name, parsed)
    assert timing_request_percentiles(cases["exclude_unsupported"][0]) == ("p95",)
    return {name: value[1] for name, value in cases.items()}


def check_ambiguity(root):
    with TemporaryDirectory(prefix="profiler-clock-ambiguity-") as temp, socket.socket() as model:
        model.bind(("127.0.0.1", 0))
        upstream = model.getsockname()[1]
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
            REPO, Path(temp), client, port, None, upstream, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(upstream)),
        ):
            owner = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {owner}"
            settings = {"question": AMBIGUOUS, "required_sources": ["experiment"]}
            task_id, result, events = make_request(client, "ambiguous-clock", settings)
            task = client.get(f"/v1/tasks/{task_id}").raise_for_status().json()
            spec = TaskSpec.model_validate({**settings, "budget": DEMO_BUDGET}).model_dump(mode="json")
            audit = verify_payload({"task": task, "spec": spec, "events": events,
                                    "event_receipt": {"count": len(events), "cursor": events[-1]["id"]}}, root=root)
    assert result["trace"] == [{"event": "answer_check", "code": TIMING_CLOCK_BINDING_AMBIGUOUS,
                                "scope_receipt_version": 1}]
    assert audit["status"] == "insufficient_evidence" and audit["tool_receipts"] == 0
    try:
        replay(result | {"question": RESOLVED}, require_references=True)
    except ReplayError:
        pass
    else:
        raise AssertionError("Clarification was accepted for a fully bound timing request")
    return {"status": audit["status"], "tool_calls": result["tool_calls"], "model_calls": 0, "tampering_rejected": True}


def public_archive(root, prepared):
    with TemporaryDirectory(prefix="profiler-clock-public-") as folder:
        records = Path(folder) / "public"
        previous = REPO / "agent/p139-evidence/candidate"
        open_archive(previous, records)
        gold = prepared / "development"
        cases = TypeAdapter(list[Case]).validate_json((gold / "questions.json").read_bytes())
        labels = {item.id: item for item in TypeAdapter(list[Label]).validate_json((gold / "labels.json").read_bytes())}
        raw = (records / "run.json").read_bytes()
        scores, total, quality = audit_scored_cells(
            records, json.loads(raw), raw, (records / "summary.json").read_bytes(), cases, labels,
            registered_receipts=RegisteredReceiptReplay(root),
        )
    return {"case_count": total, "deterministic_gates": scores["agent_trace_documents"]["deterministic_gate"],
            "registered_receipts": quality["registered_receipts_by_arm"]["agent_trace_documents"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    write_json(args.output, {"parse_cases": parse_controls(), "clarification": check_ambiguity(root),
                             "previous_public_archive": public_archive(root, args.prepared)})


if __name__ == "__main__":
    main()
