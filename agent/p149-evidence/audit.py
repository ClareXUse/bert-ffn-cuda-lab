"""Replay the actual model probes, their registered evidence and the task API."""

import argparse
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import httpx

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.demo import make_request
from agent.eval_freeze import Label
from agent.evaluate_answers import EVAL_VERSION, RELEASE_AGENT, score
from agent.model_outage_probe import service
from agent.observability import ReplayError, replay
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_answer
from agent.release_preflight import verify_implementation, verify_snapshot
from agent.runtime import Budget, ToolTransport, run
from agent.trace_documents import DOCUMENT_CYCLE_EXPORT_VERIFIED, DOCUMENT_RECOVERY_ORIGIN

FIXTURE = import_module("agent.p133-evidence.probe")


def load(path):
    with ZipFile(path) as archive:
        assert archive.namelist() == ["run.json"]
        return json.loads(archive.read("run.json"))


def model_tape(result):
    return [{key: value for key, value in row.items() if key not in {"event", "attempt", "context_bytes"}}
            for row in result["trace"] if row["event"] == "model"]


def assess(raw, registry):
    results = raw["results"]
    summary = {}
    for row, label_row in zip(json.loads((HERE / "cases.json").read_bytes()),
                              json.loads((HERE / "labels.json").read_bytes()), strict=True):
        result = results[row["id"]]
        assert (result["question"], result["document_version"], result["required_sources"]) == (
            row["question"], row["docs_version"], row["required_sources"])
        audit_answer(result)
        view = replay(result, require_references=True)
        scorecard = score(Label.model_validate(label_row), result, evaluator_version=EVAL_VERSION)
        checked = registry.audit(event for event in result["trace"] if event["event"] == "tool")
        summary[row["id"]] = {
            "passes": scorecard["deterministic_gate"],
            "status": result["stop_reason"],
            "model_calls": view["metrics"]["model_calls"],
            "verified_tool_receipts": checked["matched_tool_receipts"],
            "proposals": sum(claim["check_status"] == "proposal_only" for claim in result["answer"]["claims"]),
        }
    return summary


def check_recovery(root, results, *, http):
    callback, export = (results[key] for key in ("callback-boundary", "multiple-cycle-export"))
    indices = [index for index, row in enumerate(callback["trace"]) if row.get("origin") == DOCUMENT_RECOVERY_ORIGIN]
    assert len(indices) == 2
    assert export["trace"][-1] == {"event": "answer_check", "code": DOCUMENT_CYCLE_EXPORT_VERIFIED}
    changed_order = deepcopy(callback)
    first, second = indices
    changed_order["trace"][first], changed_order["trace"][second] = (
        changed_order["trace"][second], changed_order["trace"][first])
    changed_query = deepcopy(callback)
    changed_query["trace"][second]["arguments"]["query"] = "loop overhead"
    changed_scope = deepcopy(export)
    changed_scope["question"] += " Cite only E1."
    changed_version = deepcopy(export)
    changed_version["document_version"] = "2.6"
    for changed in (changed_order, changed_query, changed_scope, changed_version):
        try:
            replay(changed, require_references=True)
        except ReplayError:
            continue
        raise AssertionError("A modified multi-paragraph answer passed replay")

    transport = ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")
    scope = {"required_sources": ["official_docs"], "docs_version": "2.7"}
    budget = Budget(**(callback["budget"] | {"max_tools": 2}))
    capped = run(callback["question"], FIXTURE.FrozenModel(model_tape(callback)), transport,
                 budget=budget, verify_claims=True, recover_docs=True, **scope)
    assert capped["stop_reason"] == "tool_budget_exhausted"
    assert sum(row.get("origin") == DOCUMENT_RECOVERY_ORIGIN for row in capped["trace"]) == 1
    replay(capped, require_references=True)
    if http:
        for row in (callback, export):
            with TemporaryDirectory(prefix="profiler-window-docs-") as folder, FIXTURE.upstream_model(
                model_tape(row),
            ) as upstream:
                with socket.socket() as reserve:
                    reserve.bind(("127.0.0.1", 0))
                    port = reserve.getsockname()[1]
                with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
                    REPO, Path(folder), client, port, None, upstream, root, root / "evidence.sqlite", root / "corpus.sqlite",
                    options=("--model-port", str(upstream)),
                ):
                    token = client.post("/v1/sessions").raise_for_status().json()["token"]
                    client.headers["Authorization"] = "Bearer " + token
                    _, result, events = make_request(client, "profiler-window-docs", {"question": row["question"], **scope})
                    assert result["answer"] == row["answer"] and events[-1]["kind"] == "finished"
                    replay(result, require_references=True)
    return {"mutations_rejected": 4, "exhaustion_preserved": True, "http_sse_checks": 2 if http else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--http", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    before, candidate = (load(HERE / name) for name in ("before.zip", "candidate.zip"))
    config = json.loads((HERE / "evaluation-config.json").read_bytes())
    assert candidate["configuration"] == config | {"arms": [RELEASE_AGENT]}
    assert before["configuration"]["model"] == config["model"]
    assert before["configuration"]["budget"] == config["budget"]
    verify_implementation(config)
    verify_snapshot(root, config)
    registry = RegisteredReceiptReplay(root)
    baseline, updated = (assess(raw, registry) for raw in (before, candidate))
    assert [row["passes"] for row in baseline.values()] == [True, False, False]
    assert all(row["passes"] and not row["proposals"] for row in updated.values())
    controls = check_recovery(root, candidate["results"], http=args.http)
    write_json(args.output, {"baseline": baseline, "candidate": updated, "controls": controls})


if __name__ == "__main__":
    main()
