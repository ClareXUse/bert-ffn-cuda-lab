"""Check registered documentation refocusing with saved model replies and the task API."""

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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.demo import DEMO_BUDGET, make_request
from agent.model_outage_probe import service
from agent.observability import ReplayError, replay
from agent.registered_receipts import RegisteredReceiptReplay
from agent.eval_freeze import FreezeError
from agent.release_evaluation import audit_answer
from agent.runtime import Budget, ToolTransport, run
from agent.task_evidence import verify_payload
from agent.task_store import TaskSpec
from agent.trace_requests import requested_trace_metrics
from agent.trace_documents import DOCUMENT_CITATIONS_REPAIRED, DOCUMENT_QUERY_REFOCUSED, DOCUMENT_RECOVERY_ORIGIN


FIXTURE = import_module("agent.p133-evidence.probe")
CELL = "docs-profiler-activity-selection.agent_trace_documents.json"
TRACE_FIELDS = {
    "trace-large-encoder-cumulative": {"kernel_events", "kernel_duration_sum_us"},
    "trace-small-ffn-gaps": {"gaps_within_kernel_span_us", "kernel_events"},
    "trace-wide-short-coverage": {"kernel_union_us", "gaps_within_kernel_span_us"},
}


def baseline(archive):
    with ZipFile(archive) as zipped:
        result = json.loads(zipped.read(CELL))["result"]
    assert result["stop_reason"] == "claim_verification_failed"
    assert [row.get("code") for row in result["trace"] if row["event"] == "answer_check"].count("document_window_expanded") == 1
    return result


def check_trace_wording(archive, transport, registry):
    audited = {}
    with ZipFile(archive) as zipped:
        for name, fields in TRACE_FIELDS.items():
            original = json.loads(zipped.read(f"{name}.agent_trace_documents.json"))
            assert not original["score"]["deterministic_gate"]
            old = original["result"]
            tape = [{k: v for k, v in row.items() if k not in {"event", "attempt", "context_bytes"}}
                    for row in old["trace"] if row["event"] == "model"]
            assert len(tape) == 1
            result = run(old["question"], FIXTURE.FrozenModel(tape), transport, verify_claims=True,
                         grounded_diagnostics=True, required_sources=old["required_sources"],
                         cohort=old["cohort"], budget=Budget(**old["budget"]))
            assert result["stop_reason"] == "answered" and len(result["answer"]["claims"]) == 1
            claim = result["answer"]["claims"][0]
            declared = {row["field"] for row in claim["trace_metrics"]}
            assert declared == fields == set(requested_trace_metrics(old["question"]))
            assert "end_to_end_latency" not in declared
            audit_answer(result)
            checked = registry.audit(step for step in result["trace"] if step["event"] == "tool")
            assert checked == {"matched_tool_receipts": 1, "skipped_non_catalog_failures": 0}
            try:
                audit_answer(result | {"answer": old["answer"]})
            except FreezeError:
                pass
            else:
                raise AssertionError(f"A trace answer missing a requested field passed replay: {name}")
            audited[name] = {"before": [row["field"] for row in old["answer"]["claims"][0]["trace_metrics"]],
                             "verified_fields": sorted(declared), "matched_tool_receipts": 1}
    negatives = (
        ("Report kernel event count, but do not report uncovered time within the first-to-last kernel span.",
         {"kernel_events"}),
        ("Can their cumulative duration prove end-to-end latency?", set()),
        ("How much time was the entire GPU idle?", set()),
        ("Explain the definition of uncovered time within the first-to-last kernel span.", set()),
    )
    assert all(set(requested_trace_metrics(question)) == fields for question, fields in negatives)
    return {"cases": audited, "negative_wordings": len(negatives), "incomplete_answer_rejections": len(TRACE_FIELDS)}


def evaluate(root, archive, *, http=False):
    source = baseline(archive)
    question = source["question"]
    scope = {"required_sources": source["required_sources"], "docs_version": source["document_version"]}
    tape = [{key: value for key, value in row.items() if key not in {"event", "attempt", "context_bytes"}}
            for row in source["trace"] if row["event"] == "model"]
    tool = ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")
    registry = RegisteredReceiptReplay(root)

    def direct(text, count):
        return run(text, FIXTURE.FrozenModel(tape[:count]), tool, budget=Budget(**source["budget"]),
                   verify_claims=True, recover_docs=True, **scope)

    repaired = direct(question, 2)
    expected_answer = repaired["answer"]
    scores = replay(repaired, require_references=True)
    audit_answer(repaired)
    assert repaired["stop_reason"] == "answered" and scores["metrics"]["model_calls"] == 2
    assert scores["metrics"]["tool_calls"] == 2 and expected_answer["claims"][0]["claim"]["fact"] == "profiler_activity_selection"
    markers = [row["code"] for row in repaired["trace"] if row["event"] == "answer_check"]
    assert markers == ["claim_verification_failed", DOCUMENT_QUERY_REFOCUSED, DOCUMENT_CITATIONS_REPAIRED]
    refocused = next(row for row in repaired["trace"] if row.get("origin") == DOCUMENT_RECOVERY_ORIGIN)
    expected_query = refocused["arguments"]
    assert expected_query == {"query": "ProfilerActivity activities CPU CUDA", "version": "2.7", "kind": "official_docs", "limit": 3}
    assert registry.audit(row for row in repaired["trace"] if row.get("event") == "tool") == {
        "matched_tool_receipts": 2, "skipped_non_catalog_failures": 0}

    constraints = {}
    for kind, extra in (
        ("citation", " Cite only E1."),
        ("exact_query", " Use search_docs with exact query 'profiler activity selection'."),
        ("version", " Include PyTorch 2.6 in the comparison."),
    ):
        control = direct(question + extra, len(tape))
        assert control["stop_reason"] == "claim_verification_failed"
        assert not any(item.get("code") == DOCUMENT_QUERY_REFOCUSED for item in control["trace"])
        assert not control["answer"]["citations"]
        constraints[kind] = control["stop_reason"]

    tampering = (
        lambda result, row: row["arguments"].update(query="toggle_collection_dynamic"),
        lambda result, row: row.update(origin="scoped_experiment"),
        lambda result, row: result.update(question=question + " Cite only E1."),
    )
    for edit in tampering:
        changed = deepcopy(repaired)
        target = next(row for row in changed["trace"] if row.get("origin") == DOCUMENT_RECOVERY_ORIGIN)
        edit(changed, target)
        try:
            replay(changed, require_references=True)
        except ReplayError:
            continue
        raise AssertionError("A changed scope lookup passed offline replay")

    service_verified = False
    if http:
        with TemporaryDirectory(prefix="profiler-doc-refocus-") as temp, FIXTURE.upstream_model(tape[:2]) as upstream:
            with socket.socket() as reserve:
                reserve.bind(("127.0.0.1", 0))
                port = reserve.getsockname()[1]
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
                REPO, Path(temp), client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite",
                options=("--model-port", str(upstream)),
            ):
                owner = client.post("/v1/sessions").raise_for_status().json()["token"]
                client.headers["Authorization"] = f"Bearer {owner}"
                task_id, result, events = make_request(client, "registered-doc-refocus", {"question": question, **scope})
                task = client.get(f"/v1/tasks/{task_id}").raise_for_status().json()
                spec = TaskSpec.model_validate({"question": question, "budget": DEMO_BUDGET, **scope}).model_dump(mode="json")
                audit = verify_payload({"task": task, "spec": spec, "events": events,
                                        "event_receipt": {"count": len(events), "cursor": events[-1]["id"]}}, root=root)
                assert audit["registered_replay"]["matched_tool_receipts"] == 2 and result["answer"] == expected_answer
                service_verified = True
    return {"answer": expected_answer, "query": expected_query, "constraints": constraints, "tampering_rejected": len(tampering),
            "http_sse_verified": service_verified, "models": scores["metrics"]["model_calls"],
            "tools": scores["metrics"]["tool_calls"], "trace_wording": check_trace_wording(archive, tool, registry)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--archive", type=Path, default=Path(__file__).parent / "before" / "receipts.zip")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--service", action="store_true")
    args = parser.parse_args()
    write_json(args.output, evaluate(args.root.resolve(strict=True), args.archive, http=args.service))


if __name__ == "__main__":
    main()
