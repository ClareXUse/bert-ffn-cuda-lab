"""Check the exact historical Profiler schedule route without a GPU or an active model."""

import argparse
import ast
from copy import deepcopy
from enum import Enum
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from typing import Callable
from warnings import warn

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.corpus import digest, profiler_upstream_registration, read_source
from agent.demo import make_request
from agent.evidence import EvidenceError
from agent.model_outage_probe import service
from agent.observability import ReplayError, replay
from agent.profile_schedule_diagnosis import SCHEDULE_ORIGIN, VERSION, profile_schedule
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_answer
from agent.runtime import Budget, ToolTransport, run


ORIGINAL = json.loads((REPO / "agent/p149-evidence/cases.json").read_bytes())[0]["question"]
VARIANT = ("PyTorch 1.11.0 Profiler 的 wait=0、warmup=1、active=3、skip_first=2、repeat=1。"
           "为什么跟踪看起来提前结束？")


class NoModel:
    def chat(self, *_args, **_kwargs):
        raise AssertionError("The scoped source check should not call a model")


def transport(root):
    return ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")


def execute(question, tools, *, version=VERSION, budget=2):
    return run(question, NoModel(), tools, budget=Budget(max_tools=budget), required_sources=["official_docs"],
               docs_version=version, verify_claims=True, grounded_diagnostics=True, bind_trace_docs=True)


def upstream_schedule(root):
    registration = profiler_upstream_registration(VERSION)
    entry = registration["documents"][0]
    spec = entry["source"]
    cache = root / "doc-cache"
    raw, _, _, _ = read_source(spec, root, cache, offline=True)
    tree = ast.parse(raw)
    nodes = [node for node in tree.body if (isinstance(node, ast.ClassDef) and node.name == "ProfilerAction")
             or (isinstance(node, ast.FunctionDef) and node.name == "schedule")]
    assert [node.name for node in nodes] == ["ProfilerAction", "schedule"]
    namespace = {"Enum": Enum, "Callable": Callable, "warn": warn}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), spec["url"], "exec"), namespace)

    with TemporaryDirectory(prefix="profiler-legacy-source-") as folder:
        target = Path(folder) / (digest(spec["url"].encode()) + ".html")
        target.write_bytes(raw + b"\n")
        try:
            read_source(spec, root, target.parent, offline=True)
        except EvidenceError as exc:
            assert exc.code == "integrity_error"
        else:
            raise AssertionError("A modified upstream file was accepted")
    return namespace["schedule"]


def compare_schedule(answer, upstream):
    scope = answer["profile_schedule"]
    deployed = upstream(**scope["parameters"])
    start, end, boundary = (scope[key] for key in ("first_active_step", "last_active_step", "next_step_after_active"))
    actions = [deployed(index).name for index in range(boundary + 1)]
    assert all(action in ("NONE", "WARMUP") for action in actions[:start])
    assert actions[start:end] == ["RECORD"] * (end - start)
    assert actions[end] == "RECORD_AND_SAVE"
    return {"actions": actions, "source_window": [start, end], "next_step": boundary}


def http_roundtrip(root, expected):
    with TemporaryDirectory(prefix="profiler-legacy-api-") as folder, socket.socket() as model, socket.socket() as port:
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
            _, result, events = make_request(client, "legacy-profiler-triage",
                                               {"question": ORIGINAL, "docs_version": VERSION, "required_sources": ["official_docs"]})
            assert result["answer"] == expected and events[-1]["kind"] == "finished"
            assert replay(result, require_references=True)["metrics"]["model_calls"] == 0


def evaluate(base, expanded, *, http):
    registered = RegisteredReceiptReplay(expanded)
    tools = transport(expanded)
    missing = execute(ORIGINAL, transport(base))
    assert missing["stop_reason"] == "insufficient_evidence" and missing["tool_calls"] == 1
    assert missing["answer"]["refusal_evidence"]["version"] == VERSION and not missing["answer"]["references"]
    audit_answer(missing)

    upstream = upstream_schedule(expanded)
    results, rows = {}, {}
    for name, question, explicit_version, first, last in (
        ("reported_schedule", ORIGINAL, VERSION, 2, 2), ("varied_schedule", VARIANT, None, 3, 5),
    ):
        result = execute(question, tools, version=explicit_version)
        assert result["stop_reason"] == "partial_answer" and len(result["answer"]["references"]) == 6
        assert result["answer"]["profile_schedule"]["capture_cause"] == "requires_original_trace_and_runtime_configuration"
        assert {claim["claim"]["version"] for claim in result["answer"]["claims"]} == {VERSION}
        audit_answer(result)
        computed = compare_schedule(result["answer"], upstream)
        assert computed["source_window"] == [first, last]
        receipts = registered.audit(row for row in result["trace"] if row["event"] == "tool")
        assert receipts == {"matched_tool_receipts": 2, "skipped_non_catalog_failures": 0}
        results[name] = result
        rows[name] = {**computed, "status": result["stop_reason"], "verified_sources": 6, "tool_calls": 2,
                      "capture_cause": "unverified"}

    original = results["reported_schedule"]
    for mutate in (lambda item: item["answer"]["profile_schedule"].update(first_active_step=1),
                   lambda item: item["answer"]["profile_schedule"].update(capture_cause="missing_gpu_synchronization"),
                   lambda item: item.update(document_version="2.7"),
                   lambda item: item["trace"][1]["arguments"].update(version="2.7")):
        changed = deepcopy(original)
        mutate(changed)
        try:
            replay(changed, require_references=True)
        except ReplayError:
            continue
        raise AssertionError("A tampered historical Profiler projection passed replay")

    capped = execute(ORIGINAL, tools, budget=1)
    assert capped["stop_reason"] == "tool_budget_exhausted" and capped["tool_calls"] == 1
    assert capped["trace"][0]["origin"] == SCHEDULE_ORIGIN
    replay(capped, require_references=True)
    malformed = (ORIGINAL.replace("wait=1", "wait=1e3"), ORIGINAL.replace("active=1", "active=0"),
                 ORIGINAL + " Use wait=2 too.", ORIGINAL.replace(VERSION, "2.7"))
    assert all(profile_schedule(question, None, None, ["official_docs"], {"search_docs"}) is None for question in malformed)
    lookup = {"query": "profiler schedule warmup and active steps", "kind": "official_docs", "limit": 3}
    ordinary, additional = (item.invoke("search_docs", lookup, 8).model_dump(mode="json")
                            for item in (transport(base), tools))
    assert ordinary == additional and ordinary["status"] == "ok"
    if http:
        http_roundtrip(expanded, original["answer"])
    return {"base_status": missing["stop_reason"], "cases": rows, "model_calls": 0, "gpu_samples": 0,
            "wrong_scope_or_invalid_parameters_rejected": len(malformed), "replay_mutations_rejected": 4,
            "source_hash_tampering_rejected": True, "short_budget_preserved": True,
            "unscoped_search_unchanged": True, "http_sse_verified": http}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--http", action="store_true")
    args = parser.parse_args()
    write_json(args.output, evaluate(args.base.resolve(strict=True), args.expanded.resolve(strict=True), http=args.http))


if __name__ == "__main__":
    main()
