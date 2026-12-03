"""Contrast sealed evaluation replay with verification against registered evidence."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from runpy import run_path
import subprocess
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.audit_evidence_rebuild import PROBES
from agent.blind_review import json_bytes
from agent.claim_verification import render
from agent.eval_freeze import Case, FreezeError, Label, hash_bytes, parse_bundle
from agent.evaluate_answers import EVAL_VERSION, RELEASE_AGENT, score, summarize
from agent.evaluation_results import FILE, result_manifest
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_scored_cells
from agent.release_preflight import verify_snapshot
from agent.reviewer_preflight import preflight
from agent.runtime_tools import dispatch, failure


def read(path):
    return json.loads((REPO / path).read_bytes())


def seal(directory, identity, case, label, results):
    cells = {}
    summaries = {}
    directory.mkdir(parents=True)
    for arm, result in results.items():
        cell_score = score(label, result, evaluator_version=EVAL_VERSION)
        assert cell_score["deterministic_gate"]
        cell = json_bytes({"case_id": case.id, "arm": arm, "result": result, "score": cell_score})
        (directory / f"{case.id}.{arm}.json").write_bytes(cell)
        cells[case.id, arm] = hash_bytes(cell)
        summaries[arm] = summarize([cell_score])
    run = json_bytes(identity)
    summary = json_bytes({"split": identity["split"], "arms": summaries})
    for name, data in (("run.json", run), ("summary.json", summary), (FILE, json_bytes(result_manifest(run, summary, cells)))):
        (directory / name).write_bytes(data)
    return run, summary


def variants(result):
    citation, measurement = deepcopy(result), deepcopy(result)
    selected = citation["answer"]["references"][0]
    original_url = selected["url"]
    selected["url"] = original_url.rsplit("/", 1)[0] + "/different-artifact.json"
    for event in citation["trace"]:
        if event["event"] == "tool":
            for source in event["result"]["sources"]:
                if source["source_id"] == selected["source_id"]:
                    source["url"] = selected["url"]
    first_tool = next(event for event in measurement["trace"] if event["event"] == "tool")
    first_tool["result"]["data"]["kernel_duration_sum_us"] += 11
    return {"retargeted_citation": citation, "altered_unrequested_metric": measurement}


def exercise(directory, *, registered=None):
    source = read("agent/p119-evidence/after-receipts.json")["count-both"]
    result = source["result"]
    case = Case(id="paired-trace-fixture", question=result["question"], required_sources=result["required_sources"],
                leakage_groups=["template:paired-trace-fixture", "experiment:paired-trace-fixture"])
    label = run_path(str(REPO / "agent/p119-evidence/probe.py"))["paired_label"](case, source["expected"], source["missing"])
    cases, labels = [case], {case.id: label}
    summary = {}
    identity = {"split": "development", "bundle": {"count": 1}, "arms": [RELEASE_AGENT],
                "configuration": {"budget": result["budget"], "evaluator_version": EVAL_VERSION}}
    for key, variant in {"recorded": result, **variants(result)}.items():
        run_dir = directory / key
        run, aggregates = seal(run_dir, identity, case, label, {RELEASE_AGENT: variant})
        options = {"registered_receipts": registered} if registered is not None else {}
        try:
            _, count, quality = audit_scored_cells(run_dir, identity, run, aggregates, cases, labels, **options)
        except FreezeError as error:
            if registered is None or key == "recorded" or "Registered evidence differs" not in str(error):
                raise
            summary[key] = "rejected_against_registered_evidence"
        else:
            assert count == 1 and not quality["critical_automated_failures"][RELEASE_AGENT]
            if registered is not None and key != "recorded":
                raise AssertionError(f"Altered receipt accepted: {key}")
            if registered is not None:
                assert quality["registered_receipts_by_arm"][RELEASE_AGENT] == {
                    "matched_tool_receipts": 2, "skipped_non_catalog_failures": 0,
                }
            summary[key] = "passed"
    return summary


def verify_archives(registered):
    compound = read("agent/p111-evidence/live-receipts.json")
    paired = read("agent/p119-evidence/after-receipts.json")
    gateway = read("agent/p118-evidence/live-qwen-receipt.json")
    records = {f"compound/{key}": row["result"] for key, row in compound.items()}
    records.update({f"paired/{key}": row["result"] for key, row in paired["http"].items()})
    records["fixed-model/gateway"] = gateway["server_task"]["result"]
    return {name: registered.audit(event for event in row["trace"] if event["event"] == "tool")
            for name, row in records.items()}


def verify_all_tools(registered):
    events = []
    for name, args, error in PROBES:
        recorded = dispatch(registered.catalog, registered.corpus, name, args).model_dump(mode="json")
        assert (recorded.get("error") or {}).get("code") == error
        events.append({"name": name, "arguments": args, "result": recorded})
    events.append({"name": "compare_runs", "arguments": {},
                   "result": failure("tool_timeout", "Synthetic backend timeout").model_dump(mode="json")})
    counts = registered.audit(events)
    assert counts == {"matched_tool_receipts": len(PROBES), "skipped_non_catalog_failures": 1}
    return {**counts, "tool_kinds": sorted({name for name, _, _ in PROBES})}


def verify_release_cli(root, prepared, workspace, configuration, registered):
    fixture_run = "synthetic-receipt-control/999-ffn-b99-s99-profile-w100-p0"
    case = Case(id="synthetic-receipt-control", question=f"Check the registration for the fictional run {fixture_run}.",
                leakage_groups=["template:synthetic-receipt-control", "experiment:synthetic-receipt-control"])
    label = Label(id=case.id, outcome="insufficient_evidence", reviewer_checks=["Verify the fictional registration response."],
                  refusal_receipts=[{"tool": "summarize_trace", "error": "unknown_run", "arguments": {"run_id": [fixture_run]}}])
    workspace.mkdir()
    questions, gold, freeze = (workspace / name for name in ("questions.json", "labels.json", "freeze.json"))
    write_json(questions, [case.model_dump(mode="json")])
    write_json(gold, [label.model_dump(mode="json")])
    intake = preflight(root, prepared, questions, gold, workspace / "intake.json", freeze=freeze)
    assert intake["ready"], (intake["case_checks"], intake["overlap"]["blocked_pairs"])

    target, = label.refusal_receipts
    arguments = {key: values[0] for key, values in target.arguments.items()}
    reply = dispatch(registered.catalog, registered.corpus, target.tool, arguments).model_dump(mode="json")
    assert reply["error"]["code"] == target.error
    answer = render("insufficient_evidence", [])
    answer["references"] = []
    result = {"question": case.question, "cohort": case.cohort, "document_version": case.docs_version,
              "required_sources": case.required_sources, "budget": configuration["budget"], "claim_verification": True,
              "elapsed_seconds": 0, "tokens": {"input": 0, "output": 0}, "tool_calls": 1,
              "stop_reason": "insufficient_evidence", "answer": answer,
              "trace": [{"event": "tool", "name": target.tool, "arguments": arguments,
                         "elapsed_seconds": 0, "result": reply}]}
    arms = configuration["arms"]
    identity = {"split": "holdout", "bundle": parse_bundle(questions.read_bytes(), gold.read_bytes(), "holdout")[0],
                "arms": arms, "configuration": configuration, "result_manifest_required": True,
                "freeze_sha256": hash_bytes(freeze.read_bytes())}

    def execute(run_dir, report_path, *, source_backed=True):
        options = ["--evidence-root", str(root)] if source_backed else []
        return subprocess.run([sys.executable, "-m", "agent.release_evaluation", "--run", str(run_dir),
                               "--prepared", str(prepared), "--questions", str(questions), "--labels", str(gold),
                               "--freeze", str(freeze), "--output", str(report_path), *options,
                               "--require-candidate-ready"], cwd=REPO, capture_output=True, text=True, encoding="utf-8", timeout=120)

    good_path, good_report = workspace / "source-backed", workspace / "source-backed.json"
    seal(good_path, identity, case, label, dict.fromkeys(arms, result))
    good = execute(good_path, good_report)
    assert good.returncode == 3, good.stderr
    summary = json.loads(good_report.read_bytes())
    assert summary["registered_receipt_verification"] == "performed"
    assert summary["blockers"] == ["below_planned_holdout_size", "independent_consensus_pending"]
    answerability = ["answerable_holdout_cases_absent"] if summary["format"] == "profiler-agent-evaluation-release/5" else []
    assert summary["candidate_release_blockers"] == [*summary["blockers"], *answerability]
    counts = summary["evidence_quality"]["registered_receipts_by_arm"]
    assert counts == {arm: {"matched_tool_receipts": 1, "skipped_non_catalog_failures": 0} for arm in arms}

    offline_report = workspace / "sealed-only.json"
    offline = execute(good_path, offline_report, source_backed=False)
    assert offline.returncode == 3, offline.stderr
    sealed_only = json.loads(offline_report.read_bytes())
    assert sealed_only["registered_receipt_verification"] == "not_requested"
    assert sealed_only["candidate_release_blockers"] == [*summary["blockers"], "registered_receipt_replay_pending", *answerability]

    edited_path, rejected_report = workspace / "altered", workspace / "should-not-exist.json"
    edited = deepcopy(result)
    edited["trace"][0]["result"]["error"]["message"] = "Altered catalog refusal detail."
    seal(edited_path, identity, case, label, {**dict.fromkeys(arms, result), RELEASE_AGENT: edited})
    bad = execute(edited_path, rejected_report)
    assert bad.returncode == 2 and "Registered evidence differs" in bad.stderr and not rejected_report.exists(), bad.stderr
    return {"synthetic_cases": 1, "synthetic_cells": len(arms), "registered_receipts_by_arm": counts,
            "retained_quality_blockers": summary["blockers"], "altered_catalog_refusal_rejected": True,
            "raw_replay_required_for_candidate_check": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--prepared", type=Path)
    args = parser.parse_args()
    if (args.root is None) != (args.prepared is None):
        parser.error("Use --root and --prepared together to verify against the registered snapshot.")
    with TemporaryDirectory(prefix="profiler-release-receipts-") as directory:
        scratch = Path(directory)
        sealed = scratch / "sealed-only"
        summary = {"sealed_replay": exercise(sealed), "new_model_generations": 0, "new_gpu_samples": 0}
        if args.root is not None:
            root, prepared = args.root.resolve(strict=True), args.prepared.resolve(strict=True)
            configuration = json.loads((prepared / "evaluation-config.json").read_bytes())
            evidence, database, corpus = verify_snapshot(root, configuration)
            registered = RegisteredReceiptReplay(evidence, db=database, corpus=corpus)
            summary.update(registered_replay=exercise(scratch / "registered", registered=registered),
                           historical_results=verify_archives(registered), representative_tools=verify_all_tools(registered),
                           release_cli=verify_release_cli(root, prepared, scratch / "private-rehearsal", configuration, registered))
    write_json(args.output, summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
