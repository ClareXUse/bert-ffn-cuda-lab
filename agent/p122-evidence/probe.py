"""Rehearse the candidate release gate with registered evidence and scripted reviews."""

import argparse
import json
from pathlib import Path
from runpy import run_path
import subprocess
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.blind_review import json_bytes
from agent.claim_verification import render
from agent.eval_freeze import Case, Label, hash_bytes, parse_bundle
from agent.evaluate_answers import BUDGET, RELEASE_AGENT, score, summarize
from agent.evaluation_results import FILE, result_manifest
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_preflight import verify_snapshot
from agent.reviewer_preflight import preflight
from agent.runtime import ToolTransport, run
from agent.runtime_tools import dispatch
from agent.scoped_evidence import named_timing_cohort


class NoModel:
    def chat(self, *_args, **_kwargs):
        raise AssertionError("The release-gate rehearsal needs no model calls")


def archived(module, script):
    return run_path(str(REPO / f"agent/{module}-evidence/{script}.py"))


def refusal(index, registered, budget):
    run_id = f"synthetic-p122/{index:03}-ffn-b99-s99-profile-w100-p0"
    case_id = f"p122-fixture-missing-{index:02}"
    case = Case(id=case_id, question=f"Check the registration for the fictional run {run_id}.",
                leakage_groups=[f"template:{case_id}", f"experiment:{case_id}"])
    arguments = {"run_id": run_id}
    reply = dispatch(registered.catalog, registered.corpus, "summarize_trace", arguments).model_dump(mode="json")
    assert reply["error"]["code"] == "unknown_run"
    label = Label(id=case.id, outcome="insufficient_evidence", reviewer_checks=["Verify the fictional run is unregistered."],
                  refusal_receipts=[{"tool": "summarize_trace", "error": "unknown_run", "arguments": {"run_id": [run_id]}}])
    result = empty_refusal(case, budget)
    result["tool_calls"] = 1
    result["trace"] = [{"event": "tool", "name": "summarize_trace", "arguments": arguments,
                        "elapsed_seconds": 0, "result": reply}]
    return case, label, result


def empty_refusal(case, budget):
    answer = render("insufficient_evidence", [])
    answer["references"] = []
    return {"question": case.question, "cohort": case.cohort or named_timing_cohort(case.question),
            "document_version": case.docs_version, "required_sources": case.required_sources, "budget": budget,
            "claim_verification": True, "elapsed_seconds": 0, "tokens": {"input": 0, "output": 0}, "tool_calls": 0,
            "stop_reason": "insufficient_evidence", "answer": answer, "trace": []}


def native_case(root, prepared, catalog):
    sources = json.loads((prepared / "preflight.json").read_bytes())["holdout_evidence_coverage"]["authoring_groups"]
    run_id = next(group["run_ids"][0] for group in sources
                  if group["group_type"] == "native_publication_slice" and group["scope"] == "fp16")
    timing = archived("p78", "rehearse")
    row = next(timing["timing_rows"](catalog, [run_id]))
    case_row, label_row = next(timing["timing_cases"]([row]))
    case, label = Case(**case_row), Label(**label_row)
    transport = ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")
    result = run(case.question, NoModel(), transport, budget=BUDGET, required_sources=case.required_sources,
                 verify_claims=True, grounded_diagnostics=True)
    assert result["answer"]["status"] == "answered" and result["tool_calls"] > 0
    return case, label, result


def seal(directory, identity, rows, replacements):
    directory.mkdir()
    hashes, arm_metrics = {}, {}
    for arm in identity["arms"]:
        arm_scores = []
        for case, label, original in rows:
            result = replacements.get((case.id, arm), original)
            cell_score = score(label, result, evaluator_version=identity["configuration"]["evaluator_version"])
            arm_scores.append(cell_score)
            raw = json_bytes({"case_id": case.id, "arm": arm, "result": result, "score": cell_score})
            (directory / f"{case.id}.{arm}.json").write_bytes(raw)
            hashes[case.id, arm] = hash_bytes(raw)
        arm_metrics[arm] = summarize(arm_scores)
    identity_raw = json_bytes(identity)
    summary = json_bytes({"split": "holdout", "arms": arm_metrics})
    for name, raw in (("run.json", identity_raw), ("summary.json", summary),
                      (FILE, json_bytes(result_manifest(identity_raw, summary, hashes)))):
        (directory / name).write_bytes(raw)


def execute(root, prepared, directory, rows, replacements, configuration, review):
    directory.mkdir()
    questions, labels, freeze = (directory / name for name in ("questions.json", "labels.json", "freeze.json"))
    write_json(questions, [case.model_dump(mode="json") for case, _, _ in rows])
    write_json(labels, [label.model_dump(mode="json") for _, label, _ in rows])
    intake = preflight(root, prepared, questions, labels, directory / "intake.json", freeze=freeze)
    assert intake["ready"] and intake["holdout_cases"] == 40, (intake["case_checks"], intake["overlap"]["blocked_pairs"])
    identity = {"split": "holdout", "bundle": parse_bundle(questions.read_bytes(), labels.read_bytes(), "holdout")[0],
                "arms": configuration["arms"], "configuration": configuration, "result_manifest_required": True,
                "freeze_sha256": hash_bytes(freeze.read_bytes())}
    run_dir = directory / "run"
    seal(run_dir, identity, rows, replacements)
    rubric = (prepared / "rubric.md").read_bytes()
    assignments = [review(directory, run_dir, rubric, freeze.read_bytes(), f"scripted-{key}") for key in ("a", "b")]
    command = [sys.executable, "-m", "agent.release_evaluation", "--run", str(run_dir), "--prepared", str(prepared),
               "--questions", str(questions), "--labels", str(labels), "--freeze", str(freeze)]
    for exported, grades, origin in assignments:
        command.extend(("--blind-review", str(exported), str(grades), origin))

    def audit(mode, *, use_sources):
        filename = f"{mode.removeprefix('--')}-{'sourced' if use_sources else 'sealed'}.json"
        output = directory / filename
        extra = ["--evidence-root", str(root)] if use_sources else []
        executed = subprocess.run([*command, *extra, mode, "--output", str(output)], cwd=REPO,
                                  capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert output.is_file(), executed.stderr
        summary = json.loads(output.read_bytes())
        assert summary["release_ready"] and summary["replayed_cells"] == 120
        assert summary["expected_outcomes"] == intake["expected_outcomes"]
        assert summary["review"]["independent_coverage_complete"]
        supplied = "performed" if use_sources else "not_requested"
        assert summary["registered_receipt_verification"] == supplied
        counts = summary["evidence_quality"].get("registered_receipts_by_arm")
        if use_sources:
            for arm in identity["arms"]:
                expected = sum(replacements.get((case.id, arm), result)["tool_calls"] for case, _, result in rows)
                assert counts[arm] == {"matched_tool_receipts": expected, "skipped_non_catalog_failures": 0}
        return {"exit_code": executed.returncode, "registered_receipts_by_arm": counts, **{key: summary[key] for key in
                ("release_ready", "candidate_release_ready", "registered_receipt_verification",
                 "candidate_release_blockers", "candidate_task_evidence", "replayed_cells")}}

    sourced = audit("--require-candidate-ready", use_sources=True)
    sealed = audit("--require-ready", use_sources=False)
    assert sealed["exit_code"] == 0
    assert sealed["candidate_release_blockers"] == ["registered_receipt_replay_pending", *sourced["candidate_release_blockers"]]
    assert not sealed["candidate_release_ready"]
    return {"expected_outcomes": intake["expected_outcomes"], "candidate_check": sourced, "report_check": sealed}


def rehearse(root, prepared, directory):
    configuration = json.loads((prepared / "evaluation-config.json").read_bytes())
    evidence, database, corpus = verify_snapshot(root, configuration)
    registered = RegisteredReceiptReplay(evidence, db=database, corpus=corpus)
    missing = [refusal(index, registered, configuration["budget"]) for index in range(40)]
    native = native_case(root, prepared, registered.catalog)
    case, label, result = native
    assert score(label, result, evaluator_version=configuration["evaluator_version"])["deterministic_gate"]
    passed = [native, *missing[1:]]
    miss = empty_refusal(case, configuration["budget"])
    review = archived("p115", "replay")["prepare_review"]
    controls = {
        "only_refusal_cases": (missing, {}, "answerable_holdout_cases_absent"),
        "candidate_answers_zero": (passed, {(case.id, RELEASE_AGENT): miss}, "verified_answerable_results_absent"),
        "candidate_has_verified_answer": (passed, {}, None),
    }

    results = {}
    for key, (rows, replacements, blocker) in controls.items():
        output = execute(root, prepared, directory / key, rows, replacements, configuration, review)
        gate = output["candidate_check"]
        task_evidence = gate["candidate_task_evidence"]
        assert task_evidence["answerable_cases"] == int(key != "only_refusal_cases")
        assert task_evidence["passed"] == int(blocker is None)
        assert gate["candidate_release_ready"] == (blocker is None)
        assert gate["candidate_release_blockers"] == ([blocker] if blocker else [])
        assert gate["exit_code"] == (3 if blocker else 0)
        results[key] = output

    return {"rehearsal": results, "independent_cases": 0, "independent_human_ratings": 0,
            "new_model_generations": 0, "new_gpu_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prepared", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-candidate-release-") as scratch:
        output = rehearse(args.root.resolve(strict=True), args.prepared.resolve(strict=True), Path(scratch))
    write_json(args.output, output)


if __name__ == "__main__":
    main()
