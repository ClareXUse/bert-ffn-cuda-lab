"""Recompute matched trace-coverage decisions and verify their refusal receipts."""

import argparse
import json
from pathlib import Path

from .assemble_development import write_json
from .audit_answer_evidence import audit
from .claim_verification import TRACE_ARTIFACTS, TRACE_METRICS
from .eval_freeze import hash_bytes
from .evaluate_answers import fraction, summarize
from .evaluation_results import verify_results


def read_verified(directory, questions, labels):
    source_audit = audit(directory, questions, labels)
    index = (directory / "run.json").read_bytes()
    run = json.loads(index)
    cells = verify_results(directory, index)
    arms = {arm: {} for arm in run["arms"]}
    for (case, arm), digest in cells.items():
        raw = (directory / f"{case}.{arm}.json").read_bytes()
        if hash_bytes(raw) != digest:
            raise ValueError("An evaluation cell changed during audit")
        arms[arm][case] = json.loads(raw)
    summary = json.loads((directory / "summary.json").read_bytes())["arms"]
    if summary != {arm: summarize([cell["score"] for cell in rows.values()]) for arm, rows in arms.items()}:
        raise ValueError("The evaluation summary differs from the per-case scores")
    return run, arms, source_audit["arms"]


def checked_refusal(result, expected):
    answer = result["answer"]
    proof = answer.get("refusal_evidence", {})
    index = proof.get("trace_index")
    if (answer["status"] != "insufficient_evidence" or answer["claims"] or answer["references"]
        or proof.get("tool") != "summarize_trace" or proof.get("code") != "requested_trace_measurement_unavailable"
        or type(index) is not int or not 0 <= index < len(result["trace"])):
        return False
    row = result["trace"][index]
    if row.get("event") != "tool" or row.get("name") != proof["tool"] or row["result"]["status"] != "ok":
        return False
    args = row.get("effective_arguments", row["arguments"])
    data, sources = row["result"]["data"], row["result"]["sources"]
    run_id, missing = expected["run_id"], expected["missing_metrics"]
    ids = {source["source_id"] for source in sources if source["kind"] == "experiment" and source["sha256"]}
    return (
        args.get("run_id") == proof.get("run_id") == run_id
        and ids.issuperset({f"{run_id}/{name}" for name in TRACE_ARTIFACTS})
        and sorted(proof.get("missing_metrics", [])) == sorted(missing)
        and all(data.get(field) is None for field in missing)
        and set(proof.get("available_metrics", [])) == set(TRACE_METRICS)
        and all(data.get(field) is not None for field in TRACE_METRICS)
        and data.get("original_trace_sha256") == proof.get("original_trace_sha256")
        and len(data.get("original_trace_sha256") or "") == 64
    )


def trace_views(cell, run_id):
    return [row["result"] for row in cell["result"]["trace"]
            if row.get("event") == "tool" and row.get("name") == "summarize_trace"
            and row.get("effective_arguments", row["arguments"]).get("run_id") == run_id
            and row["result"]["status"] == "ok"]


def compute(baseline, candidate, regression, questions, labels, missing, old_questions, old_labels):
    before, original, _ = read_verified(baseline, questions, labels)
    after, updated, sources = read_verified(candidate, questions, labels)
    previous, controls, _ = read_verified(regression, old_questions, old_labels)
    if (before["bundle"] != after["bundle"] or before["arms"] != after["arms"] or
        any(run["configuration"][field] != after["configuration"][field]
            for run in (before, previous) for field in ("model", "budget"))):
        raise ValueError("The comparison used different questions, arms, model or budgets")
    expected = {item["id"] for item in json.loads(labels) if item["outcome"] == "insufficient_evidence"}
    if set(missing) != expected:
        raise ValueError("The missing-field list must cover every expected refusal exactly once")
    run_ids = {item["id"]: item["trace_numbers"][0]["run_id"] for item in json.loads(labels)
               if item.get("trace_numbers")}
    run_ids.update({case: target["run_id"] for case, target in missing.items()})
    variants = {}
    for arm, rows in updated.items():
        decisions = {case: cell["score"]["deterministic_gate"] for case, cell in rows.items()}
        previous_gate = {case: cell["score"]["deterministic_gate"] for case, cell in original[arm].items()}
        verified = {case: checked_refusal(rows[case]["result"], target) for case, target in missing.items()}
        variants[arm] = {
            "baseline_gate": fraction(list(previous_gate.values())),
            "candidate_gate": fraction(list(decisions.values())),
            "baseline_expected_refusals": fraction([ok for case, ok in previous_gate.items() if case in expected]),
            "candidate_expected_refusals": fraction([ok for case, ok in decisions.items() if case in expected]),
            "candidate_expected_answers": fraction([ok for case, ok in decisions.items() if case not in expected]),
            "new_passes": sorted(case for case, ok in decisions.items() if ok and not previous_gate[case]),
            "new_failures": sorted(case for case, ok in decisions.items() if not ok and previous_gate[case]),
            "verified_missing_metric_receipts": fraction(list(verified.values())),
            "missing_unverified": sorted(case for case, found in verified.items() if not found),
            "same_trace_receipts": fraction([bool(views := trace_views(cell, run_ids[case]))
                                            and views == trace_views(original[arm][case], run_ids[case])
                                            for case, cell in rows.items()]),
            "baseline_model_calls": sum(cell["score"]["model_calls"] for cell in original[arm].values()),
            "candidate_model_calls": sum(cell["score"]["model_calls"] for cell in rows.values()),
            "labeled_evidence_groups": sources[arm]["all_labeled_evidence_groups"],
        }
    return {"development_bundle": after["bundle"], "expected_missing_metrics": len(expected),
            "verified_cells": sum(len(a) for run in (original, updated, controls) for a in run.values()),
            "variants": variants,
            "public_regression": {arm: fraction([row["score"]["deterministic_gate"] for row in cells.values()])
                                  for arm, cells in controls.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline", "candidate", "regression", "questions", "labels", "missing", "old-questions",
                 "old-labels", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    result = compute(args.baseline, args.candidate, args.regression, args.questions.read_bytes(),
                     args.labels.read_bytes(), json.loads(args.missing.read_bytes()),
                     args.old_questions.read_bytes(), args.old_labels.read_bytes())
    write_json(args.output, result)


if __name__ == "__main__":
    main()
