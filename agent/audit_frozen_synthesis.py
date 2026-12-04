"""Reverify a development synthesis comparison and its frozen tool receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path

from pydantic import TypeAdapter

from .assemble_development import write_json
from .audit_answer_evidence import audit
from .eval_freeze import Label, hash_bytes
from .evaluate_answers import REGISTERED_ARMS, fraction, score, summarize
from .evaluation_results import FILE, verify_results
from .frozen_receipts import REFERENCE_ARM, load_receipts, tool_rows


def first_model_reply(result):
    return next((event["message"] for event in result["trace"] if event["event"] == "model"), None)


def compare(directory, reference, questions, labels):
    index = (directory / "run.json").read_bytes()
    run = json.loads(index)
    expected, frozen = load_receipts(reference, run["bundle"], run["configuration"])
    arms = run["arms"]
    if (run["split"] != "development" or expected != run["receipt_replay"]
        or REFERENCE_ARM not in arms or not set(arms).issubset(REGISTERED_ARMS)):
        raise ValueError("The run does not use the selected sealed receipts and registered development arms")
    seal = (reference / FILE).read_bytes()
    if hash_bytes(seal) != expected["result_manifest_sha256"]:
        raise ValueError("The reference manifest changed during audit")
    original_digests = {row["case_id"]: row["sha256"] for row in json.loads(seal)["cells"]
                        if row["arm"] == REFERENCE_ARM}
    source_audit = audit(directory, questions, labels)
    cells = verify_results(directory, index)
    rows = {arm: {} for arm in arms}
    selections = Counter()
    gold = {row.id: row for row in TypeAdapter(list[Label]).validate_json(labels)}
    historical = {}
    for (case, arm), digest in cells.items():
        raw = (directory / f"{case}.{arm}.json").read_bytes()
        cell = json.loads(raw)
        result = cell["result"]
        if hash_bytes(raw) != digest or tool_rows(result) != frozen[case]:
            raise ValueError(f"Receipts differ from the sealed reference for {case} / {arm}")
        rows[arm][case] = cell["score"]
        if arm == REFERENCE_ARM:
            raw = (reference / f"{case}.{arm}.json").read_bytes()
            if hash_bytes(raw) != original_digests[case]:
                raise ValueError(f"Original cell changed while auditing {case}")
            original = json.loads(raw)["result"]
            historical[case] = {
                "gate": score(gold[case], original)["deterministic_gate"],
                "same_first_reply": first_model_reply(result) == first_model_reply(original),
            }
        selections[arm] += any(
            event.get("event") == "answer_check" and event.get("code") == "fixed_candidate_selection"
            for event in result["trace"]
        )
    summary = json.loads((directory / "summary.json").read_bytes())["arms"]
    if {arm: summarize(list(arm_rows.values())) for arm, arm_rows in rows.items()} != summary:
        raise ValueError("The sealed summary does not match the verified cell scores")
    gains = {}
    baseline = rows[REFERENCE_ARM]
    for arm, results in rows.items():
        score_of = {case: metric["deterministic_gate"] for case, metric in results.items()}
        gains[arm] = {
            "gate": fraction(list(score_of.values())),
            "new_passes": sorted(case for case, value in score_of.items()
                                 if value and not baseline[case]["deterministic_gate"]),
            "new_failures": sorted(case for case, value in score_of.items()
                                   if not value and baseline[case]["deterministic_gate"]),
            "failed_cases": {case: row["failure_category"] for case, row in results.items()
                             if not row["deterministic_gate"]},
            "valid_candidate_selections": selections[arm],
        }
    # The manifest identifies the receipt payloads. The trace durations only cover the local replay.
    return {
        "bundle": run["bundle"], "receipt_replay": expected, "verified_cells": len(cells),
        "receipts_per_arm": sum(map(len, frozen.values())), "arms": gains, "source_audit": source_audit["arms"],
        "original_fixed_workflow": {
            "gate": fraction([row["gate"] for row in historical.values()]),
            "same_first_model_message_on_replay": fraction([row["same_first_reply"] for row in historical.values()]),
            "new_passes_on_replay": sorted(case for case, row in historical.items()
                                           if baseline[case]["deterministic_gate"] and not row["gate"]),
            "new_failures_on_replay": sorted(case for case, row in historical.items()
                                             if row["gate"] and not baseline[case]["deterministic_gate"]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "reference", "questions", "labels", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, compare(args.run, args.reference, args.questions.read_bytes(), args.labels.read_bytes()))


if __name__ == "__main__":
    main()
