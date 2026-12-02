"""Measure which required receipts were present before scoring the answer."""

import argparse
from collections import Counter
import json
from pathlib import Path

from pydantic import TypeAdapter

from .assemble_development import write_json
from .eval_freeze import Case, Label, hash_bytes, parse_bundle
from .evaluate_answers import fraction, score
from .evaluation_results import verify_results


def trace_sources(trace):
    first_model = next((i for i, row in enumerate(trace) if row["event"] in {"model", "model_error"}), len(trace))
    tools = [(i, row) for i, row in enumerate(trace) if row["event"] == "tool"]
    sources = [ref for _, row in tools for ref in row["result"]["sources"]]
    return tools, sources, sum(index < first_model for index, _ in tools)


def audit(directory, questions, labels):
    index = (directory / "run.json").read_bytes()
    run = json.loads(index)
    bundle, *_ = parse_bundle(questions, labels, run["split"])
    if bundle != run["bundle"]:
        raise ValueError("Question or label bytes differ from the evaluation run")
    cells = verify_results(directory, index)
    qs = {case.id: case for case in TypeAdapter(list[Case]).validate_json(questions)}
    gold = {row.id: row for row in TypeAdapter(list[Label]).validate_json(labels)}
    if {case_id for case_id, _ in cells} != qs.keys():
        raise ValueError("Sealed evaluation IDs do not match the verified bundle")
    rows = {arm: [] for arm in run["arms"]}
    evaluator_version = run["configuration"].get("evaluator_version", 0)
    for (case_id, arm), digest in cells.items():
        raw = (directory / f"{case_id}.{arm}.json").read_bytes()
        if hash_bytes(raw) != digest:
            raise ValueError("An evaluation cell changed during the evidence audit")
        cell = json.loads(raw)
        result = cell["result"]
        metric = score(gold[case_id], result, evaluator_version=evaluator_version)
        case, label = qs[case_id], gold[case_id]
        if metric != cell["score"] or result["question"] != case.question:
            raise ValueError("Saved score or question differs from the verified data")
        tools, sources, before = trace_sources(result["trace"])
        ids = {ref["source_id"] for ref in sources}
        kinds = {ref["kind"] for ref in sources}
        expected_groups = label.evidence_groups or [label.source_ids]
        issues = {issue["code"] for event in result["trace"] if event["event"] == "answer_check"
                  for issue in event.get("issues", [])}
        rows[arm].append({
            "answer_expected": label.outcome == "answered",
            "required_kinds_present": set(case.required_sources) <= kinds,
            "label_evidence_groups_present": all(ids.intersection(group) for group in expected_groups),
            "deterministic_gate": metric["deterministic_gate"], "stop_reason": result["stop_reason"],
            "verification_issues": sorted(issues),
            "source_tools": [row["name"] for _, row in tools], "prefetched_tools": before,
        })
    summary = {}
    for arm, arm_rows in rows.items():
        positive = [row for row in arm_rows if row["answer_expected"]]
        present = [row for row in positive if row["label_evidence_groups_present"]]
        tool_names = Counter(tool for row in arm_rows for tool in row["source_tools"])
        verification = Counter(code for row in present if not row["deterministic_gate"]
                               for code in row["verification_issues"])
        summary[arm] = {
            "replayed_cells": len(arm_rows),
            "all_required_source_kinds": fraction([row["required_kinds_present"] for row in positive]),
            "all_labeled_evidence_groups": fraction([row["label_evidence_groups_present"] for row in positive]),
            "deterministic_gate_given_labeled_evidence": fraction([row["deterministic_gate"] for row in present]),
            "stop_reasons_given_labeled_evidence": dict(Counter(row["stop_reason"] for row in present)),
            "verification_issues_in_failed_cases_given_labeled_evidence": dict(verification),
            "tools": dict(tool_names), "tool_calls_before_first_model": sum(row["prefetched_tools"] for row in arm_rows),
        }
    return {"bundle": bundle, "arms": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "questions", "labels", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, audit(args.run, args.questions.read_bytes(), args.labels.read_bytes()))


if __name__ == "__main__":
    main()
