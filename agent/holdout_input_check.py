"""Check the structure of private reviewer inputs before opening an evidence workspace."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from .assemble_development import write_json
from .eval_freeze import Case, FreezeError, Label, normalized_question, parse_bundle


QUESTION_ADAPTER = TypeAdapter(list[Case])
LABEL_ADAPTER = TypeAdapter(list[Label])

# Report fixed codes for the cross-field validators. Never write the validator's
# message itself, since an error from a future validator may contain input values.
RULE_CODES = {
    "Value error, Every case needs a template group and a document or experiment group": "missing_group_kind",
    "Value error, Leakage groups must be unique within a case": "duplicate_leakage_group",
    "Value error, Relative change needs percent and the baseline denominator": "relative_denominator_required",
    "Value error, A latency target needs milliseconds": "latency_unit_or_denominator",
    "Value error, A trace target requires the registered unit and an integer event count": "trace_unit_or_count_type",
    "Value error, Native timing requires a registered native cohort": "native_cohort_required",
    "Value error, Specify a tool error or the modes in a complete run roster": "refusal_receipt_shape",
    "Value error, Supply at least one acceptable value for each bound argument": "refusal_argument_values_required",
    "Value error, Use distinct registered missing trace measurement fields": "invalid_missing_trace_fields",
    "Value error, Complete and partial answers require acceptable evidence IDs": "source_ids_required",
    "Value error, Evidence IDs and reviewer checks must contain text": "blank_source_or_reviewer_check",
    "Value error, Evidence groups must be nonempty and use acceptable source IDs": "invalid_evidence_groups",
    "Value error, Receipt and trace targets must match the expected decision": "receipt_outcome_mismatch",
    "Value error, An exact Trace answer requires distinct metrics for each of up to two registered runs": "invalid_exact_trace_fields",
    "Value error, Paired Trace gaps require one outcome scoped to both requested runs": "invalid_trace_pair_gaps",
    "Value error, A partial comparison requires timing targets and distinct evidence gaps": "invalid_partial_comparison",
    "Value error, A partial Trace answer requires exact metrics and a missing-field proof for the same run": "invalid_partial_trace",
    "Value error, Native timing targets require a complete answer with distinct timing observations": "invalid_native_timings",
    "Value error, An exact native timing answer requires at least one timing target": "native_timing_required",
}


def field_names(adapter):
    schema = adapter.json_schema()
    return {name for model in schema.get("$defs", {}).values() for name in model.get("properties", {})}


def schema_issues(adapter, raw, role):
    try:
        return adapter.validate_json(raw), []
    except ValidationError as exc:
        fields = field_names(adapter)
        issues = []
        for error in exc.errors(include_url=False, include_context=False, include_input=False):
            location = list(error["loc"])
            row = location.pop(0) + 1 if location and type(location[0]) is int else None
            code = RULE_CODES.get(error["msg"], error["type"])
            path = [part if type(part) is int or part in fields else "<member>" for part in location]
            issue = {"file": role, "row": row, "path": path, "code": code}
            if code == "json_invalid":
                try:
                    json.loads(raw)
                except json.JSONDecodeError as syntax:
                    issue.update(line=syntax.lineno, column=syntax.colno)
                except (UnicodeError, RecursionError):
                    pass
            issues.append(issue)
        return None, issues


def grouped_rows(values):
    result = defaultdict(list)
    for index, value in enumerate(values, start=1):
        result[value].append(index)
    return result


def pair_issues(cases, labels):
    questions_by_id = grouped_rows(row.id for row in cases)
    labels_by_id = grouped_rows(row.id for row in labels)
    issues = []
    for role, items, peers, absent in (("questions", questions_by_id, labels_by_id, "label_missing"),
                                       ("labels", labels_by_id, questions_by_id, "question_missing")):
        if not items:
            issues.append({"file": role, "row": None, "path": [], "code": "empty_bundle"})
        for key, rows in items.items():
            if len(rows) > 1:
                issues.append({"file": role, "row": rows[0], "path": ["id"], "code": "duplicate_id", "related_rows": rows[1:]})
            if key not in peers:
                issues.append({"file": role, "row": rows[0], "path": ["id"], "code": absent})
    for normalized, rows in grouped_rows(normalized_question(case.question) for case in cases).items():
        if not normalized or len(rows) > 1:
            issues.append({"file": "questions", "row": rows[0], "path": ["question"], "related_rows": rows[1:],
                           "code": "empty_normalized_question" if not normalized else "duplicate_normalized_question"})
    return issues


def inspect_inputs(questions, labels):
    try:
        summary, *_ = parse_bundle(questions, labels, "holdout")
    except FreezeError:
        cases, question_issues = schema_issues(QUESTION_ADAPTER, questions, "questions")
        gold, label_issues = schema_issues(LABEL_ADAPTER, labels, "labels")
        issues = question_issues + label_issues
        if cases is not None and gold is not None:
            issues = pair_issues(cases, gold)
        return {"format_passed": False, "question_count": None if cases is None else len(cases),
                "label_count": None if gold is None else len(gold),
                "issues": issues or [{"file": "bundle", "row": None, "path": [], "code": "invalid_bundle"}]}
    return {"format_passed": True, "question_count": summary["count"], "label_count": summary["count"], "issues": []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("questions", "labels", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        result = inspect_inputs(args.questions.read_bytes(), args.labels.read_bytes())
        write_json(args.report, result)
    except OSError:
        parser.exit(2, "Could not read the private inputs or write a fresh report.\n")
    print(json.dumps({"format_passed": result["format_passed"], "issues": len(result["issues"])}))
    if not result["format_passed"]:
        parser.exit(2)


if __name__ == "__main__":
    main()
