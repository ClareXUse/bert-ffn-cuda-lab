"""Verify the sealed public Trace and documentation comparisons without a model."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.audit_citation_replay import open_archive
from agent.eval_freeze import Case, Label, parse_bundle
from agent.evaluate_answers import RELEASE_AGENT, score, summarize
from agent.release_evaluation import audit_cells


EVIDENCE = Path(__file__).parent
FIXED = "workflow_registered_candidates"
CHANGED = {"registered_workflow.py", "runtime.py", "trace_documents.py", "trace_requests.py"}


def trial(group, label, directory, cases, labels, bundle):
    path = directory / f"{group}-{label}"
    cells = open_archive(EVIDENCE / path.name, path)
    raw_run = (path / "run.json").read_bytes()
    run = json.loads(raw_run)
    arms = [RELEASE_AGENT, FIXED] if (group, label) == ("multi", "after") else [RELEASE_AGENT]
    if run["bundle"] != bundle or run["arms"] != arms or run["configuration"]["arms"] != arms:
        raise ValueError("Sealed run differs from its public questions or comparison arms")
    raw_summary = (path / "summary.json").read_bytes()
    if label == "after":
        audit_cells(path, run, raw_run, raw_summary, cases, labels)
    scored = {arm: {} for arm in arms}
    for case in cases:
        for arm in arms:
            if (case.id, arm) not in cells:
                raise ValueError("A paired cell is missing")
            cell = json.loads((path / f"{case.id}.{arm}.json").read_bytes())
            result = score(labels[case.id], cell["result"], evaluator_version=run["configuration"]["evaluator_version"])
            if result != cell["score"]:
                raise ValueError(f"Score differs for {case.id} using {arm}")
            scored[arm][case.id] = result
    if len(cells) != len(cases) * len(arms) or json.loads(raw_summary)["arms"] != {
        arm: summarize(list(rows.values())) for arm, rows in scored.items()
    }:
        raise ValueError("Archived cell set or computed summary differs")
    return run["configuration"], scored, len(cells)


def audit(directory):
    comparisons = {}
    revisions = {}
    cell_count = 0
    for group in ("registered", "multi"):
        prefix = "registered-" if group == "registered" else ""
        question_data, label_data = ((EVIDENCE / f"{prefix}{name}.json").read_bytes()
                                     for name in ("questions", "labels"))
        bundle, *_ = parse_bundle(question_data, label_data, "development")
        cases = TypeAdapter(list[Case]).validate_json(question_data)
        labels = {row.id: row for row in TypeAdapter(list[Label]).validate_json(label_data)}
        scores = {}
        for label in ("before", "after"):
            config, scores[label], count = trial(group, label, directory, cases, labels, bundle)
            cell_count += count
            comparable = {key: value for key, value in config.items() if key != "arms"}
            if revisions.setdefault(label, comparable) != comparable:
                raise ValueError("Comparison groups used different configurations")
        before, after = (scores[label][RELEASE_AGENT] for label in ("before", "after"))
        passed_before = {key for key, row in before.items() if row["deterministic_gate"]}
        passed_after = {key for key, row in after.items() if row["deterministic_gate"]}
        comparisons[group] = {
            "questions": len(cases), "before": len(passed_before), "after": len(passed_after),
            "gained": sorted(passed_after - passed_before), "lost": sorted(passed_before - passed_after),
        }
        if FIXED in scores["after"]:
            comparisons[group]["fixed_after"] = sum(row["deterministic_gate"] for row in scores["after"][FIXED].values())
    base, new = revisions["before"], revisions["after"]
    stable_keys = base.keys() - {"implementation", "source_snapshot"}
    if (base.keys() != new.keys() or any(base[key] != new[key] for key in stable_keys)
        or base["source_snapshot"] == new["source_snapshot"]):
        raise ValueError("Run controls differ or the combined data and implementation snapshot did not advance")
    old_code, new_code = base["implementation"], new["implementation"]
    if old_code.keys() != new_code.keys() or {key for key in old_code if old_code[key] != new_code[key]} != CHANGED:
        raise ValueError("Unexpected evaluation implementation changes")
    return {"split": "development", "independent_questions": 0, "model": base["model"]["name"],
            "model_digest": base["model"]["digest"], "replayed_cells": cell_count, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-trace-docs-") as directory:
        result = audit(Path(directory))
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
