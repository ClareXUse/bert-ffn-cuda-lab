"""Recompute paired usefulness and resource costs on the sealed public P79 comparison."""

import argparse
import json
from pathlib import Path
from runpy import run_path
import sys
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

REPO = Path.cwd().resolve()
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.blind_review import attach_assignments, export, json_bytes
from agent.eval_freeze import Label, hash_bytes
from agent.evaluate_answers import RELEASE_AGENT, RELEASE_NO_CODE
from agent.evaluation_results import FILE, result_manifest, verify_results
from agent.review_evaluation import report


def prepare_review(work, run, rubric, freeze, name):
    destination = work / name
    export(run, rubric, freeze, destination, reviewer_id=name, reviewer_origin="independent_human")
    returned = json.loads((destination / "share/grades-template.json").read_bytes())
    returned["reviewer"] = f"Scripted review {name}"
    for row in returned["grades"]:
        row.update(citations_support=True, attribution="not_applicable", completeness=True, note="Scripted test grade.")
    output = work / f"{name}.json"
    write_json(output, returned)
    return destination, output, "independent_human"


def compare(work):
    archive = REPO / "agent/p79-evidence/study"
    audit = run_path(str(archive.parent / "replay.py"))["audit"]
    prior = audit(archive, work)
    run = work / "study"
    run_raw = (run / "run.json").read_bytes()
    cells = verify_results(run, run_raw)
    identity = json.loads(run_raw)
    rubric = (REPO / "agent/eval/RUBRIC.md").read_bytes().replace(b"\r\n", b"\n")
    freeze = json_bytes({"rubric_sha256": hash_bytes(rubric), "scripted_fixture": True})
    identity.update(split="holdout", freeze_sha256=hash_bytes(freeze))
    (run / "run.json").write_bytes(json_bytes(identity))
    (run / FILE).write_bytes(json_bytes(result_manifest(json_bytes(identity), (run / "summary.json").read_bytes(), cells)))
    labels = TypeAdapter(list[Label]).validate_json((archive / "labels.json").read_bytes())
    expected = {label.id: label.outcome for label in labels}
    first, second = [prepare_review(work, run, rubric, freeze, name) for name in ("scripted-a", "scripted-b")]
    one = attach_assignments(run, [first], expected_rubric=rubric)
    two = attach_assignments(run, [first, second], expected_rubric=rubric)
    options = {"expected_outcomes": expected, "summary_only": True}
    waiting = report(run, [], assigned_sheets=one, **options)
    assert waiting["holdout_pairwise_by_expected_outcome"] is None
    result = report(run, [], assigned_sheets=two, **options)
    slices = result["holdout_pairwise_by_expected_outcome"]
    assert result["independent_coverage_complete"]
    assert slices["answered"]["passes"][RELEASE_AGENT] == 5 and slices["answered"]["passes"][RELEASE_NO_CODE] == 2
    assert slices["insufficient_evidence"]["cases"] == 1
    selected_pair = next(row for row in slices["answered"]["pairs"]
                         if (row["left_arm"], row["right_arm"]) == (RELEASE_AGENT, RELEASE_NO_CODE))
    assert (selected_pair["cases"], selected_pair["both_pass"], selected_pair["left_only"]) == (5, 2, 3)
    shared_counts = selected_pair["resources_on_joint_passes"]
    totals = ("tool_calls", "model_calls", "input_tokens", "output_tokens")
    for arm in (RELEASE_AGENT, RELEASE_NO_CODE):
        selected = [case for case in expected if expected[case] == "answered"
                    and all(prior["per_case"][case][side]["passed"] for side in (RELEASE_AGENT, RELEASE_NO_CODE))]
        scores = [json.loads((run / f"{case}.{arm}.json").read_bytes())["score"] for case in selected]
        assert shared_counts[arm]["totals"] == {key: sum(score[key] for score in scores) for key in totals}
    raw = json.dumps(slices)
    assert all(case not in raw for case in expected)
    assert "scripted-a" not in raw and "scripted-b" not in raw
    return {"public_cases": len(labels), "replayed_model_answers": len(cells), "real_independent_cases": 0,
            "real_independent_ratings": 0, "new_model_generations": 0,
            "one_assignment_withholds_paired_outcomes": True, "outcomes": slices}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-paired-utility-") as folder:
        output = compare(Path(folder))
    write_json(args.output, output)


if __name__ == "__main__":
    main()
