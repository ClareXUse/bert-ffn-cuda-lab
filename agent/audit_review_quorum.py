"""Rehearse holdout publication with sealed public answers and scripted ratings."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .assemble_development import write_json
from .audit_citation_replay import open_archive
from .blind_review import CustodyKey, json_bytes, sealed_packet
from .eval_freeze import hash_bytes
from .evaluation_results import FILE, result_manifest
from .release_preflight import REPO


ARCHIVE = "agent/p26-evidence/candidate"
HUMAN = "independent_human"


def command(module, *args, exit_code=0):
    finished = subprocess.run([sys.executable, "-m", f"agent.{module}", *map(str, args)],
                              capture_output=True, text=True, encoding="utf-8", timeout=30)
    if finished.returncode != exit_code:
        raise ValueError(f"Unexpected {module} exit {finished.returncode}; expected {exit_code}")


def rehearse(work):
    run = work / "run"
    cells = open_archive(REPO / ARCHIVE, run)
    rubric = (REPO / "agent/eval/RUBRIC.md").read_bytes().replace(b"\r\n", b"\n")
    rubric_path, freeze_path = work / "rubric.md", work / "freeze.json"
    rubric_path.write_bytes(rubric)
    freeze = json_bytes({"rubric_sha256": hash_bytes(rubric), "scripted_fixture": True})
    freeze_path.write_bytes(freeze)
    identity = json.loads((run / "run.json").read_bytes())
    identity.update(split="holdout", freeze_sha256=hash_bytes(freeze))
    run_raw = json_bytes(identity)
    (run / "run.json").write_bytes(run_raw)
    (run / FILE).write_bytes(json_bytes(result_manifest(run_raw, (run / "summary.json").read_bytes(), cells)))

    def issue(name, reviewer, origin):
        directory = work / name
        command("blind_review", "export", "--run", run, "--rubric", rubric_path, "--freeze", freeze_path,
                "--reviewer-id", reviewer, "--origin", origin, "--output", directory)
        share = directory / "share"
        if any(reviewer.encode() in file.read_bytes() for file in share.iterdir()):
            raise ValueError("A private reviewer code entered the shared directory")
        returned = json.loads((share / "grades-template.json").read_bytes())
        returned["reviewer"] = f"Scripted display {name}"
        for grade in returned["grades"]:
            grade.update(citations_support=True, attribution="not_applicable", completeness=True, note="Fixture only.")
        path = work / f"{name}-returned.json"
        path.write_bytes(json_bytes(returned))
        return directory, path, origin

    first = issue("first", "fixture-alpha-301", HUMAN)
    second = issue("second", "fixture-beta-692", HUMAN)
    model = issue("model", "fixture-model-942", "model")
    alias = issue("alias", "fixture-alpha-301", HUMAN)

    chosen_case, chosen_arm = min(cells)

    returned = json.loads(first[1].read_bytes())
    grades = returned["grades"]
    resumed = []
    for name, partial in (("draft", grades[:3 * len(grades) // 4]), ("continued", grades[len(grades) // 2:])):
        path = work / f"first-{name}.json"
        write_json(path, {**returned, "grades": partial})
        resumed.append((first[0], path, HUMAN))

    def mark_incomplete(assignment, name):
        directory, path, origin = assignment
        key = CustodyKey.model_validate_json((directory / "private/key.json").read_bytes())
        _, _, mapping = sealed_packet(run, rubric, bytes.fromhex(key.secret), key.reviewer_id, key.reviewer_origin)
        chosen = next(item for item, row in mapping.items()
                      if (row["case_id"], row["arm"]) == (chosen_case, chosen_arm))
        changed = json.loads(path.read_bytes())
        next(row for row in changed["grades"] if row["item_id"] == chosen)["completeness"] = False
        target = work / f"{name}-changed.json"
        target.write_bytes(json_bytes(changed))
        return directory, target, origin

    first_changed = mark_incomplete(first, "first")
    second_changed = mark_incomplete(second, "second")

    direct = work / "detached.json"
    command("blind_review", "attach", "--run", run, "--exported", first[0], "--grades", first[1],
            "--origin", HUMAN, "--output", direct)
    combined = work / "detached-resumed.json"
    command("blind_review", "attach", "--run", run, "--exported", first[0],
            "--grades", resumed[0][1], "--grades", resumed[1][1], "--origin", HUMAN, "--output", combined)
    if combined.read_bytes() != direct.read_bytes():
        raise ValueError("Repeated grade files did not reproduce the complete detached sheet")

    def summarize(name, *assignments, direct_file=None, exit_code=3):
        target = work / f"{name}.json"
        args = ["--run", run, "--summary-only", "--require-complete", "--output", target]
        for assignment in assignments:
            args.extend(["--blind-review", *assignment])
        if direct_file is not None:
            args.extend(["--reviews", direct_file])
        command("review_evaluation", *args, exit_code=exit_code)
        if exit_code == 2:
            if target.exists():
                raise ValueError("An invalid review emitted an evaluation summary")
            return {"exit_code": exit_code}
        raw = target.read_bytes()
        if any(value in raw for value in (b"fixture-alpha-301", b"Scripted display", b"trace-coverage-01-count")):
            raise ValueError("A summary exposed private review contents")
        result = json.loads(raw)
        if result["independent_coverage_complete"] != (exit_code == 0):
            raise ValueError("Review quorum disagrees with the completion gate")
        fields = ("single_review_cells", "without_eligible_review", "disputed_cells", "ready_cells")
        counts = {field: sum(arm[field] for arm in result["independent_coverage"].values()) for field in fields}
        return {"exit_code": exit_code, **counts, "pairwise": result["holdout_pairwise_comparison"]}

    scenarios = {
        "one_assigned_reviewer": summarize("one", first),
        "model_does_not_fill_quorum": summarize("mixed", first, model),
        "detached_sheet_does_not_fill_quorum": summarize("detached-only", direct_file=direct),
        "reissued_alias_rejected": summarize("duplicate", first, alias, exit_code=2),
        "relabeled_model_rejected": summarize("relabel", first, (model[0], model[1], HUMAN), exit_code=2),
        "disagreement_blocks_publication": summarize("conflict", first, second_changed),
        "two_agreeing_reviewers": summarize("complete", first, second, exit_code=0),
        "agreed_failure_stays_in_denominator": summarize("agreed-failure", first_changed, second_changed, exit_code=0),
        "resumed_one_assignment": summarize("resumed-one", *resumed),
        "resumed_two_assignments": summarize("resumed-two", *resumed, second, exit_code=0),
        "conflicting_partial_returns_rejected": summarize("resumed-conflict", first, first_changed, second, exit_code=2),
    }
    size = len(cells)
    for key in ("one_assigned_reviewer", "model_does_not_fill_quorum"):
        if scenarios[key]["single_review_cells"] != size or scenarios[key]["pairwise"] is not None:
            raise ValueError("A single independent review was counted as agreed")
    if scenarios["detached_sheet_does_not_fill_quorum"]["without_eligible_review"] != size:
        raise ValueError("A detached rating replaced a verified assignment")
    dispute = scenarios["disagreement_blocks_publication"]
    complete = scenarios["two_agreeing_reviewers"]
    if dispute["disputed_cells"] != 1 or dispute["ready_cells"] != size - 1 or dispute["pairwise"] is not None:
        raise ValueError("Disagreement did not affect precisely one cell")
    pairs = complete["pairwise"]
    if (scenarios["resumed_one_assignment"] != scenarios["one_assigned_reviewer"]
            or scenarios["resumed_two_assignments"] != complete):
        raise ValueError("Overlapping returns changed the independent reviewer counts or paired metrics")
    expected_cases = identity["bundle"]["count"]
    if complete["ready_cells"] != size or len(pairs) != 1 or pairs[0]["both_pass"] != expected_cases:
        raise ValueError("Complete consensus lacks the paired denominators")
    agreed = scenarios["agreed_failure_stays_in_denominator"]["pairwise"][0]
    other_only = "right_only" if agreed["left_arm"] == chosen_arm else "left_only"
    if agreed["cases"] != expected_cases or agreed["both_pass"] != expected_cases - 1 or agreed[other_only] != 1:
        raise ValueError("An agreed failure changed the paired denominator")
    return {"archive": ARCHIVE, "fixture_cells": size, "scenarios": scenarios,
            "independent_holdout_cases": 0, "real_independent_reviews": 0, "new_model_generations": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-review-quorum-") as working:
        result = rehearse(Path(working))
    write_json(args.output, result)


if __name__ == "__main__":
    main()
