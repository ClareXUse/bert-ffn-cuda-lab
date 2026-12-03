"""Rehearse conflicting independent identities with archived public model answers."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

REPO = Path.cwd().resolve()
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.audit_citation_replay import open_archive
from agent.audit_review_quorum import ARCHIVE, HUMAN, command
from agent.blind_review import CustodyKey, json_bytes, sealed_packet
from agent.eval_freeze import hash_bytes
from agent.evaluation_results import FILE, result_manifest


def rehearse(work, baseline):
    run = work / "run"
    cells = open_archive(REPO / ARCHIVE, run)
    rubric_path, freeze_path = work / "rubric.md", work / "freeze.json"
    rubric = (REPO / "agent/eval/RUBRIC.md").read_bytes().replace(b"\r\n", b"\n")
    rubric_path.write_bytes(rubric)
    freeze = json_bytes({"rubric_sha256": hash_bytes(rubric), "scripted_fixture": True})
    freeze_path.write_bytes(freeze)
    identity = json.loads((run / "run.json").read_bytes())
    identity.update(split="holdout", freeze_sha256=hash_bytes(freeze))
    run_raw = json_bytes(identity)
    (run / "run.json").write_bytes(run_raw)
    (run / FILE).write_bytes(json_bytes(result_manifest(run_raw, (run / "summary.json").read_bytes(), cells)))

    names = set()

    def issue(label, reviewer_id, display, *, origin=HUMAN, arm=None):
        folder = work / label
        command("blind_review", "export", "--run", run, "--rubric", rubric_path, "--freeze", freeze_path,
                "--reviewer-id", reviewer_id, "--origin", origin, "--output", folder)
        names.update((reviewer_id, display))
        key = CustodyKey.model_validate_json((folder / "private/key.json").read_bytes())
        _, _, mapping = sealed_packet(run, rubric, bytes.fromhex(key.secret), reviewer_id, origin)
        returned = json.loads((folder / "share/grades-template.json").read_bytes())
        returned["reviewer"] = display
        returned["grades"] = [grade for grade in returned["grades"] if arm is None or mapping[grade["item_id"]]["arm"] == arm]
        for grade in returned["grades"]:
            grade.update(citations_support=True, attribution="not_applicable", completeness=True, note="Scripted note.")
        path = work / f"{label}.json"
        write_json(path, returned)
        return folder, path, origin

    first = issue("first", "private-alpha-302", "Scripted Reviewer A")
    same = issue("same", "private-beta-691", "ＳＣＲＩＰＴＥＤ　ＲＥＶＩＥＷＥＲ　Ａ")
    third = issue("third", "private-gamma-589", "Scripted Reviewer C")
    fourth = issue("fourth", "private-delta-461", "Scripted Reviewer D")
    left, right = identity["arms"]
    split_a = issue("split-left", "private-split-827", "Scripted Left Identity", arm=left)
    split_b = issue("split-right", "private-split-827", "Scripted Right Identity", arm=right)
    role = issue("role", "private-alpha-302", "Development Role", origin="development_human")

    def summarize(label, assignments, *, should_pass):
        target = work / f"{label}-summary.json"
        arguments = ["--run", run, "--output", target, "--summary-only", "--require-complete"]
        for assignment in assignments:
            arguments.extend(["--blind-review", *assignment])
        exit_code = 0 if should_pass or baseline else 3
        command("review_evaluation", *arguments, exit_code=exit_code)
        raw = target.read_text(encoding="utf-8")
        if any(name in raw or json.dumps(name)[1:-1] in raw for name in names | {"Scripted note."}):
            raise ValueError("A public summary exposed review identities or notes")
        result = json.loads(raw)
        coverage = result["independent_coverage"]
        pairs = result["holdout_pairwise_comparison"]
        return {"exit_code": exit_code, "complete": result["independent_coverage_complete"],
                "ready_cells": sum(row["ready_cells"] for row in coverage.values()),
                "single_review_cells": sum(row["single_review_cells"] for row in coverage.values()),
                "recorded_independent_ratings": sum(row["ratings"] for row in result["results"][HUMAN].values()),
                "paired_cases": pairs[0]["cases"] if pairs is not None else None,
                "identity_conflicts": result.get("independent_identity_conflicts")}

    scenarios = {
        "same_display_name": summarize("same-name", (first, same), should_pass=False),
        "one_custody_id_multiple_names": summarize("split-id", (split_a, split_b, third), should_pass=False),
        "shared_independent_and_development_id": summarize("shared-role", (first, third, role), should_pass=False),
        "two_verified_names": summarize("valid", (third, fourth), should_pass=True),
        "two_verified_names_plus_conflict": summarize("valid-with-conflict", (first, same, third, fourth), should_pass=True),
    }
    total = len(cells)
    for label, row in scenarios.items():
        if baseline or label.startswith("two_verified"):
            assert row["complete"] and row["ready_cells"] == total and row["paired_cases"] == identity["bundle"]["count"]
        else:
            assert not row["complete"] and row["ready_cells"] == 0 and row["paired_cases"] is None
            assert row["identity_conflicts"] == {
                "reviewer_ids": 2 if label == "same_display_name" else 1,
                "excluded_ratings": 2 * total if label == "same_display_name" else total, "affected_cells": total,
            }
    assert scenarios["same_display_name"]["recorded_independent_ratings"] == 2 * total
    return {"archive": ARCHIVE, "public_cases": identity["bundle"]["count"], "archived_model_answers": total,
            "scenarios": scenarios, "independent_cases": 0, "independent_human_ratings": 0, "new_model_generations": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-review-identity-") as scratch:
        result = rehearse(Path(scratch), args.baseline)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
