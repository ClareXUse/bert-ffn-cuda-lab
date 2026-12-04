"""Join recorded human or model rubric reviews to immutable evaluation cells."""

import argparse
from collections import Counter, defaultdict
from itertools import chain, combinations
import json
from pathlib import Path
from typing import Annotated, Literal
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .eval_freeze import CaseId, hash_bytes
from .evaluate_answers import dump, fraction, summarize_resources
from .evaluation_results import FILE as RESULT_MANIFEST, verify_results


ORIGINS = ("independent_human", "development_human", "model")
INDEPENDENT_REVIEWERS = 2
ReviewerId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
ReviewOrigin = Literal["independent_human", "development_human", "model"]


class Rating(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    citations_support: bool
    attribution: Literal["pass", "fail", "not_applicable"]
    completeness: bool
    note: str = Field(min_length=1, max_length=1000, pattern=r"\S")


class Review(Rating):
    case_id: CaseId
    arm: CaseId
    cell_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class ReviewSheet(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    run_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    origin: ReviewOrigin
    reviewer: str = Field(min_length=1, max_length=80, pattern=r"\S")
    reviewer_id: ReviewerId | None = None
    grades: list[Review] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_grades(self):
        if len({(grade.arm, grade.case_id) for grade in self.grades}) != len(self.grades):
            raise ValueError("Review grades must be unique by arm and case")
        return self


def disagrees(entries):
    return len({(row["citations_support"], row["attribution"], row["completeness"]) for row in entries}) > 1


def reviewer_name(name):
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split())


def conflicting_independent_ids(sheets):
    names_by_id = defaultdict(set)
    ids_by_name = defaultdict(set)
    origins_by_id = defaultdict(set)
    for sheet in sheets:
        if sheet.reviewer_id is None:
            continue
        origins_by_id[sheet.reviewer_id].add(sheet.origin)
        if sheet.origin != "model":
            name = reviewer_name(sheet.reviewer)
            names_by_id[sheet.reviewer_id].add(name)
            ids_by_name[name].add(sheet.reviewer_id)
    conflicting = {reviewer for reviewer, names in names_by_id.items() if len(names) > 1}
    conflicting.update(reviewer for reviewers in ids_by_name.values() if len(reviewers) > 1 for reviewer in reviewers)
    conflicting.update(reviewer for reviewer, origins in origins_by_id.items() if len(origins) > 1)
    return {reviewer for reviewer in conflicting if "independent_human" in origins_by_id[reviewer]}


def compare_ready_arms(ready):
    pairs = []
    outcomes = {(True, True): "both_pass", (True, False): "left_only",
                (False, True): "right_only", (False, False): "neither_pass"}
    for left, right in combinations(ready, 2):
        counts = {"both_pass": 0, "left_only": 0, "right_only": 0, "neither_pass": 0}
        for case, left_pass in ready[left].items():
            counts[outcomes[left_pass, ready[right][case]]] += 1
        pairs.append({"left_arm": left, "right_arm": right, "cases": len(ready[left]), **counts})
    return pairs


def pair_by_expected_outcome(ready, expected_outcomes, scores):
    grouped = defaultdict(list)
    for case, outcome in expected_outcomes.items():
        grouped[outcome].append(case)
    if any(set(rows) != set(expected_outcomes) for rows in ready.values()):
        raise ValueError("Reviewed cases do not match the frozen outcomes")
    summaries = {}
    for outcome, cases in sorted(grouped.items()):
        selected = {arm: {case: pass_by_case[case] for case in cases} for arm, pass_by_case in ready.items()}
        pairs = compare_ready_arms(selected)
        for pair in pairs:
            left, right = pair["left_arm"], pair["right_arm"]
            shared = [case for case in cases if selected[left][case] and selected[right][case]]
            pair["resources_on_joint_passes"] = {
                arm: summarize_resources([scores[arm][case] for case in shared]) for arm in (left, right)
            } if shared else None
        summaries[outcome] = {"cases": len(cases), "passes": {arm: sum(values.values()) for arm, values in selected.items()},
                              "pairs": pairs}
    return summaries


def report(run_dir: Path, sheets, *, assigned_sheets=(), summary_only=False, expected_outcomes=None):
    """Use only sheets reattached from their custody packages for the completion gate."""
    run = (run_dir / "run.json").read_bytes()
    identity = json.loads(run)
    run_hash = hash_bytes(run)
    has_manifest = (run_dir / RESULT_MANIFEST).exists()
    if identity.get("result_manifest_required") and not has_manifest:
        raise ValueError("The evaluation has not produced a complete result manifest")
    manifested = verify_results(run_dir, run) if has_manifest else None
    rows = defaultdict(list)
    grades = []
    scores = defaultdict(dict)
    seen = set()
    assigned_sheets = tuple(assigned_sheets)
    conflicts = conflicting_independent_ids(assigned_sheets)
    for sheet, attached in chain(((sheet, False) for sheet in sheets), ((sheet, True) for sheet in assigned_sheets)):
        if sheet.run_sha256 != run_hash:
            raise ValueError("Reviewer sheet belongs to a different evaluation")
        assigned = attached and sheet.reviewer_id is not None
        reviewer = sheet.reviewer_id if assigned else reviewer_name(sheet.reviewer)
        for grade in sheet.grades:
            key = (sheet.origin, assigned, reviewer, grade.arm, grade.case_id)
            if key in seen:
                raise ValueError("Duplicate reviewer grade")
            seen.add(key)
            if grade.arm not in identity["arms"]:
                raise ValueError("Reviewer sheet names an unavailable arm")
            if manifested is not None and manifested.get((grade.case_id, grade.arm)) != grade.cell_sha256:
                raise ValueError("Review grade does not belong to a manifested evaluation cell")
            raw = (run_dir / f"{grade.case_id}.{grade.arm}.json").read_bytes()
            if hash_bytes(raw) != grade.cell_sha256:
                raise ValueError("Reviewed cell content has changed")
            cell = json.loads(raw)
            if (cell["arm"], cell["case_id"]) != (grade.arm, grade.case_id):
                raise ValueError("Reviewed cell identity does not match")
            if expected_outcomes is not None:
                score = cell["score"]
                if score["expected_status"] != expected_outcomes.get(grade.case_id):
                    raise ValueError("Reviewed case outcome differs from the frozen label")
                scores[grade.arm][grade.case_id] = score
            corroborated = (grade.citations_support and grade.completeness and grade.attribution != "fail")
            row = grade.model_dump() | {"origin": sheet.origin, "reviewer": sheet.reviewer,
                                       "reviewer_id": sheet.reviewer_id, "assignment_verified": assigned,
                                       "full_gate": corroborated and cell["score"]["deterministic_gate"]}
            if assigned and sheet.origin == "independent_human" and reviewer in conflicts:
                row["independent_identity_conflict"] = True
            rows[(sheet.origin, grade.arm)].append(row)
            grades.append(row)
    by_source = {}
    for (origin, arm), items in rows.items():
        applicable = [row["attribution"] == "pass" for row in items if row["attribution"] != "not_applicable"]
        by_source.setdefault(origin, {})[arm] = {
            "reviewed_cells": len({row["case_id"] for row in items}),
            "ratings": len(items),
            "citations_support": fraction([row["citations_support"] for row in items]),
            "causal_attribution": fraction(applicable),
            "complete_with_evidence": fraction([row["full_gate"] for row in items]),
        }
    independent = {}
    ready = {}
    for arm in identity["arms"]:
        reviewed = defaultdict(list)
        eligible = defaultdict(list)
        for item in rows[("independent_human", arm)]:
            reviewed[item["case_id"]].append(item)
            if item["assignment_verified"] and not item.get("independent_identity_conflict"):
                eligible[item["case_id"]].append(item)
        expected = sum(item_arm == arm for _, item_arm in manifested) if manifested is not None else None
        conflicted = {case for case, entries in eligible.items() if disagrees(entries)}
        ready[arm] = {case: all(row["full_gate"] for row in entries) for case, entries in eligible.items()
                      if len(entries) >= INDEPENDENT_REVIEWERS and case not in conflicted}
        critical = Counter()
        for case in ready[arm]:
            rating = eligible[case][0]
            if not rating["citations_support"]:
                critical["citations_do_not_support_claims"] += 1
            if rating["attribution"] == "fail":
                critical["unsupported_causal_attribution"] += 1
        independent[arm] = {
            "expected_cells": expected, "reviewed_cells": len(reviewed),
            "unreviewed_cells": expected - len(reviewed) if expected is not None else None,
            "reported_disputed_cells": sum(disagrees(entries) for entries in reviewed.values()),
            "all_received_grades_pass": fraction([all(r["full_gate"] for r in entries)
                                                  for entries in reviewed.values()]),
            "eligible_reviewed_cells": len(eligible),
            "without_eligible_review": expected - len(eligible) if expected is not None else None,
            "single_review_cells": sum(len(entries) == 1 for entries in eligible.values()),
            "disputed_cells": len(conflicted), "ready_cells": len(ready[arm]),
            "independent_consensus_pass": fraction(list(ready[arm].values())),
            "critical_consensus_failures": dict(critical),
        }
    complete = (manifested is not None and bool(independent)
                and all(row["ready_cells"] == row["expected_cells"] for row in independent.values()))
    output = {"split": identity["split"], "run_sha256": run_hash, "results": by_source,
              "minimum_independent_reviewers": INDEPENDENT_REVIEWERS,
              "independent_coverage": independent, "independent_coverage_complete": complete,
              "holdout_pairwise_comparison": compare_ready_arms(ready) if complete and identity["split"] == "holdout" else None,
              "result_manifest_verified": manifested is not None}
    if expected_outcomes is not None:
        output["holdout_pairwise_by_expected_outcome"] = (
            pair_by_expected_outcome(ready, expected_outcomes, scores) if complete and identity["split"] == "holdout" else None
        )
    if conflicts:
        excluded = [row for row in grades if row.get("independent_identity_conflict")]
        output["independent_identity_conflicts"] = {
            "reviewer_ids": len(conflicts), "excluded_ratings": len(excluded),
            "affected_cells": len({(row["case_id"], row["arm"]) for row in excluded}),
        }
    if not summary_only:
        output["reviews"] = grades
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--reviews", default=[], type=Path, nargs="+")
    parser.add_argument("--blind-review", action="append", nargs=3, default=[], metavar=("EXPORT", "GRADES", "ORIGIN"),
                        help="Reattach a returned blind review to its original custody package")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary-only", action="store_true", help="Omit reviewer identities, private case IDs and notes")
    parser.add_argument("--require-complete", action="store_true", help="After writing the summary, exit 3 if quorum is pending")
    args = parser.parse_args()
    from .blind_review import ReviewReturnError, attach_assignments

    if any(origin not in ORIGINS for _, _, origin in args.blind_review):
        parser.error("Unknown blind review origin")
    try:
        sheets = [ReviewSheet.model_validate_json(path.read_bytes()) for path in args.reviews]
        assigned = attach_assignments(args.run, [(Path(exported), Path(grades), origin)
                                                 for exported, grades, origin in args.blind_review])
        summary = report(args.run, sheets, assigned_sheets=assigned, summary_only=args.summary_only)
        dump(args.output, summary)
    except ReviewReturnError as exc:
        parser.exit(2, f"{exc}\n")
    except (OSError, ValueError, KeyError, TypeError):
        parser.exit(2, "Review summary failed. Check the sealed run, reviewer identities and returned ratings.\n")
    if args.require_complete and not summary["independent_coverage_complete"]:
        parser.exit(3, "Independent review coverage is pending.\n")


if __name__ == "__main__":
    main()
