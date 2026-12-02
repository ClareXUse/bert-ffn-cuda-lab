"""Join recorded human or model rubric reviews to immutable evaluation cells."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .eval_freeze import CaseId, hash_bytes
from .evaluate_answers import dump, fraction


class Review(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    case_id: CaseId
    arm: CaseId
    cell_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    citations_support: bool
    attribution: Literal["pass", "fail", "not_applicable"]
    completeness: bool
    note: str = Field(min_length=1, max_length=1000, pattern=r"\S")


class ReviewSheet(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    run_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    origin: Literal["independent_human", "development_human", "model"]
    reviewer: str = Field(min_length=1, max_length=80, pattern=r"\S")
    grades: list[Review] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_grades(self):
        if len({(grade.arm, grade.case_id) for grade in self.grades}) != len(self.grades):
            raise ValueError("Review grades must be unique by arm and case")
        return self


def report(run_dir: Path, sheets):
    run = (run_dir / "run.json").read_bytes()
    identity = json.loads(run)
    run_hash = hash_bytes(run)
    rows = defaultdict(list)
    grades = []
    seen = set()
    for sheet in sheets:
        if sheet.run_sha256 != run_hash:
            raise ValueError("Reviewer sheet belongs to a different evaluation")
        for grade in sheet.grades:
            key = (sheet.origin, sheet.reviewer, grade.arm, grade.case_id)
            if key in seen:
                raise ValueError("Duplicate reviewer grade")
            seen.add(key)
            if grade.arm not in identity["arms"]:
                raise ValueError("Reviewer sheet names an unavailable arm")
            raw = (run_dir / f"{grade.case_id}.{grade.arm}.json").read_bytes()
            if hash_bytes(raw) != grade.cell_sha256:
                raise ValueError("Reviewed cell content has changed")
            cell = json.loads(raw)
            if (cell["arm"], cell["case_id"]) != (grade.arm, grade.case_id):
                raise ValueError("Reviewed cell identity does not match")
            corroborated = (grade.citations_support and grade.completeness and grade.attribution != "fail")
            row = grade.model_dump() | {"origin": sheet.origin, "reviewer": sheet.reviewer,
                                       "full_gate": corroborated and cell["score"]["deterministic_gate"]}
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
    return {"split": identity["split"], "run_sha256": run_hash, "results": by_source, "reviews": grades}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--reviews", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dump(args.output, report(args.run, [ReviewSheet.model_validate_json(path.read_bytes()) for path in args.reviews]))


if __name__ == "__main__":
    main()
