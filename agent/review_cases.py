"""Operator-managed case revisions; the model has no write tool for this store."""

import argparse
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, TypeAdapter, model_validator
from typing import Literal

DEFAULT_CASES = Path(__file__).with_name("reviewed_cases.json")


class CaseEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: HttpUrl
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class Revision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str = Field(pattern=r"^[a-z0-9-]{1,80}$")
    revision: int = Field(ge=1)
    cohort: str = Field(pattern=r"^[a-z0-9-]{1,80}$")
    protocol: str = Field(min_length=1, max_length=80)
    phenomenon: str = Field(min_length=1, max_length=300)
    evidence: list[CaseEvidence] = Field(default_factory=list, max_length=12)
    correction: str = Field(min_length=1, max_length=400)
    outcome: str = Field(min_length=1, max_length=400)
    review_state: Literal["candidate", "approved", "revoked"] = "candidate"
    reviewer: str | None = Field(default=None, max_length=100)
    review_record: HttpUrl | None = None

    @model_validator(mode="after")
    def require_review(self):
        if self.review_state != "candidate" and (not self.reviewer or not self.review_record):
            raise ValueError("Approval or revocation requires a reviewer and review record")
        if self.review_state == "approved" and not self.evidence:
            raise ValueError("Approved case requires evidence references")
        return self


class CaseLibrary:
    def __init__(self, revisions):
        self.history = tuple(revisions)
        self.latest = {}
        for row in self.history:
            previous = self.latest.get(row.case_id)
            if row.revision != (previous.revision + 1 if previous else 1):
                raise ValueError(f"Nonconsecutive revision for {row.case_id}")
            self.latest[row.case_id] = row

    @classmethod
    def read(cls, path=DEFAULT_CASES):
        return cls(TypeAdapter(list[Revision]).validate_json(path.read_bytes()))

    def append(self, row):
        return CaseLibrary((*self.history, row))

    def hints(self, cohort, protocol):
        return [{"case_id": row.case_id, "revision": row.revision, "phenomenon": row.phenomenon,
                 "correction": row.correction}
                 for row in sorted(self.latest.values(), key=lambda x: x.case_id)
                 if row.review_state == "approved" and row.cohort == cohort and row.protocol == protocol][:2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--append", type=Path, help="Append an operator-reviewed revision JSON to a new file")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    library = CaseLibrary.read(args.file)
    if args.append:
        if not args.out:
            parser.error("--append requires a fresh --out")
        library = library.append(Revision.model_validate_json(args.append.read_bytes()))
        with args.out.open("x", encoding="utf-8") as output:
            json.dump([row.model_dump(mode="json") for row in library.history], output, ensure_ascii=False, indent=2)
            output.write("\n")
    else:
        print(json.dumps([row.model_dump(mode="json") for row in library.latest.values()],
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
