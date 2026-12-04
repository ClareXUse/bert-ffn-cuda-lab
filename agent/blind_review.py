"""Export blinded evaluations and attach returned ratings to sealed results."""

import argparse
from collections import defaultdict
import hmac
import json
from pathlib import Path
from secrets import token_bytes
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .eval_freeze import hash_bytes
from .evaluation_results import FILE as RESULT_MANIFEST, verify_results
from .observability import replay
from .review_evaluation import ORIGINS, Rating, ReviewerId, ReviewOrigin, ReviewSheet


FORMAT = "profiler-agent-blind-review/1"
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class CustodyKey(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    format: Literal[FORMAT]
    secret: Digest
    run_sha256: Digest
    result_manifest_sha256: Digest
    packet_sha256: Digest
    review_page_sha256: Digest | None = None
    reviewer_id: ReviewerId | None = None
    reviewer_origin: ReviewOrigin | None = None

    @model_validator(mode="after")
    def assigned_reviewer(self):
        if (self.reviewer_id is None) != (self.reviewer_origin is None):
            raise ValueError("A review assignment needs both a private reviewer code and an origin")
        return self


class BlindRating(Rating):
    item_id: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class ReturnedGrades(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    format: Literal[FORMAT]
    packet_sha256: Digest
    reviewer: str = Field(min_length=1, max_length=80, pattern=r"\S")
    grades: list[BlindRating] = Field(min_length=1)


class ReviewReturnError(ValueError):
    """An actionable conflict between files from a single review assignment."""


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def only(value, fields):
    return {field: value[field] for field in fields if field in value}


def reviewer_answer(result):
    answer = result["answer"]
    response = only(answer, ("status", "answer", "citations"))
    response["claims"] = [only(row, ("text", "citations")) for row in answer.get("claims", ())]
    response["references"] = [only(row, ("id", "source_id", "url", "title", "sha256", "kind"))
                              for row in answer.get("references", ())]
    if refusal := answer.get("refusal_evidence"):
        allowed = (
            "code", "run_id", "original_trace_sha256", "missing_metrics", "available_metrics",
            "baseline_id", "treatment_id", "unit", "version", "kind",
            "requested_basis", "requested_percentile", "excluded_rounds",
        )
        response["refusal_evidence"] = only(refusal, allowed)
        for field in ("trace_gap", "timing_gap"):
            if section := refusal.get(field):
                response["refusal_evidence"][field] = only(section, allowed)
    return response


def review_page(packet, packet_sha256, rubric):
    data = json_bytes({"packet": json.loads(packet), "packet_sha256": packet_sha256,
                       "rubric": rubric.decode("utf-8")}).decode("utf-8").replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return template.replace("{{BLIND_REVIEW_DATA}}", data).encode("utf-8")


def sealed_packet(run_dir, rubric, secret, reviewer_id=None, reviewer_origin=None):
    run = (run_dir / "run.json").read_bytes()
    manifest = (run_dir / RESULT_MANIFEST).read_bytes()
    cells = verify_results(run_dir, run)
    run_hash, manifest_hash = hash_bytes(run), hash_bytes(manifest)
    rows, mapping = {}, {}
    for (case, arm), digest in cells.items():
        raw = (run_dir / f"{case}.{arm}.json").read_bytes()
        if hash_bytes(raw) != digest:
            raise ValueError("A sealed result changed during review preparation")
        result = json.loads(raw)["result"]
        replay(result, require_references=True)
        identity = f"cell\0{run_hash}\0{case}\0{arm}\0{digest}".encode()
        if reviewer_id is not None:
            identity += f"\0reviewer\0{reviewer_id}\0{reviewer_origin}".encode()
        item_id = hmac.digest(secret, identity, "sha256").hex()[:32]
        scope = only(result, ("required_sources", "cohort", "document_version"))
        rows[item_id] = {"item_id": item_id, "question": result["question"], "scope": scope,
                         "response": reviewer_answer(result)}
        mapping[item_id] = {"case_id": case, "arm": arm, "cell_sha256": digest}
    if len(rows) != len(cells):
        raise ValueError("Colliding blind item identifiers")
    if (run_dir / "run.json").read_bytes() != run or (run_dir / RESULT_MANIFEST).read_bytes() != manifest:
        raise ValueError("Evaluation run changed during review preparation")
    packet = {"format": FORMAT, "rubric_sha256": hash_bytes(rubric), "items": [rows[item] for item in sorted(rows)]}
    packet_raw = json_bytes(packet)
    key = CustodyKey(format=FORMAT, secret=secret.hex(), run_sha256=run_hash,
                     result_manifest_sha256=manifest_hash, packet_sha256=hash_bytes(packet_raw),
                     reviewer_id=reviewer_id, reviewer_origin=reviewer_origin)
    return packet_raw, key, mapping


def export(run_dir, rubric, freeze, output, *, reviewer_id=None, reviewer_origin=None):
    run = (run_dir / "run.json").read_bytes()
    identity = json.loads(run)
    if identity["split"] == "holdout":
        commitment = json.loads(freeze) if freeze is not None else None
        if (not isinstance(commitment, dict) or hash_bytes(freeze) != identity.get("freeze_sha256")
            or commitment.get("rubric_sha256") != hash_bytes(rubric)):
            raise ValueError("Holdout review needs the rubric and commitment used by the sealed run")
    packet, key, mapping = sealed_packet(run_dir, rubric, token_bytes(32), reviewer_id, reviewer_origin)
    if hash_bytes(run) != key.run_sha256:
        raise ValueError("Evaluation run changed during review preparation")
    page = review_page(packet, key.packet_sha256, rubric)
    key = key.model_copy(update={"review_page_sha256": hash_bytes(page)})
    output.mkdir()
    private, share = output / "private", output / "share"
    private.mkdir(mode=0o700)
    share.mkdir()
    (private / "key.json").write_bytes(json_bytes(key.model_dump(exclude_none=True)))
    (share / "rubric.md").write_bytes(rubric)
    (share / "packet.json").write_bytes(packet)
    (share / "review.html").write_bytes(page)
    (share / "grades-template.json").write_bytes(json_bytes({"format": FORMAT, "packet_sha256": key.packet_sha256,
        "reviewer": "", "grades": [{"item_id": item, "citations_support": None, "attribution": None,
                                     "completeness": None, "note": ""} for item in sorted(mapping)]}))


def attach(run_dir, exported, grades, origin, *, expected_rubric=None):
    return attach_returns(run_dir, exported, (grades,), origin, expected_rubric=expected_rubric)


def attach_returns(run_dir, exported, grades, origin, *, expected_rubric=None):
    key = CustodyKey.model_validate_json((exported / "private/key.json").read_bytes())
    share = exported / "share"
    delivered = (share / "packet.json").read_bytes()
    if hash_bytes(delivered) != key.packet_sha256:
        raise ValueError("Ratings or packet belong to a different review export")
    if key.review_page_sha256 is not None and hash_bytes((share / "review.html").read_bytes()) != key.review_page_sha256:
        raise ValueError("The archived review page changed after export")
    if key.reviewer_origin is not None and origin != key.reviewer_origin:
        raise ValueError("Review origin differs from its custody assignment")
    rubric = (share / "rubric.md").read_bytes()
    if expected_rubric is not None and rubric != expected_rubric:
        raise ValueError("Review used a different rubric from the frozen evaluation")
    packet, expected, mapping = sealed_packet(run_dir, rubric, bytes.fromhex(key.secret),
                                              key.reviewer_id, key.reviewer_origin)
    if key.model_copy(update={"review_page_sha256": None}) != expected or delivered != packet:
        raise ValueError("Review export no longer matches the sealed run or rubric")
    reviewer = None
    merged = {}
    for raw in grades:
        returned = ReturnedGrades.model_validate_json(raw)
        if returned.packet_sha256 != key.packet_sha256:
            raise ValueError("Ratings or packet belong to a different review export")
        if reviewer is not None and reviewer != returned.reviewer:
            raise ReviewReturnError("Returned grades for one assignment name different reviewers.")
        reviewer = returned.reviewer
        ids = {row.item_id for row in returned.grades}
        if len(ids) != len(returned.grades) or not ids.issubset(mapping):
            raise ValueError("Blind ratings contain duplicate or unknown item IDs")
        for row in returned.grades:
            if merged.setdefault(row.item_id, row) != row:
                raise ReviewReturnError(
                    "Conflicting ratings for one assignment. Submit one corrected export for that assignment.")
    if reviewer is None:
        raise ValueError("At least one returned grades file is required")
    rows = [mapping[item] | row.model_dump(exclude={"item_id"}) for item, row in merged.items()]
    return ReviewSheet(run_sha256=key.run_sha256, origin=origin, reviewer=reviewer,
                       reviewer_id=key.reviewer_id, grades=rows)


def attach_assignments(run_dir, assignments, *, expected_rubric=None):
    by_assignment = defaultdict(list)
    for exported, grades, origin in assignments:
        by_assignment[exported.resolve(), origin].append(grades)
    return [attach_returns(run_dir, exported, (path.read_bytes() for path in files), origin,
                           expected_rubric=expected_rubric)
            for (exported, origin), files in by_assignment.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    issue = commands.add_parser("export")
    bind = commands.add_parser("attach")
    for command in (issue, bind):
        for name in ("run", "output"):
            command.add_argument(f"--{name}", required=True, type=Path)
    issue.add_argument("--rubric", required=True, type=Path)
    issue.add_argument("--freeze", type=Path, help="Commitment required for a sealed holdout run")
    issue.add_argument("--reviewer-id", help="Private, stable reviewer code assigned by the custodian")
    issue.add_argument("--origin", choices=ORIGINS, help="Verified provenance of the assigned reviewer")
    bind.add_argument("--exported", required=True, type=Path, help="Custodian's original export directory")
    bind.add_argument("--grades", required=True, action="append", type=Path,
                      help="Returned grades file. Repeat for multiple files from the same assignment.")
    bind.add_argument("--origin", required=True, choices=ORIGINS, help="Rating provenance verified by the custodian")
    args = parser.parse_args()
    try:
        if args.command == "export":
            export(args.run, args.rubric.read_bytes(), args.freeze.read_bytes() if args.freeze else None, args.output,
                   reviewer_id=args.reviewer_id, reviewer_origin=args.origin)
        else:
            sheet = attach_returns(args.run, args.exported, (path.read_bytes() for path in args.grades), args.origin)
            with args.output.open("xb") as output:
                output.write(json_bytes(sheet.model_dump(exclude_none=True)))
    except ReviewReturnError as exc:
        parser.exit(2, f"{exc}\n")
    except (OSError, ValueError, KeyError, TypeError):
        parser.exit(2, "Blind review failed. Check the sealed result, rubric, returned grades and output paths.\n")


if __name__ == "__main__":
    main()
