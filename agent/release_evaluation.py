"""Audit and summarize the frozen three-arm evaluation for publication."""

import argparse
from collections import Counter
import json
from pathlib import Path
from sqlite3 import DatabaseError

from pydantic import TypeAdapter

from .assemble_development import write_json
from .blind_review import ReviewReturnError, attach_assignments
from .claim_verification import ProposedAnswer, VerifyClaims, render
from .eval_freeze import Case, FreezeError, Label, build_commitment, hash_bytes, parse_bundle, verify_commitment
from .evaluate_answers import RELEASE_AGENT, score, summarize
from .evaluation_results import FILE, verify_results
from .evidence import EvidenceError
from .inspect_eval_overlap import evidence_coverage
from .numeric_evidence_audit import NumericEvidenceAudit
from .observability import ReplayError, replay
from .profile_capture_diagnosis import PROFILE_DIAGNOSED
from .profile_schedule_diagnosis import SCHEDULE_CHECKED
from .profile_window_diagnosis import WINDOW_CHECKED
from .registered_receipts import RegisteredReceiptReplay
from .release_preflight import MANIFEST, checked_file, verify_implementation, verify_snapshot
from .review_evaluation import ORIGINS, compare_ready_arms, report
from .runtime_tools import TOOLS
from .scoped_evidence import named_timing_cohort
from .trace_documents import DOCUMENT_CITATIONS_REPAIRED, DOCUMENT_CYCLE_EXPORT_VERIFIED, DOCUMENT_VERSION_CHECKED
from .trace_requests import PAIR_MARKERS, PARTIAL_ANSWER, trace_request
from .trace_timing import VERIFIED as TRACE_TIMING_VERIFIED, trace_timing
from .within_protocol_comparison import MARKERS as WITHIN_PROTOCOL_MARKERS


PLANNED_CASES = 40


def audit_answer(result):
    answer = result["answer"]
    if any(row.get("code") in {*WITHIN_PROTOCOL_MARKERS.values(), DOCUMENT_CITATIONS_REPAIRED,
                              DOCUMENT_CYCLE_EXPORT_VERIFIED, DOCUMENT_VERSION_CHECKED, PROFILE_DIAGNOSED, SCHEDULE_CHECKED,
                              WINDOW_CHECKED}
           for row in result["trace"]):
        replay(result, require_references=True)
        return
    if any(row.get("code") in PAIR_MARKERS.values() for row in result["trace"]):
        try:
            replay(result, require_references=True)
        except ReplayError as exc:
            raise FreezeError("Saved paired Trace answer does not match the registered receipts") from exc
        return
    if answer["status"] != "answered":
        return  # The scorer replays partial Trace answers and their bound gap receipts.
    refs = {row["id"]: {key: value for key, value in row.items() if key != "id"} for row in answer["references"]}
    scope = result.get("inferred_source_scope")
    if scope:
        replay(result, require_references=True)
    fields = scope or result
    cohort, version = fields["cohort"], fields["document_version"]
    request = trace_request(result["question"], cohort, fields["required_sources"], set(TOOLS))
    projection = request.projection if request and not request.unavailable else None
    if any(row.get("code") == TRACE_TIMING_VERIFIED for row in result["trace"]):
        compound = trace_timing(result["question"], cohort, result["required_sources"], result["budget"]["max_tools"],
                                set(TOOLS), docs_version=version)
        if not compound:
            raise FreezeError("Saved compound question does not match a Trace and timing plan")
        projection = compound.trace.projection
    verifier = VerifyClaims(refs, result["trace"], cohort=cohort, docs_version=version, trace_projection=projection)
    proposal = ProposedAnswer(status="answered", claims=[row["claim"] for row in answer["claims"]])
    claims, issues = verifier.review(proposal)
    if issues or render("answered", claims) != {key: value for key, value in answer.items() if key != "references"}:
        raise FreezeError("Saved answer does not match the evidence-backed rendering")


def critical_evidence_failures(label, answer):
    if label.outcome == "insufficient_evidence":
        if answer["status"] != "insufficient_evidence":
            yield "answer_where_evidence_required_refusal"
        if answer["references"]:
            yield "unexpected_answer_citation_on_refusal_case"
    elif {row["source_id"] for row in answer["references"]} - set(label.source_ids):
        yield "citation_outside_frozen_scope"


def quality_summary(scored, critical, labels):
    outcomes = {}
    for label in labels.values():
        outcomes.setdefault(label.outcome, []).append(label.id)
    return {
        "critical_automated_failures": {arm: dict(counter) for arm, counter in critical.items()},
        "deterministic_pairs_by_expected_outcome": {
            outcome: compare_ready_arms({arm: {case: passed[case] for case in ids} for arm, passed in scored.items()})
            for outcome, ids in sorted(outcomes.items())
        },
    }


def audit_scored_cells(run_dir, identity, run, summary, cases, labels, *, numeric=None, registered_receipts=None):
    cells = verify_results(run_dir, run)
    arms = identity["arms"]
    if set(cells) != {(case.id, arm) for case in cases for arm in arms}:
        raise FreezeError("Result cells differ from the frozen questions and arms")
    scores = {arm: {} for arm in arms}
    critical = {arm: Counter() for arm in arms}
    receipt_counts = {arm: Counter(matched_tool_receipts=0, skipped_non_catalog_failures=0) for arm in arms}
    evaluator_version = identity["configuration"].get("evaluator_version", 0)
    for case in cases:
        for arm in arms:
            raw = (run_dir / f"{case.id}.{arm}.json").read_bytes()
            if hash_bytes(raw) != cells[case.id, arm]:
                raise FreezeError("A result cell changed while replaying its score")
            cell = json.loads(raw)
            result = cell["result"]
            scope = (result["question"], result["cohort"], result["document_version"], result["required_sources"],
                     result["budget"], result["claim_verification"])
            expected_scope = (case.question, case.cohort or named_timing_cohort(case.question),
                              case.docs_version, sorted(set(case.required_sources)),
                              identity["configuration"]["budget"], True)
            if scope != expected_scope:
                raise FreezeError("Saved result differs from the frozen question, scope or budget")
            verified = score(labels[case.id], result, evaluator_version=evaluator_version)
            audit_answer(result)
            if registered_receipts is not None:
                try:
                    receipt_counts[arm].update(registered_receipts.audit(
                        event for event in result["trace"] if event["event"] == "tool"
                    ))
                except ValueError as exc:
                    raise FreezeError(f"{exc} in {case.id}/{arm}") from exc
            if cell["score"] != verified:
                raise FreezeError("Saved cell score differs from replay")
            scores[arm][case.id] = verified
            critical[arm].update(critical_evidence_failures(labels[case.id], result["answer"]))
            if numeric is not None:
                numeric.record(case.id, arm, labels[case.id], result)
    recomputed = {arm: summarize(list(rows.values())) for arm, rows in scores.items()}
    saved = json.loads(summary)
    if saved["split"] != identity["split"] or saved["arms"] != recomputed:
        raise FreezeError("Saved arm summary differs from replay")
    passed = {arm: {case: row["deterministic_gate"] for case, row in rows.items()} for arm, rows in scores.items()}
    quality = quality_summary(passed, critical, labels)
    if registered_receipts is not None:
        quality["registered_receipts_by_arm"] = {arm: dict(counts) for arm, counts in receipt_counts.items()}
    return recomputed, len(cells), quality


def audit_cells(run_dir, identity, run, summary, cases, labels):
    recomputed, count, _ = audit_scored_cells(run_dir, identity, run, summary, cases, labels)
    return recomputed, count


def candidate_task_evidence(ratings, expected_counts, arms):
    answerable = ("answered", PARTIAL_ANSWER)
    total = sum(expected_counts[outcome] for outcome in answerable)
    slices = ratings["holdout_pairwise_by_expected_outcome"]
    if RELEASE_AGENT not in arms:
        return {"status": "candidate_arm_missing", "answerable_cases": total, "passed": None}
    if not total:
        return {"status": "answerable_cases_absent", "answerable_cases": 0, "passed": 0}
    if slices is None:
        return {"status": "independent_consensus_pending", "answerable_cases": total, "passed": None}
    passed = sum(slices[outcome]["passes"][RELEASE_AGENT] for outcome in answerable if outcome in slices)
    status = "verified_answers_observed" if passed else "no_verified_answers_observed"
    return {"status": status, "answerable_cases": total, "passed": passed}


def release_summary(run_dir, prepared, questions, labels, freeze, assignments, *, numeric_failures=None,
                    evidence_root=None):
    manifest = json.loads(MANIFEST.read_bytes())
    config, rubric = (checked_file(manifest[key]) for key in ("evaluation_config", "rubric"))
    configuration = json.loads(config)
    verify_implementation(configuration)
    public = parse_bundle((prepared / "development/questions.json").read_bytes(),
                          (prepared / "development/labels.json").read_bytes(), "development")
    if public[0] != manifest["development_bundle"]:
        raise FreezeError("Release audit requires the published development bundle")
    q_raw, l_raw, freeze_raw = (path.read_bytes() for path in (questions, labels, freeze))
    held = parse_bundle(q_raw, l_raw, "holdout")
    verify_commitment(freeze_raw, build_commitment(public, held, config, rubric))
    cases = TypeAdapter(list[Case]).validate_json(q_raw)
    gold = {label.id: label for label in TypeAdapter(list[Label]).validate_json(l_raw)}
    paths = [run_dir / name for name in ("run.json", "summary.json", FILE)]
    run, summary, result_manifest = (path.read_bytes() for path in paths)
    identity = {"split": "holdout", "bundle": held[0], "arms": configuration["arms"], "configuration": configuration,
                "result_manifest_required": True, "freeze_sha256": hash_bytes(freeze_raw)}
    if json.loads(run) != identity:
        raise FreezeError("Run identity differs from the committed holdout and published configuration")
    registered = None
    if evidence_root is not None:
        evidence_root = evidence_root.resolve(strict=True)
        root, db, corpus = verify_snapshot(evidence_root, configuration)
        registered = RegisteredReceiptReplay(root, db=db, corpus=corpus)
    numeric = NumericEvidenceAudit(failures=numeric_failures)
    recomputed, cell_count, quality = audit_scored_cells(run_dir, identity, run, summary, cases, gold, numeric=numeric,
                                                        registered_receipts=registered)
    quality["numeric_targets"] = numeric.summary()
    sheets = attach_assignments(run_dir, assignments, expected_rubric=rubric)
    expected_outcomes = {case: label.outcome for case, label in gold.items()}
    expected_counts = Counter(expected_outcomes.values())
    ratings = report(run_dir, [], assigned_sheets=sheets, summary_only=True, expected_outcomes=expected_outcomes)
    if ratings["run_sha256"] != hash_bytes(run) or any(path.read_bytes() != raw
            for path, raw in zip(paths, (run, summary, result_manifest))):
        raise FreezeError("Sealed results changed during the release audit")
    if evidence_root is not None:
        verify_snapshot(evidence_root, configuration)
    quorum = ratings["independent_coverage_complete"]
    blockers = []
    if len(cases) < PLANNED_CASES:
        blockers.append("below_planned_holdout_size")
    if not quorum:
        blockers.append("independent_consensus_pending")
        if ratings.get("independent_identity_conflicts"):
            blockers.append("independent_reviewer_identity_conflict")
    task_evidence = candidate_task_evidence(ratings, expected_counts, identity["arms"])
    candidate_blockers = list(blockers)
    if registered is None:
        candidate_blockers.append("registered_receipt_replay_pending")
    if task_evidence["status"] == "candidate_arm_missing":
        candidate_blockers.append("candidate_arm_missing")
    else:
        if task_evidence["status"] == "answerable_cases_absent":
            candidate_blockers.append("answerable_holdout_cases_absent")
        if task_evidence["status"] == "no_verified_answers_observed":
            candidate_blockers.append("verified_answerable_results_absent")
        if quality["critical_automated_failures"][RELEASE_AGENT]:
            candidate_blockers.append("critical_automated_evidence_failures")
        if any(family["mismatch"] for family in quality["numeric_targets"][RELEASE_AGENT].values()):
            candidate_blockers.append("critical_numeric_evidence_failures")
        if ratings["independent_coverage"][RELEASE_AGENT]["critical_consensus_failures"]:
            candidate_blockers.append("critical_independent_evidence_failures")
    return {
        "format": "profiler-agent-evaluation-release/5",
        "release_ready": not blockers,
        "blockers": blockers,
        "candidate_release_ready": not candidate_blockers,
        "candidate_release_blockers": candidate_blockers,
        "candidate_arm": RELEASE_AGENT,
        "candidate_task_evidence": task_evidence,
        "holdout_cases": len(cases),
        "planned_holdout_cases": PLANNED_CASES,
        "holdout_evidence_coverage": evidence_coverage(held[-1]),
        "expected_outcomes": dict(expected_counts),
        "replayed_cells": cell_count,
        "registered_receipt_verification": "performed" if registered is not None else "not_requested",
        "configuration_sha256": hash_bytes(config),
        "freeze_sha256": hash_bytes(freeze_raw),
        "result_manifest_sha256": hash_bytes(result_manifest),
        "arm_metrics": recomputed,
        "evidence_quality": quality,
        "review": ratings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "prepared", "questions", "labels", "freeze", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--blind-review", action="append", nargs=3, default=[], metavar=("EXPORT", "GRADES", "ORIGIN"))
    parser.add_argument("--require-ready", action="store_true", help="Write the audit and exit 3 if the release is pending")
    parser.add_argument("--require-candidate-ready", action="store_true",
                        help="Write the audit and exit 3 if evaluation or candidate evidence gates are pending")
    parser.add_argument("--private-numeric-details", type=Path,
                        help="Write failure details to a separate private file with original case and receipt identifiers")
    parser.add_argument("--evidence-root", type=Path, help="Recompute catalog-backed tool receipts against the published evidence snapshot")
    args = parser.parse_args()
    if any(origin not in ORIGINS for _, _, origin in args.blind_review):
        parser.error("Unknown review origin")
    if args.private_numeric_details and (args.private_numeric_details.exists()
                                         or args.private_numeric_details.resolve() == args.output.resolve()):
        parser.error("Choose a new, separate destination for private numeric details")
    try:
        assignments = [(Path(exported), Path(raw), origin) for exported, raw, origin in args.blind_review]
        details = [] if args.private_numeric_details else None
        summary = release_summary(args.run, args.prepared, args.questions, args.labels, args.freeze, assignments,
                                  numeric_failures=details, evidence_root=args.evidence_root)
        if details is not None:
            document = {"format": "profiler-agent-private-numeric-audit/1",
                        "freeze_sha256": summary["freeze_sha256"],
                        "result_manifest_sha256": summary["result_manifest_sha256"], "failures": details}
            with args.private_numeric_details.open("x", encoding="utf-8", newline="\n") as output:
                json.dump(document, output, ensure_ascii=False, indent=2, allow_nan=False)
                output.write("\n")
        write_json(args.output, summary)
    except (FreezeError, ReviewReturnError) as exc:
        parser.exit(2, f"{exc}\n")
    except (OSError, DatabaseError, EvidenceError, ValueError, KeyError, TypeError):
        parser.exit(2, "Release audit failed. Check the frozen inputs, sealed results and review packages.\n")
    print(json.dumps({key: summary[key] for key in ("release_ready", "blockers", "candidate_release_ready",
                                                   "candidate_release_blockers", "candidate_task_evidence",
                                                   "holdout_cases", "replayed_cells", "registered_receipt_verification")}))
    if ((args.require_ready and not summary["release_ready"])
            or (args.require_candidate_ready and not summary["candidate_release_ready"])):
        parser.exit(3)


if __name__ == "__main__":
    main()
