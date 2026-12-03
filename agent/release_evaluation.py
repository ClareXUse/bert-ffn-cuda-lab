"""Audit and summarize the frozen three-arm evaluation for publication."""

import argparse
from collections import Counter
import json
from pathlib import Path

from pydantic import TypeAdapter

from .assemble_development import write_json
from .blind_review import attach
from .claim_verification import ProposedAnswer, VerifyClaims, render
from .eval_freeze import Case, FreezeError, Label, build_commitment, hash_bytes, parse_bundle, verify_commitment
from .evaluate_answers import score, summarize
from .evaluation_results import FILE, verify_results
from .inspect_eval_overlap import evidence_coverage
from .release_preflight import MANIFEST, checked_file, verify_implementation
from .review_evaluation import ORIGINS, report
from .runtime_tools import TOOLS
from .scoped_evidence import named_timing_cohort
from .trace_requests import trace_request


PLANNED_CASES = 40


def audit_answer(result):
    answer = result["answer"]
    if answer["status"] != "answered":
        return  # The scorer replays partial Trace answers and their bound gap receipts.
    refs = {row["id"]: {key: value for key, value in row.items() if key != "id"} for row in answer["references"]}
    cohort, version = result["cohort"], result["document_version"]
    request = trace_request(result["question"], cohort, result["required_sources"], set(TOOLS))
    projection = request.projection if request and not request.unavailable else None
    verifier = VerifyClaims(refs, result["trace"], cohort=cohort, docs_version=version, trace_projection=projection)
    proposal = ProposedAnswer(status="answered", claims=[row["claim"] for row in answer["claims"]])
    claims, issues = verifier.review(proposal)
    if issues or render("answered", claims) != {key: value for key, value in answer.items() if key != "references"}:
        raise FreezeError("Saved answer does not match the evidence-backed rendering")


def audit_cells(run_dir, identity, run, summary, cases, labels):
    cells = verify_results(run_dir, run)
    arms = identity["arms"]
    if set(cells) != {(case.id, arm) for case in cases for arm in arms}:
        raise FreezeError("Result cells differ from the frozen questions and arms")
    scores = {arm: [] for arm in arms}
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
            if cell["score"] != verified:
                raise FreezeError("Saved cell score differs from replay")
            scores[arm].append(verified)
    recomputed = {arm: summarize(rows) for arm, rows in scores.items()}
    saved = json.loads(summary)
    if saved["split"] != identity["split"] or saved["arms"] != recomputed:
        raise FreezeError("Saved arm summary differs from replay")
    return recomputed, len(cells)


def release_summary(run_dir, prepared, questions, labels, freeze, assignments):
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
    recomputed, cell_count = audit_cells(run_dir, identity, run, summary, cases, gold)
    sheets = [attach(run_dir, exported, raw.read_bytes(), origin, expected_rubric=rubric)
              for exported, raw, origin in assignments]
    ratings = report(run_dir, [], assigned_sheets=sheets, summary_only=True)
    if ratings["run_sha256"] != hash_bytes(run) or any(path.read_bytes() != raw
            for path, raw in zip(paths, (run, summary, result_manifest))):
        raise FreezeError("Sealed results changed during the release audit")
    quorum = ratings["independent_coverage_complete"]
    blockers = []
    if len(cases) < PLANNED_CASES:
        blockers.append("below_planned_holdout_size")
    if not quorum:
        blockers.append("independent_consensus_pending")
    return {
        "format": "profiler-agent-evaluation-release/1",
        "release_ready": not blockers,
        "blockers": blockers,
        "holdout_cases": len(cases),
        "planned_holdout_cases": PLANNED_CASES,
        "holdout_evidence_coverage": evidence_coverage(held[-1]),
        "expected_outcomes": dict(Counter(label.outcome for label in gold.values())),
        "replayed_cells": cell_count,
        "configuration_sha256": hash_bytes(config),
        "freeze_sha256": hash_bytes(freeze_raw),
        "result_manifest_sha256": hash_bytes(result_manifest),
        "arm_metrics": recomputed,
        "review": ratings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "prepared", "questions", "labels", "freeze", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--blind-review", action="append", nargs=3, default=[], metavar=("EXPORT", "GRADES", "ORIGIN"))
    parser.add_argument("--require-ready", action="store_true", help="Write the audit and exit 3 if the release is pending")
    args = parser.parse_args()
    if any(origin not in ORIGINS for _, _, origin in args.blind_review):
        parser.error("Unknown review origin")
    try:
        assignments = [(Path(exported), Path(raw), origin) for exported, raw, origin in args.blind_review]
        summary = release_summary(args.run, args.prepared, args.questions, args.labels, args.freeze, assignments)
        write_json(args.output, summary)
    except FreezeError as exc:
        parser.exit(2, f"{exc}\n")
    except (OSError, ValueError, KeyError, TypeError):
        parser.exit(2, "Release audit failed. Check the frozen inputs, sealed results and review packages.\n")
    print(json.dumps({key: summary[key] for key in ("release_ready", "blockers", "holdout_cases", "replayed_cells")}))
    if args.require_ready and not summary["release_ready"]:
        parser.exit(3)


if __name__ == "__main__":
    main()
