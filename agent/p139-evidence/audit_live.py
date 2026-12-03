"""Recompute all public answers and receipt hashes against their sealed evaluator version."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


CURRENT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).parent
PARENT = "987e131befbf7fae74df1980b1ab975be8060006"
ARM = "agent_trace_documents"


def audit(args):
    from pydantic import TypeAdapter

    from agent.audit_citation_replay import open_archive
    from agent.eval_freeze import Case, Label, parse_bundle
    from agent.registered_receipts import RegisteredReceiptReplay
    from agent.release_evaluation import audit_scored_cells
    from agent.release_preflight import verify_implementation, verify_snapshot

    before = args.stage == "before"
    if before:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True).strip()
        if revision != PARENT:
            raise ValueError("Baseline replay requires its pinned evaluator commit")
    config_path = (args.checkout / "agent/p138-evidence/evaluation-config.json" if before
                   else ASSETS / "evaluation-config.json")
    published = json.loads(config_path.read_bytes())
    verify_implementation(published)
    root, db, corpus = verify_snapshot(args.root.resolve(strict=True), published)
    receipts = RegisteredReceiptReplay(root, db=db, corpus=corpus)
    evidence = ASSETS / args.stage
    gold = args.prepared / "development"
    questions, labels = ((gold / f"{name}.json").read_bytes() for name in ("questions", "labels"))
    cases = TypeAdapter(list[Case]).validate_json(questions)
    labels_by_id = {row.id: row for row in TypeAdapter(list[Label]).validate_json(labels)}
    with TemporaryDirectory(prefix="profiler-full-development-") as work:
        records = Path(work) / "records"
        cells = open_archive(evidence, records)
        run = (records / "run.json").read_bytes()
        identity = json.loads(run)
        if (identity["bundle"] != parse_bundle(questions, labels, "development")[0]
                or identity["split"] != "development" or identity["arms"] != [ARM]
                or identity["configuration"] != published | {"arms": [ARM]}):
            raise ValueError("Public run differs from its sealed case bundle or model configuration")
        scores, count, quality = audit_scored_cells(records, identity, run, (records / "summary.json").read_bytes(),
                                                    cases, labels_by_id, registered_receipts=receipts)
        outcomes, observations = {}, {}
        for case_id, arm in cells:
            cell = json.loads((records / f"{case_id}.{arm}.json").read_bytes())
            expected = labels_by_id[case_id].outcome
            group = outcomes.setdefault(expected, Counter(passed=0, count=0))
            metric, result = cell["score"], cell["result"]
            group.update(passed=metric["deterministic_gate"], count=1)
            observations[case_id] = {"passed": metric["deterministic_gate"], "expected": expected,
                                     "stop": result["stop_reason"], "model_calls": metric["model_calls"],
                                     "tool_calls": metric["tool_calls"]}
    return {"stage": args.stage, "bundle": identity["bundle"], "model": published["model"], "budget": published["budget"],
            "cases_recomputed": count, "by_expected_outcome": outcomes, "scores": scores[ARM],
            "registered_receipts": quality["registered_receipts_by_arm"][ARM],
            "critical_evidence_failures": quality["critical_automated_failures"][ARM], "cases": observations}


def compare(before, candidate):
    for key in ("bundle", "budget", "model"):
        if before[key] != candidate[key]:
            raise ValueError("The runs have different questions, model or task budget")
    if before["cases"].keys() != candidate["cases"].keys():
        raise ValueError("The replayed runs cover different cases")
    failures_before = {name for name, row in before["cases"].items() if not row["passed"]}
    failures_after = {name for name, row in candidate["cases"].items() if not row["passed"]}
    return {"before": before, "candidate": candidate,
            "resolved": sorted(failures_before - failures_after), "still_open": sorted(failures_before & failures_after),
            "regressed": sorted(failures_after - failures_before), "independent_holdout_cases": 0, "new_gpu_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    p = modes.add_parser("audit")
    p.add_argument("--stage", choices=("before", "candidate"), required=True)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--prepared", required=True, type=Path)
    p.add_argument("--checkout", default=CURRENT, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p = modes.add_parser("compare")
    for field in ("before", "candidate", "output"):
        p.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout.resolve() if args.mode == "audit" else CURRENT))
    from agent.assemble_development import write_json
    output = (audit(args) if args.mode == "audit"
              else compare(json.loads(args.before.read_bytes()), json.loads(args.candidate.read_bytes())))
    write_json(args.output, output)


if __name__ == "__main__":
    main()
