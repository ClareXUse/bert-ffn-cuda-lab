"""Cross-check the authoring inventory against the freeze gate for every registered run."""

import argparse
import json
from pathlib import Path

from .assemble_development import write_json
from .eval_freeze import FreezeError, build_commitment, parse_bundle
from .evidence import EvidenceCatalog
from .release_preflight import MANIFEST, checked_file, verify_snapshot


def audit(root, prepared):
    development = parse_bundle((prepared / "development/questions.json").read_bytes(),
                               (prepared / "development/labels.json").read_bytes(), "development")
    preflight = json.loads((prepared / "preflight.json").read_bytes())
    manifest = json.loads(MANIFEST.read_bytes())
    configuration = (prepared / "evaluation-config.json").read_bytes()
    rubric = (prepared / "rubric.md").read_bytes()
    if preflight["development_bundle"] != development[0] or development[0] != manifest["development_bundle"]:
        raise FreezeError("Authoring inventory belongs to a different development bundle")
    if configuration != checked_file(manifest["evaluation_config"]) or rubric != checked_file(manifest["rubric"]):
        raise FreezeError("Authoring inventory requires the published evaluation configuration and rubric")
    evidence, database, _ = verify_snapshot(root, json.loads(configuration))
    runs = EvidenceCatalog(evidence, database).list_runs()
    coverage = preflight["holdout_evidence_coverage"]
    listed = [run_id for group in coverage["authoring_groups"] for run_id in group["run_ids"]]
    frozen = set()
    rejected = 0
    for index, run in enumerate(runs):
        case_id = f"p75-inventory-fixture-{index:03}"
        question = {"id": case_id, "question": f"Audit fixture {index:03} checks the registered retrieval target.",
                    "leakage_groups": ["template:p75-inventory-fixture", "experiment:p75-inventory-fixture"]}
        label = {"id": case_id, "outcome": "insufficient_evidence", "retrieval_ids": [run["files"]["metadata.json"]],
                 "reviewer_checks": ["Exercise the split gate with a registered retrieval target."]}
        held = parse_bundle(json.dumps([question]).encode(), json.dumps([label]).encode(), "fixture")
        try:
            build_commitment(development, held, configuration, rubric)
        except FreezeError as exc:
            if "reuse a registered evidence identity" not in str(exc):
                raise
            rejected += 1
        else:
            frozen.add(run["id"])
    families = sorted({(run["cohort"], run["case"]) for run in runs if run["id"] in frozen})
    if (len(frozen) != len(listed) or frozen != set(listed) or len(frozen) != coverage["runs_outside_development"]
        or len(runs) != coverage["registered_runs"]
        or [list(family) for family in families] != coverage["experiment_families"]["outside_development"]):
        raise FreezeError("Available runs or families differ from the registered freeze gate")
    verify_snapshot(root, json.loads(configuration))
    return {"development_cases": development[0]["count"], "registered_runs_checked": len(runs),
            "eligible_run_fixtures": len(frozen), "blocked_run_fixtures": rejected,
            "eligible_experiment_families": len(families), "authoring_groups": len(coverage["authoring_groups"]),
            "real_independent_cases": 0, "new_gpu_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prepared", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    summary = audit(args.root, args.prepared)
    write_json(args.output, summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
