"""Recheck saved development answers for unsupported and supported metrics."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import assemble, write_json
from agent.audit_citation_replay import open_archive
from agent.comparison_refusals import CODE
from agent.eval_freeze import Case, Label, parse_bundle
from agent.release_evaluation import audit_cells
from agent.release_preflight import MANIFEST, REPO


OUTCOMES = {"timing-p99-unsupported": "insufficient_evidence", "timing-request-p95-unsupported": "insufficient_evidence",
            "trace-partial-gap-power": "partial_answer", "wall-p95-controlled": "answered"}


def audit(work, archive):
    manifest = json.loads(MANIFEST.read_bytes())
    public = work / "public"
    if assemble([(REPO / q, REPO / l) for q, l in manifest["development_members"]], public) != manifest["development_bundle"]:
        raise ValueError("The public release bundle changed")
    for name in ("questions", "labels"):
        rows = json.loads((public / f"{name}.json").read_bytes())
        write_json(work / f"{name}.json", [row for row in rows if row["id"] in OUTCOMES])
    q_raw, l_raw = ((work / f"{name}.json").read_bytes() for name in ("questions", "labels"))
    cases = TypeAdapter(list[Case]).validate_json(q_raw)
    labels = {row.id: row for row in TypeAdapter(list[Label]).validate_json(l_raw)}
    run_dir = work / "run"
    cells = open_archive(archive, run_dir)
    raw = (run_dir / "run.json").read_bytes()
    run = json.loads(raw)
    if run["split"] != "development" or run["bundle"] != parse_bundle(q_raw, l_raw, "development")[0]:
        raise ValueError("The recorded comparison does not match the public case selection")
    metrics, count = audit_cells(run_dir, run, raw, (run_dir / "summary.json").read_bytes(), cases, labels)
    grounded = []
    for case, arm in cells:
        cell = json.loads((run_dir / f"{case}.{arm}.json").read_bytes())
        score, result = cell["score"], cell["result"]
        if not score["deterministic_gate"] or result["stop_reason"] != OUTCOMES[case]:
            raise ValueError("A development result regressed")
        if result["stop_reason"] == "insufficient_evidence":
            proof = result["answer"]["refusal_evidence"]
            if proof["code"] != CODE or (score["model_calls"], score["tool_calls"]) != (0, 2):
                raise ValueError("A supported proof was not recovered from the comparison")
            grounded.append({"case": case, "arm": arm, "proof": proof})
    return {"development_cases": len(cases), "verified_cells": count, "grounded_timing_refusals": grounded,
            "arm_metrics": metrics, "independent_cases": 0, "independent_ratings": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(__file__).parent / "development")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="timing-refusal-") as temporary:
        report = audit(Path(temporary), args.archive)
    write_json(args.output, report)
    print(json.dumps({"verified_cells": report["verified_cells"],
                      "grounded_timing_refusals": len(report["grounded_timing_refusals"])}))


if __name__ == "__main__":
    main()
