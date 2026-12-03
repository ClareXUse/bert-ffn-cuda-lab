"""Reproduce the publication audit against the sealed public comparison."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import assemble, write_json
from agent.archived_trace_audit import audit_archived_cells
from agent.audit_citation_replay import open_archive
from agent.blind_review import json_bytes
from agent.eval_freeze import Case, FreezeError, Label, hash_bytes, parse_bundle
from agent.evaluation_results import FILE, result_manifest
from agent.release_preflight import MANIFEST, REPO, checked_file


CASES = {"trace-wide-short-coverage-shapes", "trace-partial-gap-power", "wall-p95-controlled"}


def replay(work, archive):
    manifest = json.loads(MANIFEST.read_bytes())
    evidence = Path(__file__).parent
    artifacts = json.loads((evidence / "artifacts.json").read_bytes())
    archived = next(row for row in artifacts["files"] if row["path"] == "agent/p52-evidence/evaluation-config.json")
    config = json.loads(checked_file(archived))
    public = work / "development"
    if assemble([(REPO / q, REPO / l) for q, l in manifest["development_members"]], public) != manifest["development_bundle"]:
        raise ValueError("The public bundle changed")
    for name in ("questions", "labels"):
        rows = json.loads((public / f"{name}.json").read_bytes())
        write_json(work / f"{name}.json", [row for row in rows if row["id"] in CASES])
    q_raw, l_raw = ((work / f"{name}.json").read_bytes() for name in ("questions", "labels"))
    bundle = parse_bundle(q_raw, l_raw, "development")[0]
    cases = TypeAdapter(list[Case]).validate_json(q_raw)
    labels = {item.id: item for item in TypeAdapter(list[Label]).validate_json(l_raw)}
    run_dir = work / "run"
    cells = open_archive(archive, run_dir)
    run = (run_dir / "run.json").read_bytes()
    summary = (run_dir / "summary.json").read_bytes()
    identity = json.loads(run)
    if (identity["split"], identity["bundle"], identity["configuration"], identity["arms"]) != (
            "development", bundle, config, config["arms"]):
        raise ValueError("The public comparison does not match the pinned inputs")
    arms, count = audit_archived_cells(run_dir, identity, run, summary, cases, labels)

    selected = ("wall-p95-controlled", "agent_trace_documents")
    path = run_dir / f"{selected[0]}.{selected[1]}.json"
    item = json.loads(path.read_bytes())
    item["result"]["answer"]["answer"] += "\nUnsupported comparison."
    raw = json_bytes(item)
    path.write_bytes(raw)
    cells[selected] = hash_bytes(raw)
    (run_dir / FILE).write_bytes(json_bytes(result_manifest(run, summary, cells)))
    try:
        audit_archived_cells(run_dir, identity, run, summary, cases, labels)
    except FreezeError as exc:
        if str(exc) != "Saved answer does not match the evidence-backed rendering":
            raise
    else:
        raise ValueError("A resealed answer with an unsupported display was accepted")
    return {"split": "development", "public_cases": len(cases), "replayed_cells": count,
            "resealed_display_rejected": True, "arm_metrics": arms,
            "independent_cases": 0, "independent_ratings": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(__file__).parent / "public-comparison")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-release-") as workspace:
        result = replay(Path(workspace), args.archive)
    write_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("split", "public_cases", "replayed_cells", "resealed_display_rejected")}))


if __name__ == "__main__":
    main()
