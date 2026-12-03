"""Rehearse writing private-format labels using just the authoring packet as a reference."""

import argparse
import json
from pathlib import Path
from shutil import copytree
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.eval_freeze import FreezeError, hash_bytes
from agent.evaluation_snapshot import encode
from agent.holdout_authoring import collect
from agent.reviewer_preflight import preflight


def audit(root, prepared, archive, private):
    with ZipFile(archive) as packet:
        names = {"AUTHORING.md", "evidence.json", "questions.schema.json", "labels.schema.json", "rubric.md", "manifest.json"}
        if set(packet.namelist()) != names or len(packet.namelist()) != len(names):
            raise ValueError("Unexpected authoring packet contents")
        index = json.loads(packet.read("evidence.json"))
        files = json.loads(packet.read("manifest.json"))["files"]
        contents = {name: packet.read(name) for name in names - {"manifest.json"}}
        if files != {name: {"bytes": len(raw), "sha256": hash_bytes(raw)} for name, raw in contents.items()}:
            raise ValueError("The authoring dossier has a broken manifest")

    runs = index["runs"]
    if {run for group in index["groups"] for run in group["run_ids"]} != set(runs):
        raise ValueError("Authoring groups and exported run records disagree")
    profile = [row["trace"] for row in runs.values() if "trace" in row]
    comparisons = [row["receipt"] for row in index["comparisons"]]
    receipts = [row["config"] for row in runs.values()] + profile + comparisons
    if any(row["sha256"] != hash_bytes(encode(row["result"])) for row in receipts):
        raise ValueError("A published tool receipt did not replay to its expected digest")

    clocks = [row["config"]["result"]["data"] for row in runs.values() if "native_timing" in row["config"]["result"]["data"]]
    excluded = [(row["run_id"], len(row.get("excluded_timing_rounds", ()))) for row in clocks if row.get("excluded_timing_rounds")]
    (original, _), = excluded
    case = runs[original]
    timing, = case["config"]["result"]["data"]["native_timing"]
    fact = next(item for item in index["documents"] if item["fact_id"] == "benchmark_blocked_autorange")
    by_file = case["run"]["files"]
    private.mkdir()
    q, l = (private / filename for filename in ("questions.json", "labels.json"))
    write_json(q, [{"id":"p80-fixture-clock", "question":f"For {original}, what was GPU Event P95 in round 0?",
                    "required_sources":["experiment"],"leakage_groups":["template:p80-clock","experiment:p80-fixture"]},
                   {"id":"p80-fixture-doc", "question":"How does blocked_autorange pick the timing block size in PyTorch 2.7?",
                    "docs_version":fact["version"], "required_sources":["official_docs"],
                    "leakage_groups":["template:p80-doc","document:p80-fixture"]}])
    write_json(l, [{"id":"p80-fixture-clock", "outcome":"answered", "exact_native_fields":True,
                    "source_ids":[by_file[name] for name in ("metadata.json", "raw.csv", "summary.csv")],
                    "native_timings":[{"run_id":original,"round":timing["round"],"basis":"gpu_event","percentile":"p95",
                                        "unit":"ms","value":timing["gpu_p95_ms"]}],
                    "reviewer_checks":["Check the retained round and GPU Event clock."]},
                   {"id":"p80-fixture-doc", "outcome":"answered", "facts":[fact["fact_id"]],
                    "source_ids":[row["id"] for row in fact["proofs"]],
                    "reviewer_checks":["Check calibration and timing overhead against the pinned section."]}])
    freeze = private / "freeze.json"
    result = preflight(root, prepared, q, l, private / "report.json", freeze=freeze)
    if not result["ready"] or result["holdout_cases"] != 2 or not freeze.is_file():
        raise ValueError("The demo author could not produce valid labels from the packet")

    altered = private / "altered-public-input"
    copytree(prepared, altered)
    inventory = altered / "preflight.json"
    public = json.loads(inventory.read_bytes())
    public["holdout_evidence_coverage"]["authoring_groups"][0]["run_ids"][0] = (
        "3090-windows-20261201-01/012-encoder-b1-s128-fp32-eager-w10-p0")
    inventory.write_bytes(encode(public))
    try:
        collect(root, altered)
    except FreezeError as exc:
        if "differs from the eligible registered sources" not in str(exc):
            raise
    else:
        raise ValueError("The altered inventory still exported a development run")

    return {"archive_sha256": hash_bytes(archive.read_bytes()), "groups": len(index["groups"]),
            "run_records": len(runs), "source_ids": len(index["sources"]), "document_sources": len(index["documents"]),
            "tool_receipts": len(receipts), "native_runs": len(clocks),
            "native_rounds": sum(len(row["native_timing"]) for row in clocks),
            "native_samples": sum(r["samples"] for row in clocks for r in row["native_timing"]),
            "excluded_native_rounds": sum(total for _, total in excluded), "trace_receipts": len(profile),
            "comparison_passed": sum(row["result"]["status"] == "ok" for row in comparisons),
            "comparison_errors": sorted(row["result"]["error"]["code"] for row in comparisons if row["result"]["error"]),
            "rehearsal_cases_frozen": result["holdout_cases"], "altered_inventory_rejected": True,
            "independent_holdout_cases": 0, "model_generations": 0, "new_gpu_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prepared", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-authoring-") as tmp:
        result = audit(args.root, args.prepared, args.archive, Path(tmp) / "reviewer")
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
