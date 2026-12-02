"""Recompute the mixed outage and healthy-backend dispatch comparisons."""

import argparse
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from .assemble_development import write_json
from .audit_service_soak import verify as verify_soak
from .evidence_dispatch_probe import EVIDENCE, event, verify


def read_trial(path, separate):
    rows = json.loads(path.read_bytes())
    if rows["separate_evidence_worker"] is not separate or rows["cross_session"] != [404] * 6:
        raise ValueError("Unexpected scheduling mode or authorization outcome")
    checked = verify(rows["tasks"], rows["calls"], separate)
    all_ids = [event["id"] for job in rows["tasks"].values() for event in job["events"]]
    if checked != rows["summary"] or len(set(all_ids)) != len(all_ids):
        raise ValueError("Stored metrics or event identity differ from the recovered trial")
    return rows


def benchmark(upstream_path, fifo_paths, split_paths):
    baseline = read_trial(upstream_path, False)
    groups = {"fifo": [read_trial(path, False) for path in fifo_paths],
              "separate": [read_trial(path, True) for path in split_paths]}
    if len(groups["fifo"]) != len(groups["separate"]):
        raise ValueError("The comparison requires paired trials")
    samples = [row for group in groups.values() for row in group]
    if any((item["fixture"], item["submitted_order"]) != (baseline["fixture"], baseline["submitted_order"])
           for item in samples):
        raise ValueError("The comparison used a different fault or request order")
    sha = samples[0]["source_sha256"]
    if any(item["source_sha256"] != sha for item in samples):
        raise ValueError("The paired scheduling modes used different runtime sources")
    for key, group in groups.items():
        latency = [ms for row in group for ms in row["summary"]["evidence_latency_ms"].values()]
        summary = {
            "rounds": len(group), "tasks": sum(len(row["tasks"]) for row in group),
            "evidence_before_timeout": sum(row["summary"]["evidence_finished_before_timeout"] for row in group),
            "evidence_total": len(latency), "median_ms": median(latency),
            "minimum_ms": min(latency), "maximum_ms": max(latency),
            "evidence_case_medians_ms": {case: median(
                row["summary"]["evidence_latency_ms"][case] for row in group) for case in EVIDENCE},
            "model_fifo_rounds": len(group),
        }
        groups[key] = summary
    return {"upstream": baseline["summary"], "modes": groups, "paired_runtime_sha256": sha,
            "verified_fault_cells": len(baseline["tasks"]) + sum(len(row["tasks"]) for row in samples)}


def audit_healthy(summary_path, archive_path, questions, labels):
    summary = json.loads(summary_path.read_bytes())
    if summary["dispatch_mode"] != "fifo" or not summary["model_unchanged"]:
        raise ValueError("The healthy workload changed model or submission semantics")
    with ZipFile(archive_path) as archive:
        # The old auditor asserts FIFO order among all tasks in its single-worker mode.
        proof = verify_soak({**summary, "dispatch_mode": "fifo-with-evidence-worker"}, archive, questions, labels)
        model_tasks = []
        for job in summary["tasks"]:
            row = json.loads(archive.read(job["raw_file"]))
            events = row["events"]
            by_kind = {entry["kind"]: entry["id"] for entry in events}
            if any(step["event"] == "model" for step in row["result"]["trace"]):
                model_tasks.append(tuple(by_kind[key] for key in ("dispatch_requested", "started", "finished")))
    ordered = sorted(model_tasks)
    if not ordered or any(before[2] >= after[1] for before, after in zip(ordered, ordered[1:])):
        raise ValueError("The healthy workload violated model FIFO or the single model slot")
    return {**proof, "model_tasks_fifo": len(ordered), "other_tasks": proof["offered"] - len(ordered),
            "deterministic_gate": summary["evaluation"]["deterministic_gate"], "model": summary["model"]["name"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "healthy-summary", "healthy-archive", "questions", "labels", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("fifo", "separate"):
        parser.add_argument("--" + name, nargs="+", type=Path, required=True)
    args = parser.parse_args()
    fault = benchmark(args.upstream, args.fifo, args.separate)
    healthy = audit_healthy(args.healthy_summary, args.healthy_archive, args.questions, args.labels)
    write_json(args.output, {"fault": fault, "healthy": healthy})


if __name__ == "__main__":
    main()
