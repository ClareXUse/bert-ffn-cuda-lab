"""Independently audit evaluation targets against registered raw timing samples."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import median

from pydantic import TypeAdapter

from .claim_verification import SYNCHRONIZED_WALL, timing_basis
from .eval_freeze import Label, hash_bytes
from .evaluate_answers import dump
from .evidence import CompareRequest, EvidenceCatalog, RunRequest, has_synchronized_wall
from .runtime_tools import dispatch
from .trace_requests import trace_missing_scope


def process_percentiles(raw, expected_count, percentiles, column="gpu_ms"):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    if reader.fieldnames != ["trial", "gpu_ms", "wall_ms"]:
        raise ValueError("Unrecognized timing schema")
    rows = list(reader)
    if len(rows) != expected_count or sorted(int(row["trial"]) for row in rows) != list(range(expected_count)):
        raise ValueError("Incomplete or duplicate trials")
    ordered = sorted(float(row[column]) for row in rows)
    if not ordered or any(not math.isfinite(x) or x <= 0 for x in ordered):
        raise ValueError(f"Invalid timing values in {column}")
    return {f"p{p}": ordered[(p * len(ordered) + 99) // 100 - 1] for p in percentiles}


def process_p50(raw, expected_count):
    return process_percentiles(raw, expected_count, (50,))["p50"]


def targets(catalog, labels):
    conditions = {}
    for label in labels:
        for target in label.numbers:
            key = (target.cohort, target.case, target.warmup, timing_basis(target.basis))
            conditions.setdefault(key, set()).add(95 if "p95" in target.field else 50)
    if not conditions:
        return {}
    runs = catalog.list_runs()
    by_condition = {}
    for key, requested in conditions.items():
        percentiles = sorted(requested | {50})  # Keep P50 in older audit outputs.
        column = "wall_ms" if key[3] == SYNCHRONIZED_WALL else "gpu_ms"
        inputs = {}
        exemplars = {}
        for mode in ("eager", "graph"):
            group = [row for row in runs if (row["cohort"], row["case"], row["warmup"], row["mode"]) == (*key[:3], mode)]
            if not group:
                raise ValueError("A labeled condition is missing a comparison mode")
            exemplars[mode] = group[0]["id"]
            entries = []
            for row in group:
                metadata = catalog.get_run_config(RunRequest(run_id=row["id"]))["config"]
                boundary = {"protocol": row["protocol"], "source_commit": metadata.get("source_commit"),
                            "wall_timing": metadata.get("timer"), "wall_script_sha256": metadata.get("script_sha256")}
                if column == "wall_ms" and not has_synchronized_wall(boundary):
                    raise ValueError("A labeled wall timing condition lacks a registered sample boundary")
                samples = metadata["args"]["samples"]
                source, raw = catalog._read(row["files"]["raw.csv"])
                values = process_percentiles(raw, samples, percentiles, column)
                entries.append({"source_id": source.id, "sha256": source.sha256, "samples": samples,
                                **{f"{name}_ms": value for name, value in values.items()}})
            inputs[mode] = entries
        catalog.compare_runs(CompareRequest(baseline_id=exemplars["eager"], treatment_id=exemplars["graph"]))
        measurements = {}
        for percentile in percentiles:
            base, treatment = (median(row[f"p{percentile}_ms"] for row in inputs[mode]) for mode in ("eager", "graph"))
            ratio = "relative_change_percent" if percentile == 50 else "relative_p95_change_percent"
            measurements.update({f"baseline_p{percentile}": base, f"treatment_p{percentile}": treatment,
                                 ratio: 100 * (treatment - base) / base})
        by_condition[key] = {**measurements, "inputs": inputs}
    return by_condition


def audit(catalog, labels):
    audited = targets(catalog, labels)
    corrections = []
    for label in labels:
        for target in label.numbers:
            key = (target.cohort, target.case, target.warmup, timing_basis(target.basis))
            computed = audited[key]
            value = f"{computed[target.field]:.15f}"
            baseline = "baseline_p95" if "p95" in target.field else "baseline_p50"
            denom = f"{computed[baseline]:.15f}" if target.unit == "%" else None
            if target.value != value or target.denominator_ms != denom:
                corrections.append({"case_id": label.id, "field": target.field,
                                    "previous_value": target.value, "verified_value": value,
                                    "previous_denominator_ms": target.denominator_ms, "verified_denominator_ms": denom})
                target.value, target.denominator_ms = value, denom
    return corrections, [{"cohort": key[0], "case": key[1], "warmup": key[2],
                          **({"basis": key[3]} if key[3] == SYNCHRONIZED_WALL else {}), **value}
                         for key, value in audited.items()]


def audit_traces(catalog, labels):
    fields = {
        "kernel_events": ("gaps.json", "kernel_events"),
        "kernel_union_us": ("gaps.json", "kernel_union_us"),
        "gaps_within_kernel_span_us": ("gaps.json", "gaps_within_kernel_span_us"),
        "kernel_duration_sum_us": ("kernels.json", "total_kernel_us"),
    }
    traces = {}
    rows = []
    for label in labels:
        for target in label.trace_numbers:
            if target.run_id not in traces:
                traces[target.run_id] = catalog.summarize_trace(RunRequest(run_id=target.run_id))
            trace = traces[target.run_id]
            filename, field = fields[target.field]
            if "trace-manifest.json" in trace["sources"] and target.field == "kernel_events":
                filename = "metadata.json"
            value = trace["summaries"].get(filename, {}).get(field)
            if value != target.value or trace["unit"] != "microseconds":
                raise ValueError("A trace target disagrees with the registered profiler summary")
            rows.append({"case_id": label.id, **target.model_dump(), "original_trace_sha256": trace["original_trace_sha256"],
                         "source": trace["sources"][filename]["id"]})
    return rows


def audit_native_timings(catalog, labels):
    records, checks = {}, []
    for label in labels:
        for target in label.native_timings:
            if target.run_id not in records:
                records[target.run_id] = catalog.get_run_config(RunRequest(run_id=target.run_id))
            record = records[target.run_id]
            basis = "wall" if target.basis == "synchronized_wall" else "gpu"
            rows = [row for row in record.get("native_timing", ()) if row["round"] == target.round]
            if len(rows) != 1 or rows[0][f"{basis}_{target.percentile}_ms"] != target.value:
                raise ValueError("A native baseline target differs from the registered timing")
            checks.append({"case_id":label.id,**target.model_dump()})
    return checks


def audit_trace_refusals(catalog, labels):
    receipts, rows = {}, []
    for label in labels:
        target = label.trace_refusal
        if target is None:
            continue
        if target.run_id not in receipts:
            receipts[target.run_id] = dispatch(catalog, None, "summarize_trace", {"run_id": target.run_id}).model_dump(mode="json")
        scope = trace_missing_scope(receipts[target.run_id], target.run_id, target.missing_metrics)
        if scope is None or scope["original_trace_sha256"] != target.original_trace_sha256:
            raise ValueError("A trace refusal target disagrees with the registered profiler summary")
        rows.append({"case_id": label.id, **scope})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "db", "labels", "report"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--write-labels", type=Path)
    args = parser.parse_args()
    raw = args.labels.read_bytes()
    labels = TypeAdapter(list[Label]).validate_json(raw)
    catalog = EvidenceCatalog(args.root, args.db)
    changes, conditions = audit(catalog, labels)
    traces = audit_traces(catalog, labels)
    native = audit_native_timings(catalog, labels)
    refusals = audit_trace_refusals(catalog, labels)
    if args.write_labels:
        if args.write_labels.resolve() == args.labels.resolve():
            parser.error("Keep the original labels and use a separate corrected output")
        dump(args.write_labels, [label.model_dump(mode="json") for label in labels])
    report = {"label_input_sha256": hash_bytes(raw), "method": "nearest-rank process P50, median across processes",
              "conditions": conditions, "corrections": changes}
    if traces:
        report["profiler_summary_targets"] = traces
    if native:
        report["native_timing_targets"] = native
    if refusals:
        report["profiler_refusal_targets"] = refusals
    dump(args.report, report)
    if changes and not args.write_labels:
        parser.exit(2)


if __name__ == "__main__":
    main()
