"""Validate a completed baseline against its declared sample grid and summary."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

from summarize import summarize


def validate(directory):
    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("status") != "completed":
        raise ValueError("Run is not completed")
    if not meta.get("source_commit") or not meta.get("model_commit"):
        raise ValueError("Missing source/model revision")
    if not meta["environment"].get("cuda_available"):
        raise ValueError("CUDA was not available")
    args = meta["args"]
    expected = set(itertools.product(args["scopes"], [args["dtype"]], args["batches"],
                                     args["lengths"], range(args["rounds"]), range(args["samples"])))
    with (directory / "raw.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for row in rows:
        key = (row["scope"], row["dtype"], *(int(row[k]) for k in ("batch", "sequence", "round", "trial")))
        if key in seen:
            raise ValueError(f"Duplicate sample: {key}")
        seen.add(key)
        for field in ("gpu_ms", "wall_ms"):
            value = float(row[field])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {field}: {key}")
        error = float(row["repeat_max_abs"])
        # Baseline repeat stability is expected to be exact; this is not candidate equivalence.
        if not math.isfinite(error) or error != 0:
            raise ValueError(f"Nonzero/nonfinite repeat error: {key}")
    if seen != expected:
        raise ValueError(f"Sample grid mismatch: missing={len(expected-seen)}, unexpected={len(seen-expected)}")
    recalculated = summarize(rows)
    with (directory / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        saved = list(csv.DictReader(f))
    if len(saved) != len(recalculated):
        raise ValueError("Summary group count mismatch")
    keys = ("scope", "dtype", "batch", "sequence", "round")
    saved_by_key = {tuple(row[k] for k in keys): row for row in saved}
    if len(saved_by_key) != len(saved):
        raise ValueError("Duplicate summary group")
    for row in recalculated:
        other = saved_by_key.get(tuple(row[k] for k in keys))
        if other is None:
            raise ValueError("Missing summary group")
        for key, value in row.items():
            if key not in keys and not math.isclose(float(other[key]), float(value), rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"Summary mismatch: {key}")
    if args.get("profile"):
        for scope, batch, sequence in itertools.product(args["scopes"], args["batches"], args["lengths"]):
            name = f"{scope}-{args['dtype']}-b{batch}-s{sequence}"
            trace = json.loads((directory / f"{name}.trace.json").read_text(encoding="utf-8"))
            events = trace.get("traceEvents", [])
            kernels = sum("kernel" in str(e.get("cat", "")).lower() for e in events)
            if not kernels or not any(e.get("cat") == "cpu_op" for e in events):
                raise ValueError(f"Missing CPU/CUDA trace activities: {name}")
            if meta.get("profile_cuda_kernel_events", {}).get(name) != kernels:
                raise ValueError(f"Trace/metadata kernel count mismatch: {name}")
    return {"status": "passed", "samples": len(rows), "groups": len(saved),
            "profile": bool(args.get("profile")), "model_commit": meta["model_commit"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.directory), indent=2))
