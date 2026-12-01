"""Audit a GPU run for missing/duplicate samples and inconsistent clocks."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path


def audit(metadata, rows):
    args = metadata["args"]
    if metadata["status"] != "completed":
        raise ValueError("Run did not complete")
    expected = set(itertools.product(args["scopes"], [args["dtype"]], args["batches"], args["lengths"],
                                     range(args["rounds"]), range(args["samples"])))
    seen = set()
    anomalies = 0
    for row in rows:
        key = (row["scope"], row["dtype"], int(row["batch"]), int(row["sequence"]), int(row["round"]), int(row["trial"]))
        if key in seen:
            raise ValueError("Duplicate sample")
        seen.add(key)
        gpu, wall, err = (float(row[k]) for k in ("gpu_ms", "wall_ms", "repeat_max_abs"))
        if not all(math.isfinite(x) for x in (gpu, wall, err)) or gpu <= 0 or wall <= 0 or err < 0:
            raise ValueError("Invalid measurement")
        anomalies += gpu > wall + .1
    if seen != expected:
        raise ValueError("Missing or unexpected samples")
    return {"sample_count": len(seen), "sample_coverage": "passed",
            "gpu_exceeds_wall_by_0_1ms": anomalies,
            "timing_status": "needs_review" if anomalies else "no_cross_clock_anomaly_detected",
            "note": "This audit does not establish performance stability or candidate correctness."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.run / "metadata.json").read_text(encoding="utf-8"))
    with (args.run / "raw.csv").open(encoding="utf-8-sig", newline="") as stream:
        result = audit(metadata, list(csv.DictReader(stream)))
    (args.run / "quality.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
