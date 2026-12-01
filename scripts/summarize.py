"""Summarize raw latency using nearest-rank percentiles."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def percentile(values, p):
    if not values or not 0 < p <= 1:
        raise ValueError("Need samples and 0 < percentile <= 1")
    if any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("Latency must be finite and positive")
    return sorted(values)[math.ceil(p * len(values)) - 1]


def summarize(rows):
    groups = defaultdict(list)
    keys = ("scope", "dtype", "batch", "sequence", "round")
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    output = []
    for key, samples in sorted(groups.items()):
        gpu = [float(r["gpu_ms"]) for r in samples]
        wall = [float(r["wall_ms"]) for r in samples]
        p50 = percentile(gpu, .5)
        output.append(dict(zip(keys, key), samples=len(samples), gpu_p50_ms=p50,
                           gpu_p95_ms=percentile(gpu, .95), wall_p50_ms=percentile(wall, .5),
                           wall_p95_ms=percentile(wall, .95),
                           gpu_tokens_per_s=int(key[2]) * int(key[3]) * 1000 / p50,
                           repeat_max_abs=max(float(r["repeat_max_abs"]) for r in samples)))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as f:
        result = summarize(csv.DictReader(f))
    if not result:
        raise SystemExit("No samples")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(f"Summarized {len(result)} groups: {args.out}")
