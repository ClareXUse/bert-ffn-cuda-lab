"""Summarize the instructor's original CPU baseline, keeping microsecond units."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from summarize import percentile


def summarize_files(paths, shapes):
    result = []
    for round_id, path in enumerate(paths):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            groups = defaultdict(list)
            for row in csv.DictReader(stream):
                groups[(row["case"], row["mode"])].append(row)
        if {case for case, _ in groups} != set(shapes):
            raise ValueError("Missing or unexpected cases")
        for (case, mode), rows in sorted(groups.items()):
            if len(rows) != 50 or {int(r["trial"]) for r in rows} != set(range(50)):
                raise ValueError(f"{case}: need exactly 50 distinct trials")
            times = [float(r["us"]) for r in rows]
            errors = [float(r["max_abs"]) for r in rows]
            if any(not math.isfinite(x) or x < 0 or x > 1e-6 for x in errors):
                raise ValueError(f"{case}: correctness failed")
            p50 = percentile(times, .5)
            t, h = shapes[case]
            result.append(dict(round=round_id, case=case, mode=mode, tokens=t, hidden=h,
                               samples=len(rows), p50_us=p50, p95_us=percentile(times, .95),
                               tokens_per_s=t * 1e6 / p50, max_abs=max(errors)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--shapes", type=Path, default=Path(__file__).parents[1] / "coursework/输入/形状.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.shapes.open(encoding="utf-8-sig", newline="") as stream:
        shapes = {row["case"]: (int(row["tokens"]), int(row["hidden"])) for row in csv.DictReader(stream)}
    result = summarize_files(args.inputs, shapes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(f"Validated and summarized {len(result)} CPU groups")
