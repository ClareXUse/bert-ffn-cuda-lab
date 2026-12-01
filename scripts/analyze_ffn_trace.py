"""Attribute CUDA kernel durations to FFN ranges via CPU launch correlations."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re


def analyze(trace, expected_layers=12, repeats=3):
    events = trace.get("traceEvents", [])
    ranges = []
    calls = defaultdict(int)
    launches = defaultdict(list)
    for e in events:
        if e.get("ph") != "X":
            continue
        match = re.fullmatch(r"bert\.layer\.(\d+)\.ffn", e.get("name", ""))
        if e.get("cat") == "user_annotation" and match:
            layer = int(match[1])
            ranges.append((layer, e))
            calls[layer] += 1
        if e.get("cat") in {"cuda_runtime", "cuda_driver"} and "correlation" in e.get("args", {}):
            args = e["args"]
            launches[(args["correlation"], args.get("External id"))].append(e)
    if set(calls) != set(range(expected_layers)) or any(n != repeats for n in calls.values()):
        raise ValueError("Missing layers or unexpected FFN invocation counts")
    totals = defaultdict(float)
    counts = defaultdict(int)
    names = defaultdict(lambda: defaultdict(float))
    total_us = 0.0
    kernel_count = 0
    for e in events:
        if e.get("cat") != "kernel" or e.get("ph") != "X":
            continue
        duration = float(e["dur"])
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid kernel duration")
        args = e.get("args", {})
        candidates = launches.get((args.get("correlation"), args.get("External id")), [])
        if len(candidates) != 1:
            raise ValueError("Missing or ambiguous CUDA launch correlation")
        launch = candidates[0]
        owners = [layer for layer, region in ranges
                  if (region["pid"], region["tid"]) == (launch["pid"], launch["tid"])
                  and region["ts"] <= launch["ts"] < region["ts"] + region["dur"]]
        if len(owners) > 1:
            raise ValueError("Overlapping FFN ranges would double-count a kernel")
        total_us += duration
        kernel_count += 1
        if owners:
            layer = owners[0]
            totals[layer] += duration
            counts[layer] += 1
            names[layer][e["name"]] += duration
    if total_us <= 0 or any(counts[layer] == 0 for layer in calls):
        raise ValueError("Missing CUDA kernels for FFN ranges")
    ffn_us = sum(totals.values())
    return {"units": "microseconds of CUDA kernel durations; not elapsed latency",
            "attribution": "kernel correlation + External id -> CPU CUDA runtime/driver launch -> same-thread FFN range",
            "limitations": "Kernel durations may overlap. Shares are of summed kernel durations, not encoder latency. One trace only.",
            "kernel_count": kernel_count, "total_kernel_us": total_us,
            "ffn_kernel_us": ffn_us, "ffn_share_of_kernel_sum": ffn_us / total_us,
            "layers": [{"layer": i, "calls": calls[i], "kernel_count": counts[i],
                        "total_kernel_us": totals[i], "mean_kernel_us_per_call": totals[i] / calls[i],
                        "kernels": [{"name": name, "total_us": value}
                                    for name, value in sorted(names[i].items(), key=lambda x: x[1], reverse=True)]}
                       for i in sorted(calls)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-layers", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    result = analyze(json.loads(args.trace.read_text(encoding="utf-8")), args.expected_layers, args.repeats)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "layers"}, indent=2))
