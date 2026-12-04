"""Compare raw Kineto capture spans, CPU annotations and correlated GPU kernel intervals."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, DecimalException
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from zlib import error as CompressionError


LAUNCH_CATEGORIES = {"cuda_runtime", "cuda_driver"}
LAUNCH_NAMES = {
    "cudaLaunchKernel", "cudaLaunchKernelExC", "cudaLaunchCooperativeKernel", "cudaGraphLaunch",
    "cuLaunchKernel", "cuLaunchKernelEx", "cuLaunchCooperativeKernel", "cuGraphLaunch",
    "hipLaunchKernel", "hipModuleLaunchKernel", "hipExtModuleLaunchKernel", "hipGraphLaunch",
}
STEP_NAME = re.compile(r"ProfilerStep#[0-9]+")
CAPTURE_NAME = re.compile(r"PyTorch Profiler(?: \([0-9]+\))?")
FORMAT = "profiler-trace-window/1"


@dataclass(frozen=True)
class Interval:
    start: Decimal
    end: Decimal

    @classmethod
    def from_event(cls, event):
        timestamp, duration = event.get("ts"), event.get("dur")
        if any(type(value) not in (int, Decimal) for value in (timestamp, duration)):
            raise ValueError("Expected numeric timestamps and durations for selected events")
        start, length = Decimal(timestamp), Decimal(duration)
        if not start.is_finite() or not length.is_finite() or length < 0:
            raise ValueError("Selected event has a non-finite timestamp or invalid duration")
        return cls(start, start + length)


def host_thread(event):
    pid, tid = event.get("pid"), event.get("tid")
    if type(pid) not in (int, str) or type(tid) not in (int, str):
        raise ValueError("Expected a process and thread ID for selected host events")
    return pid, tid


def correlation(event):
    args = event.get("args")
    if not isinstance(args, dict):
        return None
    call, external = args.get("correlation"), args.get("External id")
    if type(call) is int and call >= 0 and type(external) is int and external > 0:
        return call, external
    return None


def capture_summary(markers, kernels):
    if len(markers) != 1:
        return {"status": "missing" if not markers else "ambiguous", "markers": len(markers)}
    marker = markers[0]
    if marker.start == marker.end:
        return {"status": "invalid_duration", "markers": 1}
    kernel_window = None
    if kernels:
        kernel_window = {
            "first_start_from_capture_start_us": float(min(k.start for k in kernels) - marker.start),
            "last_end_from_capture_start_us": float(max(k.end for k in kernels) - marker.start),
        }
    return {"status": "observed", "markers": 1, "duration_us": float(marker.end - marker.start),
            "kernel_window": kernel_window,
            "kernels_ending_at_or_before_start": sum(k.end <= marker.start for k in kernels),
            "kernel_intervals_crossing_start": sum(k.start < marker.start < k.end for k in kernels),
            "kernel_intervals_crossing_end": sum(k.start < marker.end < k.end for k in kernels),
            "kernels_starting_at_or_after_end": sum(k.start >= marker.end for k in kernels)}


def range_summary(name, ranges, linked):
    count = sum(map(len, ranges.values()))
    if not count:
        return {"name": name, "status": "missing", "instances": 0}
    ranges = {thread: [span for span in spans if span.start < span.end] for thread, spans in ranges.items()}
    empty_count = count - sum(map(len, ranges.values()))
    scope = {"name": name, "instances": count, "zero_duration_instances": empty_count}
    if empty_count == count:
        return {"status": "invalid_duration", **scope}
    for intervals in ranges.values():
        intervals.sort(key=lambda span: span.start)
        if any(left.end > right.start for left, right in zip(intervals, intervals[1:])):
            return {"status": "overlapping_ranges_on_host_thread", **scope}
    counts = dict.fromkeys(("linked_kernels", "linked_kernel_intervals_overlapping_host_range",
                            "linked_kernels_starting_at_or_after_host_range_end",
                            "linked_kernels_ending_after_host_range"), 0)
    for kernel, launch_time, thread in linked:
        intervals = ranges.get(thread, [])
        index = bisect_right(intervals, launch_time, key=lambda span: span.start) - 1
        if index < 0 or launch_time >= intervals[index].end:
            continue
        window = intervals[index]
        counts["linked_kernels"] += 1
        counts["linked_kernel_intervals_overlapping_host_range"] += (
            max(kernel.start, window.start) < min(kernel.end, window.end))
        counts["linked_kernels_starting_at_or_after_host_range_end"] += kernel.start >= window.end
        counts["linked_kernels_ending_after_host_range"] += kernel.end > window.end
    return {"status": "observed", **scope, **counts}


def inspect_events(document, range_name=None):
    events = document.get("traceEvents") if isinstance(document, dict) else None
    if not isinstance(events, list):
        raise ValueError("Expected a Kineto Chrome JSON object with a traceEvents array")
    launches, ranges = defaultdict(list), defaultdict(list)
    kernels, markers = [], []
    recorded = Counter(dict.fromkeys(("cpu_ops", "recognized_launches", "kernels", "profiler_step_markers"), 0))
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Expected a JSON object for each trace event")
        if event.get("ph") != "X":
            continue
        category, name = event.get("cat"), event.get("name")
        if category == "cpu_op":
            recorded["cpu_ops"] += 1
        elif category == "kernel":
            kernels.append((Interval.from_event(event), correlation(event)))
            recorded["kernels"] += 1
        elif (isinstance(category, str) and category in LAUNCH_CATEGORIES
              and isinstance(name, str) and name.removesuffix("_ptsz").removesuffix("_ptds") in LAUNCH_NAMES):
            launch = Interval.from_event(event)
            thread = host_thread(event)
            if key := correlation(event):
                launches[key].append((launch.start, thread))
            recorded["recognized_launches"] += 1
        elif category == "Trace" and isinstance(name, str) and CAPTURE_NAME.fullmatch(name):
            markers.append(Interval.from_event(event))
        elif category == "user_annotation" and isinstance(name, str):
            if STEP_NAME.fullmatch(name):
                recorded["profiler_step_markers"] += 1
            if name == range_name:
                ranges[host_thread(event)].append(Interval.from_event(event))

    counts = Counter(dict.fromkeys(("linked", "missing_identity", "no_launch", "ambiguous_launch",
                                    "kernel_starts_before_launch"), 0))
    linked = []
    linked_launches = set()
    for kernel, key in kernels:
        candidates = launches.get(key, ())
        if key is None:
            counts["missing_identity"] += 1
        elif not candidates:
            counts["no_launch"] += 1
        elif len(candidates) != 1:
            counts["ambiguous_launch"] += 1
        elif kernel.start < candidates[0][0]:
            counts["kernel_starts_before_launch"] += 1
        else:
            launch_time, thread = candidates[0]
            linked.append((kernel, launch_time, thread))
            linked_launches.add(key)
            counts["linked"] += 1
    counts["recognized_launches_without_linked_kernel"] = recorded["recognized_launches"] - len(linked_launches)
    report = {"capture_window": capture_summary(markers, [kernel for kernel, _ in kernels]),
              "recorded_events": dict(recorded), "kernel_linkage": dict(counts)}
    if range_name is not None:
        report["host_range"] = range_summary(range_name, ranges, linked)
    return report


def unexpected_constant(_):
    raise ValueError("The trace contains a non-finite JSON number")


def audit_trace(path, *, range_name=None, expected_sha256=None):
    raw = path.read_bytes()
    compressed = raw.startswith(b"\x1f\x8b")
    plain = gzip.decompress(raw) if compressed else raw
    trace_digest = sha256(plain).hexdigest()
    if expected_sha256 is not None and trace_digest != expected_sha256.lower():
        raise ValueError("Uncompressed trace SHA-256 differs from the expected digest")
    document = json.loads(plain, parse_float=Decimal, parse_constant=unexpected_constant)
    return {"format": FORMAT, "trace_sha256": trace_digest, "trace_bytes": len(plain),
            "input_sha256": sha256(raw).hexdigest() if compressed else trace_digest, "units": "microseconds",
            **inspect_events(document, range_name)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True, help="Kineto Chrome JSON or gzip-compressed JSON")
    parser.add_argument("--output", type=Path, required=True, help="A new path for the compact audit JSON")
    parser.add_argument("--range", dest="range_name", help="Exact name of a host user annotation")
    parser.add_argument("--expected-sha256", help="SHA-256 of the uncompressed JSON")
    args = parser.parse_args()
    if args.expected_sha256 and not re.fullmatch(r"[a-fA-F0-9]{64}", args.expected_sha256):
        parser.error("Provide a 64-digit SHA-256 value")
    try:
        result = audit_trace(args.trace, range_name=args.range_name, expected_sha256=args.expected_sha256)
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            output.write(payload)
    except (OSError, ValueError, DecimalException, EOFError, CompressionError, RecursionError) as exc:
        parser.exit(2, f"Trace audit failed: {exc}\n")


if __name__ == "__main__":
    main()
