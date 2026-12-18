"""Run and replay the mentor's local CPU token-sharding experiment."""
import argparse
from array import array
from contextlib import closing
import ctypes
from dataclasses import dataclass
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from coursework.week03.precision import input_patterns
from coursework.week03.run import ROOT, SHAPES, BOUNDARIES, csv_rows, digest, json_data, manifest
from scripts.summarize import percentile

PATHS = ("serial", "two_process", "transport")
PROCESSES = 2
WARMUPS = 5
TRIALS = 20
SEED = 2026
FLOAT_BYTES = ctypes.sizeof(ctypes.c_float)
TIMEOUT = 30
FILES = ("metadata.json", "raw.json", "summary.json")
PROTOCOL_VERSION = 2
LEGACY_SHA256 = "4df35f26ec0131b0482ce1879506e07d5fc7d1f3bdf46e04ea6a428862f16336"
SAMPLING_POLICY = {"path_selection": "before_wall_clock", "output_validation": "after_all_sampling",
                   "file_writes": "after_all_sampling", "warmup_scope": "per_shape_per_path",
                   "independent_unit": "one_parent_process_and_pool"}
_KERNEL = None


def token_spans(tokens, workers):
    if type(tokens) is not int or type(workers) is not int or tokens < 0 or workers < 1:
        raise ValueError("expected nonnegative tokens and positive workers")
    quotient, remainder = divmod(tokens, workers)
    offset = 0
    for worker in range(workers):
        size = quotient + (worker < remainder)
        if size:
            yield offset, size
            offset += size


@dataclass(frozen=True)
class Shard:
    start: int
    tokens: int
    hidden: int
    values: bytes
    bias: bytes


def batches():
    if FLOAT_BYTES != 4 or array("f").itemsize != FLOAT_BYTES:
        raise RuntimeError("benchmark requires native binary32")
    for shape in csv_rows(SHAPES):
        tokens, hidden = int(shape["tokens"]), int(shape["hidden"])
        count = tokens * hidden
        bias, patterns = input_patterns(hidden)
        pattern = patterns["reference"]
        repeats, remainder = divmod(count, len(pattern))
        values = pattern * repeats + pattern[:remainder]
        x, b = array("f", values).tobytes(), array("f", bias).tobytes()
        y = array("f", (max(0.0, value + bias[i % hidden]) for i, value in enumerate(values))).tobytes()
        yield shape["case"], tokens, hidden, x, b, y


def shards(x, bias, tokens, hidden, workers):
    if (type(tokens) is not int or type(hidden) is not int or type(workers) is not int
            or tokens < 0 or hidden < 1 or workers < 1):
        raise ValueError("expected nonnegative tokens and positive integer hidden/workers")
    stride = hidden * FLOAT_BYTES
    if len(x) != tokens * stride or len(bias) != stride:
        raise ValueError("payload length does not match the declared shape")
    return [Shard(start, rows, hidden, x[start * stride:(start + rows) * stride], bias)
            for start, rows in token_spans(tokens, workers)]


def load_kernel(path, ready=None):
    global _KERNEL
    pointer = ctypes.POINTER(ctypes.c_float)
    _KERNEL = ctypes.CDLL(str(path)).fused_bias_relu
    _KERNEL.argtypes = (pointer, pointer, pointer, ctypes.c_int, ctypes.c_int)
    _KERNEL.restype = ctypes.c_int
    if ready is not None:
        ready.put({"pid": os.getpid(), "library_sha256": digest(Path(path).read_bytes())})


def measure_shard(job):
    path, shard = job
    if path == "transport":
        return shard.values, 0, os.getpid()

    count = shard.tokens * shard.hidden
    tensor_type = ctypes.c_float * count
    values = tensor_type.from_buffer_copy(shard.values)
    bias = (ctypes.c_float * shard.hidden).from_buffer_copy(shard.bias)
    output = tensor_type()
    start = perf_counter_ns()
    status = _KERNEL(values, bias, output, count, shard.hidden)
    elapsed = perf_counter_ns() - start
    if status != 0:
        raise RuntimeError("native kernel rejected the input")
    return bytes(output), elapsed, os.getpid()


def serial_request(jobs):
    return [measure_shard(jobs[0])]


def pooled_request(pool, jobs):
    return pool.map_async(measure_shard, jobs, chunksize=1).get(timeout=TIMEOUT)


def request(execute, jobs):
    start = perf_counter_ns()
    replies = execute(jobs)
    wall = perf_counter_ns() - start
    return wall, replies


def checked_record(case, tokens, hidden, path, trial, order, wall, replies, parts, expected):
    check(len(replies) == len(parts), "worker reply count differs")
    combined = b"".join(value for value, _, _ in replies)
    rows = [{"pid": pid, "start_token": shard.start, "tokens": shard.tokens, "kernel_ns": elapsed,
             "input_bytes": len(shard.values), "bias_bytes": len(shard.bias), "output_bytes": len(value)}
            for shard, (value, elapsed, pid) in zip(parts, replies)]
    return {"case": case, "tokens": tokens, "hidden": hidden, "path": path,
            "trial": trial, "order": order, "unit": "ns", "wall_ns": wall,
            "output_sha256": digest(combined), "output_matches_reference": combined == expected, "workers": rows}


def collect(pool):
    rng = random.Random(SEED)
    inputs = list(batches())
    prepared = []
    execute_pool = partial(pooled_request, pool)
    executors = {"serial": serial_request, "two_process": execute_pool, "transport": execute_pool}
    for case, tokens, hidden, x, b, y in inputs:
        serial = shards(x, b, tokens, hidden, 1)
        parallel = shards(x, b, tokens, hidden, PROCESSES)
        parts = {"serial": serial, "two_process": parallel, "transport": parallel}
        jobs = {path: [(path, shard) for shard in parts[path]] for path in PATHS}
        schedule = [(trial, order, path) for trial in range(-WARMUPS, TRIALS)
                    for order, path in enumerate(rng.sample(PATHS, len(PATHS)))]
        prepared.append((case, tokens, hidden, x, y, parts, jobs, schedule))
    # Retain raw replies; no concatenate/compare/hash/log/file write until ALL sampling ends.
    captured = [None] * (len(inputs) * (WARMUPS + TRIALS) * len(PATHS))
    index = 0
    for case_index, (_, _, _, _, _, _, jobs, schedule) in enumerate(prepared):
        for trial, order, path in schedule:
            wall, replies = request(executors[path], jobs[path])
            captured[index] = (case_index, trial, order, path, wall, replies)
            index += 1
    observations, warmups = [], []
    for case_index, trial, order, path, wall, replies in captured:
        case, tokens, hidden, x, y, parts, _, _ = prepared[case_index]
        row = checked_record(case, tokens, hidden, path, trial, order, wall, replies,
                             parts[path], x if path == "transport" else y)
        (warmups if trial < 0 else observations).append(row)
    print(f"Processed {len(observations)} samples and {len(warmups)} warmup requests after sampling", flush=True)
    return observations, warmups


def source_digests():
    files = [Path(__file__), Path(__file__).with_name("wrapper.cpp"), SHAPES, BOUNDARIES,
             ROOT / "工具/candidate.hpp", ROOT / "工具/element.cuh", ROOT / "week03/precision.py",
             ROOT / "week03/run.py", ROOT.parent / "scripts/summarize.py", ROOT / "briefs/实验工作说明.pdf"]
    return {path.relative_to(ROOT.parent).as_posix(): digest(path.read_bytes()) for path in files}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_sources(meta):
    expected = source_digests()
    if "protocol_version" not in meta:
        legacy = Path(__file__).with_name("legacy") / "lab_v1.py"
        check(digest(legacy.read_bytes()) == LEGACY_SHA256, "historical runner archive differs")
        expected["coursework/week04/lab.py"] = LEGACY_SHA256
    else:
        check(type(meta["protocol_version"]) is int and meta["protocol_version"] == PROTOCOL_VERSION,
              "unsupported protocol version")
    check(meta["sources"] == expected, "experiment source hashes differ")


def group_records(rows, meta, layouts, trial_range):
    parent, workers = meta["parent_pid"], set(meta["worker_pids"])
    check(len(meta["worker_pids"]) == len(workers) == PROCESSES and parent not in workers and
          all(type(pid) is int and pid > 0 for pid in workers | {parent}), "invalid process identities")
    groups = {}
    seen = {}
    for item in rows:
        case, path, trial, order = (item[key] for key in ("case", "path", "trial", "order"))
        check(case in layouts and path in PATHS and type(trial) is int and trial in trial_range
              and type(order) is int and 0 <= order < len(PATHS), "unexpected case, path or trial")
        key = (case, path, trial)
        check(key not in seen, "duplicate sample")
        seen[key] = order
        tokens, hidden, x_hash, y_hash = layouts[case]
        wall = item["wall_ns"]
        check(type(wall) is int and wall > 0 and item["unit"] == "ns", "invalid wall time or unit")
        check(type(item["tokens"]) is int and type(item["hidden"]) is int and
              (item["tokens"], item["hidden"]) == (tokens, hidden), "unexpected shape")
        check(item["output_sha256"] == (x_hash if path == "transport" else y_hash), "output hash differs")
        if meta.get("protocol_version") == PROTOCOL_VERSION:
            check(item.get("output_matches_reference") is True, "output comparison failed")
        receipt = item["workers"]
        expected = list(token_spans(tokens, 1 if path == "serial" else PROCESSES))
        check([(row["start_token"], row["tokens"]) for row in receipt] == expected,
              "worker shard offsets or sizes differ")
        for row in receipt:
            pid, kernel = row["pid"], row["kernel_ns"]
            check(all(type(row[k]) is int for k in ("pid", "start_token", "tokens", "input_bytes",
                                                    "bias_bytes", "output_bytes")), "non-integer receipt field")
            check(pid in ({parent} if path == "serial" else workers), "unexpected worker PID")
            check(type(kernel) is int and (kernel == 0 if path == "transport" else 0 < kernel <= wall),
                  "invalid worker kernel time")
            count = row["tokens"] * hidden * FLOAT_BYTES
            check((row["input_bytes"], row["bias_bytes"], row["output_bytes"]) ==
                  (count, hidden * FLOAT_BYTES, count), "payload sizes differ")
        groups.setdefault((case, path), []).append(item)

    rng = random.Random(SEED)
    for case in layouts:
        for trial in range(-WARMUPS, TRIALS):
            for order, path in enumerate(rng.sample(PATHS, len(PATHS))):
                if trial in trial_range:
                    check(seen.get((case, path, trial)) == order, "missing sample or mismatched order")
    return groups


def summary(rows, meta, warmups=None):
    verify_sources(meta)
    check(meta["byteorder"] == sys.byteorder and meta["warmups"] == WARMUPS and meta["trials"] == TRIALS
          and meta["seed"] == SEED and meta["processes"] == PROCESSES, "experiment protocol differs")
    layouts = {case: (tokens, hidden, digest(x), digest(y)) for case, tokens, hidden, x, _, y in batches()}
    groups = group_records(rows, meta, layouts, range(TRIALS))
    if meta.get("protocol_version") == PROTOCOL_VERSION:
        check(meta.get("sampling_policy") == SAMPLING_POLICY, "sampling policy differs")
        check(isinstance(warmups, list), "warmup receipts required")
        group_records(warmups, meta, layouts, range(-WARMUPS, 0))
        startup = meta["startup_receipts"]
        check(len(startup) == PROCESSES + 1 and {r["pid"] for r in startup} ==
              {meta["parent_pid"], *meta["worker_pids"]}, "startup receipts differ")
        check(all(r["library_sha256"] == meta["library_sha256"] for r in startup),
              "loaded library hashes differ")
    result = {}
    for case in layouts:
        result[case] = {}
        for path in PATHS:
            readings = groups[(case, path)]
            walls = [item["wall_ns"] for item in readings]
            kernels = [max(worker["kernel_ns"] for worker in item["workers"]) for item in readings]
            result[case][path] = {"samples": len(readings), "wall_p50_ns": percentile(walls, .50),
                                  "wall_p95_ns": percentile(walls, .95),
                                  "max_shard_kernel_p50_ns": None if path == "transport" else percentile(kernels, .50),
                                  "both_workers_observed": sum(len({row["pid"] for row in item["workers"]}) == 2
                                                               for item in readings)}
    return result


def build_and_run(directory, compiler):
    source = source_digests()
    with TemporaryDirectory(prefix="bert-week04-") as tmp:
        library = Path(tmp) / ("libop.dylib" if sys.platform == "darwin" else "libop.so")
        flags = ["-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror"]
        flags.extend(["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"])
        command = [compiler, *flags, str(Path(__file__).with_name("wrapper.cpp")), "-o", str(library)]
        build = subprocess.run(command, text=True, capture_output=True, timeout=TIMEOUT)
        (directory / "build.log").write_text(build.stdout + build.stderr, encoding="utf-8")
        build.check_returncode()
        identity = subprocess.run([compiler, "--version"], text=True, capture_output=True,
                                  check=True, timeout=TIMEOUT).stdout.splitlines()[0]
        load_kernel(library)
        library_hash = digest(library.read_bytes())
        parent_receipt = {"pid": os.getpid(), "library_sha256": library_hash}
        # Keep the actual local build; the small public records contain its digest only.
        shutil.copyfile(library, directory / library.name)
        context = multiprocessing.get_context("spawn")
        with closing(context.Queue()) as ready:
            with context.Pool(PROCESSES, initializer=load_kernel, initargs=(library, ready)) as pool:
                startup = [ready.get(timeout=TIMEOUT) for _ in range(PROCESSES)]
                check(len({s["pid"] for s in startup}) == PROCESSES and
                      all(s["library_sha256"] == library_hash for s in startup), "worker startup verification failed")
                rows, warmups = collect(pool)
        meta = {"sources": source, "library_sha256": library_hash,
                "protocol_version": PROTOCOL_VERSION, "sampling_policy": SAMPLING_POLICY,
                "startup_receipts": [parent_receipt, *startup], "build_command": command,
                "compiler": identity, "flags": flags, "platform": platform.platform(),
                "processor": platform.processor(), "python": platform.python_version(),
                "byteorder": sys.byteorder, "parent_pid": os.getpid(), "worker_pids": sorted(s["pid"] for s in startup),
                "processes": PROCESSES, "warmups": WARMUPS, "trials": TRIALS, "seed": SEED}
        # Preserve measured evidence even if the subsequent correctness/statistics gate fails.
        for name, value in (("metadata.json", meta), ("raw.json", rows), ("warmups.json", warmups)):
            (directory / name).write_bytes(json_data(value))
        stats = summary(rows, meta, warmups)

    artifacts = dict(zip(FILES, map(json_data, (meta, rows, stats))))
    artifacts["warmups.json"] = json_data(warmups)
    artifacts["build.log"] = (directory / "build.log").read_bytes()
    artifacts["artifact-manifest.json"] = json_data(manifest(artifacts))
    for name, content in artifacts.items():
        (directory / name).write_bytes(content)


def verify(directory):
    meta = json.loads((directory / "metadata.json").read_bytes())
    names = FILES + (("warmups.json", "build.log") if meta.get("protocol_version") == PROTOCOL_VERSION else ())
    data = {name: (directory / name).read_bytes() for name in names}
    check(json.loads((directory / "artifact-manifest.json").read_bytes()) == manifest(data),
          "artifact hashes differ")
    rows, stored = json.loads(data["raw.json"]), json.loads(data["summary.json"])
    warmups = json.loads(data["warmups.json"]) if "warmups.json" in data else None
    check(summary(rows, meta, warmups) == stored, "stored statistics differ")
    for name in ("libop.so", "libop.dylib"):
        if (directory / name).exists():
            check(digest((directory / name).read_bytes()) == meta["library_sha256"], "local build artifact differs")
    print(f"Verified {len(rows)} samples and {sum(len(row['workers']) for row in rows)} shard receipts")
    if warmups is not None:
        print(f"Verified {len(warmups)} warmup requests and {len(meta['startup_receipts'])} library loads")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    args = parser.parse_args()
    if args.action == "run":
        if sys.platform not in ("darwin", "linux"):
            parser.error("build and run on Linux, WSL2 or macOS; offline verify works with native binary32")
        args.directory.mkdir(parents=True, exist_ok=False)
        try:
            build_and_run(args.directory, args.cxx)
        except Exception as exc:
            (args.directory / "failure.json").write_bytes(json_data({"error_type": type(exc).__name__,
                                                                    "message": str(exc), "sources": source_digests()}))
            raise
    else:
        verify(args.directory)


if __name__ == "__main__":
    main()
