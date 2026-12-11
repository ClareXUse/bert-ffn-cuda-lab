"""Run and replay the mentor's local CPU token-sharding experiment."""
import argparse
from array import array
from contextlib import closing
import ctypes
from dataclasses import dataclass
import json
import multiprocessing
import os
from pathlib import Path
import platform
import random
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
_KERNEL = None


def token_spans(tokens, workers):
    if tokens < 0 or workers < 1:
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
    stride = hidden * FLOAT_BYTES
    return [Shard(start, rows, hidden, x[start * stride:(start + rows) * stride], bias)
            for start, rows in token_spans(tokens, workers)]


def load_kernel(path, ready=None):
    global _KERNEL
    pointer = ctypes.POINTER(ctypes.c_float)
    _KERNEL = ctypes.CDLL(str(path)).fused_bias_relu
    _KERNEL.argtypes = (pointer, pointer, pointer, ctypes.c_int, ctypes.c_int)
    _KERNEL.restype = ctypes.c_int
    if ready is not None:
        ready.put(os.getpid())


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


def request(pool, path, batches_for_path):
    jobs = [(path, shard) for shard in batches_for_path]
    start = perf_counter_ns()
    if path == "serial":
        replies = [measure_shard(jobs[0])]
    else:
        replies = pool.map_async(measure_shard, jobs, chunksize=1).get(timeout=TIMEOUT)
    wall = perf_counter_ns() - start
    combined = b"".join(value for value, _, _ in replies)
    rows = [{"pid": pid, "start_token": shard.start, "tokens": shard.tokens, "kernel_ns": elapsed,
             "input_bytes": len(shard.values), "bias_bytes": len(shard.bias), "output_bytes": len(value)}
            for shard, (value, elapsed, pid) in zip(batches_for_path, replies)]
    return wall, combined, rows


def collect(pool):
    rng = random.Random(SEED)
    observations = []
    for case, tokens, hidden, x, b, y in batches():
        serial = shards(x, b, tokens, hidden, 1)
        parallel = shards(x, b, tokens, hidden, PROCESSES)
        expected = {"serial": y, "two_process": y, "transport": x}
        for trial in range(-WARMUPS, TRIALS):
            for order, path in enumerate(rng.sample(PATHS, len(PATHS))):
                wall, combined, rows = request(pool, path, serial if path == "serial" else parallel)
                if combined != expected[path]:
                    raise ValueError(f"{case}/{path}/{trial}: output differs from reference")
                if trial >= 0:
                    observations.append({"case": case, "tokens": tokens, "hidden": hidden, "path": path,
                                         "trial": trial, "order": order, "unit": "ns", "wall_ns": wall,
                                         "output_sha256": digest(combined), "workers": rows})
        print(f"{case}: {TRIALS * len(PATHS)} samples checked", flush=True)
    return observations


def source_digests():
    files = [Path(__file__), Path(__file__).with_name("wrapper.cpp"), SHAPES, BOUNDARIES,
             ROOT / "工具/candidate.hpp", ROOT / "工具/element.cuh", ROOT / "week03/precision.py",
             ROOT / "week03/run.py", ROOT.parent / "scripts/summarize.py", ROOT / "briefs/实验工作说明.pdf"]
    return {path.relative_to(ROOT.parent).as_posix(): digest(path.read_bytes()) for path in files}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def summary(rows, meta):
    check(meta["sources"] == source_digests(), "experiment source hashes differ")
    check(meta["byteorder"] == sys.byteorder and meta["warmups"] == WARMUPS and meta["trials"] == TRIALS
          and meta["seed"] == SEED and meta["processes"] == PROCESSES, "experiment protocol differs")
    parent, workers = meta["parent_pid"], set(meta["worker_pids"])
    check(len(workers) == PROCESSES and parent not in workers and
          all(type(pid) is int and pid > 0 for pid in workers | {parent}), "invalid process identities")
    layouts = {case: (tokens, hidden, digest(x), digest(y)) for case, tokens, hidden, x, _, y in batches()}
    groups = {}
    seen = {}
    for item in rows:
        case, path, trial, order = (item[key] for key in ("case", "path", "trial", "order"))
        check(case in layouts and path in PATHS and type(trial) is int and 0 <= trial < TRIALS
              and type(order) is int and 0 <= order < len(PATHS), "unexpected case, path or trial")
        key = (case, path, trial)
        check(key not in seen, "duplicate sample")
        seen[key] = order
        tokens, hidden, x_hash, y_hash = layouts[case]
        wall = item["wall_ns"]
        check(type(wall) is int and wall > 0 and item["unit"] == "ns", "invalid wall time or unit")
        check((item["tokens"], item["hidden"]) == (tokens, hidden), "unexpected shape")
        check(item["output_sha256"] == (x_hash if path == "transport" else y_hash), "output hash differs")
        receipt = item["workers"]
        expected = list(token_spans(tokens, 1 if path == "serial" else PROCESSES))
        check([(row["start_token"], row["tokens"]) for row in receipt] == expected,
              "worker shard offsets or sizes differ")
        for row in receipt:
            pid, kernel = row["pid"], row["kernel_ns"]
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
                if trial >= 0:
                    check(seen.get((case, path, trial)) == order, "missing sample or mismatched order")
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
    directory.mkdir(parents=True, exist_ok=False)
    source = source_digests()
    with TemporaryDirectory(prefix="bert-week04-") as tmp:
        library = Path(tmp) / ("libop.dylib" if sys.platform == "darwin" else "libop.so")
        flags = ["-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror"]
        flags.extend(["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"])
        subprocess.run([compiler, *flags, str(Path(__file__).with_name("wrapper.cpp")),
                        "-o", str(library)], check=True, timeout=TIMEOUT)
        identity = subprocess.run([compiler, "--version"], text=True, capture_output=True,
                                  check=True, timeout=TIMEOUT).stdout.splitlines()[0]
        load_kernel(library)
        context = multiprocessing.get_context("spawn")
        with closing(context.Queue()) as ready:
            with context.Pool(PROCESSES, initializer=load_kernel, initargs=(library, ready)) as pool:
                pids = [ready.get(timeout=TIMEOUT) for _ in range(PROCESSES)]
                rows = collect(pool)
        meta = {"sources": source, "library_sha256": digest(library.read_bytes()),
                "compiler": identity, "flags": flags, "platform": platform.platform(),
                "processor": platform.processor(), "python": platform.python_version(),
                "byteorder": sys.byteorder, "parent_pid": os.getpid(), "worker_pids": sorted(pids),
                "processes": PROCESSES, "warmups": WARMUPS, "trials": TRIALS, "seed": SEED}
        stats = summary(rows, meta)

    artifacts = dict(zip(FILES, map(json_data, (meta, rows, stats))))
    artifacts["artifact-manifest.json"] = json_data(manifest(artifacts))
    for name, content in artifacts.items():
        (directory / name).write_bytes(content)


def verify(directory):
    data = {name: (directory / name).read_bytes() for name in FILES}
    check(json.loads((directory / "artifact-manifest.json").read_bytes()) == manifest(data),
          "artifact hashes differ")
    meta, rows, stored = map(json.loads, data.values())
    check(summary(rows, meta) == stored, "stored statistics differ")
    print(f"Verified {len(rows)} samples and {sum(len(row['workers']) for row in rows)} shard receipts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    args = parser.parse_args()
    if args.action == "run":
        if sys.platform not in ("darwin", "linux"):
            parser.error("build and run on Linux, WSL2 or macOS; offline verify works with native binary32")
        build_and_run(args.directory, args.cxx)
    else:
        verify(args.directory)


if __name__ == "__main__":
    main()
