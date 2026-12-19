"""Paired fresh-process CPU efficiency comparison using the unchanged Week 4 protocol."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
from time import get_clock_info

from . import lab
from .audit_results import audit_records

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {"original": "wrapper.cpp", "rows": "row_wrapper.cpp"}
ROUNDS = 3
ORDER_SEED = 20261219


def sources():
    result = lab.source_digests()
    for name in ("coursework/week04/efficiency.py", "coursework/week04/row_wrapper.cpp",
                 "coursework/week04/audit_results.py", "coursework/week03/graph_pass.py",
                 "reports/week04/EFFICIENCY_PLAN.md", "coursework/briefs/项目介绍(1).pdf"):
        result[name] = lab.digest((ROOT / name).read_bytes())
    return result


def save(path, value):
    path.write_bytes(lab.json_data(value))


def read(path):
    return json.loads(path.read_bytes())


def order():
    rng = random.Random(ORDER_SEED)
    return [{"round": i, "variant": v, "directory": f"round-{i}-{v}"}
            for i in range(1, ROUNDS + 1) for v in rng.sample(list(VARIANTS), len(VARIANTS))]


def sample(directory, variant):
    """One subprocess, one library variant, one fresh spawn pool."""
    build = read(directory.parent / "builds.json")[variant]
    library = directory.parent / build["library"]
    library_hash = lab.digest(library.read_bytes())
    lab.check(library_hash == build["sha256"], "build artifact changed before sampling")
    lab.load_kernel(library)
    parent = {"pid": os.getpid(), "library_sha256": library_hash}
    context = multiprocessing.get_context("spawn")
    with closing(context.Queue()) as ready:
        with context.Pool(lab.PROCESSES, initializer=lab.load_kernel, initargs=(library, ready)) as pool:
            startup = [ready.get(timeout=lab.TIMEOUT) for _ in range(lab.PROCESSES)]
            lab.check(len({s["pid"] for s in startup}) == lab.PROCESSES and
                      all(s["library_sha256"] == library_hash for s in startup), "startup differs")
            rows, warmups = lab.collect(pool)
    meta = {"sources": lab.source_digests(), "efficiency_sources": sources(), "variant": variant,
            "library_sha256": library_hash, "protocol_version": lab.PROTOCOL_VERSION,
            "sampling_policy": lab.SAMPLING_POLICY, "startup_receipts": [parent, *startup],
            "compiler": build["compiler"], "flags": build["flags"], "build_command": build["command"],
            "platform": platform.platform(), "python": platform.python_version(),
            "byteorder": sys.byteorder, "parent_pid": os.getpid(),
            "worker_pids": sorted(s["pid"] for s in startup), "processes": lab.PROCESSES,
            "warmups": lab.WARMUPS, "trials": lab.TRIALS, "seed": lab.SEED}
    for name, value in (("metadata.json", meta), ("raw.json", rows), ("warmups.json", warmups)):
        save(directory / name, value)
    stats = lab.summary(rows, meta, warmups)
    audit_records(rows, warmups, meta, stats)
    save(directory / "summary.json", stats)
    (directory / "build.log").write_bytes((directory.parent / build["log"]).read_bytes())
    files = {name: (directory / name).read_bytes() for name in (*lab.FILES, "warmups.json", "build.log")}
    save(directory / "artifact-manifest.json", lab.manifest(files))


def aggregate(runs):
    """Keep the independent run as the unit; never pool the 60 request samples."""
    result = {}
    for shape in lab.csv_rows(lab.SHAPES):
        case, tokens = shape["case"], int(shape["tokens"])
        result[case] = {}
        for path in lab.PATHS:
            entry = {}
            for variant in VARIANTS:
                values = [runs[(i, variant)][case][path] for i in range(1, ROUNDS + 1)]
                medians = [v["wall_p50_ns"] for v in values]
                tails = [v["wall_p95_ns"] for v in values]
                local = [v["max_shard_kernel_p50_ns"] for v in values]
                entry[variant] = {"run_p50_ns": medians, "run_p95_ns": tails,
                                  "median_run_p50_ns": statistics.median(medians),
                                  "median_run_p95_ns": statistics.median(tails),
                                  "run_local_p50_ns": local,
                                  "median_run_local_p50_ns": None if path == "transport" else statistics.median(local),
                                  "equivalent_tokens_per_second": tokens * 1e9 / statistics.median(medians)}
            ratios = [a / b for a, b in zip(entry["original"]["run_p50_ns"], entry["rows"]["run_p50_ns"])]
            entry["paired_p50_original_over_rows"] = ratios
            entry["improved_rounds"] = sum(ratio > 1 for ratio in ratios)
            result[case][path] = entry
    return result


def evidence_files(directory):
    # Native libraries stay local; their hashes and build instructions remain public.
    return {p.relative_to(directory).as_posix(): p.read_bytes() for p in sorted(directory.rglob("*"))
            if p.is_file() and p.suffix in (".json", ".log") and p.name != "efficiency-manifest.json"}


def verify(directory):
    lab.check(not list(directory.rglob("failure.json")), "failed run cannot be accepted")
    lab.check(read(directory / "efficiency-manifest.json") == lab.manifest(evidence_files(directory)),
              "efficiency artifact hashes differ")
    index, builds = read(directory / "index.json"), read(directory / "builds.json")
    lab.check(index["sources"] == sources() and index["order"] == order(), "efficiency protocol/source differs")
    lab.check(set(builds) == set(VARIANTS), "build variants differ")
    lab.check(builds["original"]["flags"] == builds["rows"]["flags"] and
              builds["original"]["compiler"] == builds["rows"]["compiler"], "unequal build conditions")
    runs = {}
    for item in order():
        run = directory / item["directory"]
        meta = read(run / "metadata.json")
        build = builds[item["variant"]]
        lab.check(meta["variant"] == item["variant"] and meta["efficiency_sources"] == sources() and
                  meta["library_sha256"] == build["sha256"] and meta["build_command"] == build["command"] and
                  meta["flags"] == build["flags"] and meta["compiler"] == build["compiler"],
                  "run/build provenance differs")
        lab.verify(run)
        rows, warmups, stats = (read(run / name) for name in ("raw.json", "warmups.json", "summary.json"))
        audit_records(rows, warmups, meta, stats)
        runs[(item["round"], item["variant"])] = stats
        library = directory / build["library"]
        if library.exists():
            lab.check(lab.digest(library.read_bytes()) == build["sha256"], "retained library differs")
    computed = aggregate(runs)
    lab.check(read(directory / "comparison.json") == computed, "efficiency comparison differs")
    print("Verified 3 paired rounds, 6 fresh-process runs, 1440 formal requests and 360 warmups")
    return computed


def run(directory, compiler, git):
    lab.check(sys.platform in ("linux", "darwin"), "use Linux, WSL2 or macOS for native measurements")
    clean = subprocess.check_output([git, "status", "--porcelain"], cwd=ROOT, text=True)
    lab.check(not clean.strip(), "commit source and measurement plan before collecting")
    commit = subprocess.check_output([git, "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    environment = {"platform": platform.platform(), "python": platform.python_version(),
                   "logical_cpus": os.cpu_count(), "processor": platform.processor(),
                   "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                   "frequency_and_background_load_controlled": False,
                   "clock": {k: getattr(get_clock_info("perf_counter"), k)
                        for k in ("implementation", "monotonic", "adjustable", "resolution")}}
    if Path("/proc/cpuinfo").exists():
        environment["cpu_model"] = next((line.split(":", 1)[1].strip()
                                        for line in Path("/proc/cpuinfo").read_text().splitlines()
                                        if line.startswith("model name")), "unknown")
    save(directory / "index.json", {"source_commit": commit, "clean_checkout_before_run": True,
                                  "git_executable": git,
                                  "started_utc": datetime.now(timezone.utc).isoformat(),
                                  "sources": sources(), "order": order(), "environment": environment})
    identity = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    flags = ["-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror"]
    flags += ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
    builds = {}
    for variant, source in VARIANTS.items():
        name = variant + (".dylib" if sys.platform == "darwin" else ".so")
        command = [compiler, *flags, str(Path(__file__).with_name(source)), "-o", str(directory / name)]
        built = subprocess.run(command, text=True, capture_output=True, timeout=lab.TIMEOUT)
        log = variant + "-build.log"
        (directory / log).write_text(built.stdout + built.stderr, encoding="utf-8")
        built.check_returncode()
        builds[variant] = {"library": name, "log": log, "command": command, "flags": flags,
                           "compiler": identity, "sha256": lab.digest((directory / name).read_bytes())}
    save(directory / "builds.json", builds)
    runs = {}
    for item in order():
        output = directory / item["directory"]
        output.mkdir()
        command = [sys.executable, "-m", "coursework.week04.efficiency", "sample", str(output),
                   "--variant", item["variant"]]
        completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=180)
        (output / "process.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
        completed.check_returncode()
        runs[(item["round"], item["variant"])] = read(output / "summary.json")
        print(f"Completed round {item['round']}: {item['variant']}", flush=True)
    save(directory / "comparison.json", aggregate(runs))
    save(directory / "efficiency-manifest.json", lab.manifest(evidence_files(directory)))
    verify(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify", "sample"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    parser.add_argument("--git", default="git", help="use git.exe for a Windows-created worktree accessed from WSL")
    parser.add_argument("--variant", choices=tuple(VARIANTS))
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.action == "verify":
        verify(directory)
        return
    if args.action == "run":
        directory.mkdir(parents=True, exist_ok=False)
    elif not args.variant:
        parser.error("sample requires --variant")
    try:
        run(directory, args.cxx, args.git) if args.action == "run" else sample(directory, args.variant)
    except Exception as exc:
        save(directory / "failure.json", {"error_type": type(exc).__name__, "message": str(exc),
                                          "sources": sources()})
        raise


if __name__ == "__main__":
    main()
