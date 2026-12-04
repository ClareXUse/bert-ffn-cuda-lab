"""Compare artifact reads and check that edited evidence invalidates result reuse."""

import argparse
from collections import Counter
from contextlib import closing
import json
import math
import os
from pathlib import Path
from runpy import run_path
from shutil import copytree
import sqlite3
from statistics import median
import subprocess
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent import tasks
from agent.assemble_development import write_json
from agent.evidence import EvidenceError, inside
from agent.service_smoke import check, read_events


REPO = Path(__file__).resolve().parents[2]
BASE = "06ee1cf9663fede002d27c3733227e626de0fa1c"


def inventory(root):
    with closing(sqlite3.connect((root / "evidence.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        return Counter(json.loads(row[0])["file"] for row in db.execute("SELECT payload FROM artifacts ORDER BY id"))


def benchmark(root, repeats):
    source = subprocess.check_output(["git", "show", f"{BASE}:agent/tasks.py"], cwd=REPO)
    baseline = {"__file__": tasks.__file__, "__name__": "agent.p58_reference", "__package__": "agent"}
    exec(compile(source, "p57/agent/tasks.py", "exec"), baseline)
    strategies = {"baseline": baseline["source_snapshot"], "deduplicated": tasks.source_snapshot}
    refs = inventory(root)
    paths = {inside(root, name) for name in refs}
    sizes = {path: path.stat().st_size for path in paths}
    original = Path.open

    def observed(strategy, portable):
        opens = Counter()

        def count(path, *args, **kwargs):
            if path in sizes:
                opens[path] += 1
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", count):
            digest = strategy(root, root / "evidence.sqlite", root / "corpus.sqlite", portable=portable)
        return digest, {"artifact_opens": sum(opens.values()),
                        "artifact_bytes": sum(sizes[path] * count for path, count in opens.items())}

    results = {}
    for portable in (False, True):
        name = "portable" if portable else "runtime"
        observations = {key: observed(strategy, portable) for key, strategy in strategies.items()}
        check(observations["baseline"][0] == observations["deduplicated"][0], "digest algorithm compatibility")
        check(observations["baseline"][1]["artifact_opens"] == sum(refs.values())
              and observations["deduplicated"][1]["artifact_opens"] == len(paths), "physical reads reconciled")
        samples = {key: [] for key in strategies}
        for turn in range(repeats):
            order = tuple(strategies) if turn % 2 == 0 else tuple(reversed(strategies))
            for key in order:
                started = time.perf_counter_ns()
                actual = strategies[key](root, root / "evidence.sqlite", root / "corpus.sqlite", portable=portable)
                samples[key].append(round((time.perf_counter_ns() - started) / 1_000_000, 3))
                check(actual == observations[key][0], "repeated snapshot remained identical")
        results[name] = {key: {**observations[key][1], "samples_ms": values, "p50_ms": median(values),
                               "p95_ms": sorted(values)[math.ceil(.95 * len(values)) - 1]}
                         for key, values in samples.items()}
    return {"logical_artifacts": sum(refs.values()), "distinct_paths": len(paths), "paired_repetitions": repeats,
            "equal_digests_for_identical_bytes": True, "modes": results}


def stale_replay(root, work):
    work.mkdir()
    copied = copytree(root, work / "isolated-evidence").resolve()
    shared = next(name for name, count in inventory(copied).items() if count > 1 and name.endswith(".csv"))
    affected = inside(copied, shared)
    helpers = run_path(str(REPO / "agent/p56-evidence/restore_http.py"))
    with helpers["application"](copied, work / "tasks.sqlite", work / "service.log") as http:
        helpers["auth"](http, http.post("/v1/sessions").raise_for_status().json()["token"])
        task = http.post("/v1/tasks", json=helpers["request"]("p58", "GPU Event P99")).raise_for_status().json()["task_id"]
        _, cursor = helpers["finish"](http, task)
        raw, before = affected.read_bytes(), affected.stat()
        affected.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        os.utime(affected, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = affected.stat()
        check((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), "size and mtime were preserved")
        http.post(f"/v1/tasks/{task}/resume").raise_for_status()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            events = read_events(http, task, cursor, wait_seconds=.5)
            if events:
                cursor = events[-1]["id"]
            if any(event["kind"] == "worker_error" and event["detail"]["code"] == "source_changed" for event in events):
                break
            time.sleep(.05)
        else:
            raise ValueError("The service did not reject the stale result")
    try:
        tasks.source_snapshot(copied, copied / "evidence.sqlite", copied / "corpus.sqlite", portable=True)
    except EvidenceError as exc:
        check(exc.code == "integrity_error", "portable verification detected a bad hash")
    else:
        raise ValueError("The modified evidence passed pinned release verification")
    return {"shared_csv_edited_in_isolated_copy": True, "size_and_mtime_preserved": True,
            "http_reuse_rejected_with": "source_changed", "portable_verification_rejected_with": "integrity_error",
            "model_generations": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "workdir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("Use at least two paired repetitions")
    root = args.root.resolve(strict=True)
    result = {"benchmark": benchmark(root, args.repeats), "stale_replay": stale_replay(root, args.workdir)}
    write_json(args.output, result)
    print(json.dumps({name: {strategy: row["p50_ms"] for strategy, row in traces.items()}
                      for name, traces in result["benchmark"]["modes"].items()}))


if __name__ == "__main__":
    main()
