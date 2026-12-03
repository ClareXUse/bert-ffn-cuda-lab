"""Compare both snapshot readers on one prepared evidence directory."""

import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.snapshot_artifacts import DIR_FD_SUPPORTED
from agent.tasks import source_snapshot


def measure(root, pairs):
    paths = root, root / "evidence.sqlite", root / "corpus.sqlite"
    results = {"paired_strict": [], "portable": {}}
    strict_digests = set()
    for pair in range(pairs):
        order = ("pathname", "default") if pair % 2 == 0 else ("default", "pathname")
        record = {"order": order, "elapsed_ms": {}}
        for mode in order:
            with patch("agent.snapshot_artifacts.DIR_FD_SUPPORTED", mode == "default" and DIR_FD_SUPPORTED):
                start = perf_counter_ns()
                strict_digests.add(source_snapshot(*paths))
                record["elapsed_ms"][mode] = (perf_counter_ns() - start) / 1_000_000
        results["paired_strict"].append(record)
    for mode in ("pathname", "default"):
        with patch("agent.snapshot_artifacts.DIR_FD_SUPPORTED", mode == "default" and DIR_FD_SUPPORTED):
            results["portable"][mode] = source_snapshot(*paths, portable=True)
    if len(strict_digests) != 1 or len(set(results["portable"].values())) != 1:
        raise ValueError("The readers produced different snapshot fingerprints")
    results["strict_snapshot"] = strict_digests.pop()
    results["anchored_reader_available"] = DIR_FD_SUPPORTED
    results["platform"] = platform.system()
    results["python"] = platform.python_version()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    data = measure(args.root.resolve(strict=True), args.pairs)
    write_json(args.output, data)
    print(json.dumps(data))


if __name__ == "__main__":
    main()
