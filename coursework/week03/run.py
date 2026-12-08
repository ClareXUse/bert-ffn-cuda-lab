"""Build or replay the mentor Week 3 graph and numerical results."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from .graph_pass import fuse_graph
from .precision import THRESHOLD, decode, encode, precision_rows

ROOT = Path(__file__).resolve().parents[1]
GRAPHS = ROOT / "输入/图样例.json"
SHAPES = ROOT / "输入/形状.csv"
BOUNDARIES = ROOT / "核对基准/边界.csv"
SOURCES = (GRAPHS, SHAPES, BOUNDARIES, ROOT / "briefs/实验工作说明.pdf", ROOT / "briefs/项目介绍(1).pdf")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_data(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def check_boundaries(receipts):
    fusions = {graph["id"]: graph["fusions"] for graph in receipts}
    checked = []
    for row in csv_rows(BOUNDARIES):
        kind, operand, expected = row["kind"], row["input"], row["expected"]
        if kind == "graph_fusions":
            actual = fusions[operand]
        elif kind == "e4m3fn_byte_hex":
            actual = decode(int(operand, 16))
        elif kind in {"fp8_round_even", "fp8_saturate"}:
            actual = decode(encode(float(operand)))
        else:
            continue  # The input file also contains a week-four shard fixture.
        passed = math.isnan(actual) if expected == "NaN" else actual == float(expected)
        if not passed:
            raise ValueError(f"boundary failed: {row}, actual {actual}")
        checked.append({**row, "actual": "NaN" if math.isnan(actual) else actual})
    return checked


def produce():
    source = json.loads(GRAPHS.read_bytes())
    ids = [graph["id"] for graph in source]
    if len(set(ids)) != len(ids):
        raise ValueError("graph ids must be unique")
    graphs, decisions = zip(*(fuse_graph(graph) for graph in source))
    rows = [result for shape in csv_rows(SHAPES)
            for result in precision_rows(shape["case"], int(shape["tokens"]), int(shape["hidden"]))]
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return {
        "graphs.json": json_data(graphs),
        "fusion-audit.json": json_data(decisions),
        "precision.csv": table.getvalue().encode("utf-8"),
        "boundary-checks.json": json_data(check_boundaries(decisions)),
        "protocol.json": json_data({
            "sources": {str(path.relative_to(ROOT).as_posix()): digest(path.read_bytes()) for path in SOURCES},
            "inputs": {"x": "((i % 97) - 48) / 32", "bias": "((j % 13) - 6) / 16"},
            "arithmetic": "Python binary64 after optional transformation of x; bias unchanged",
            "fp8": {"format": "E4M3FN", "scale": 1, "round": "nearest_even", "overflow": "saturate"},
            "zero_rule": {"operator": "abs(x) <", "threshold": THRESHOLD, "combined_after_decode": True},
            "denominator": "all output elements of each shape",
        }),
    }


def manifest(artifacts):
    return {name: {"bytes": len(data), "sha256": digest(data)} for name, data in sorted(artifacts.items())}


def verify(directory):
    expected = produce()
    sealed = json.loads((directory / "artifact-manifest.json").read_bytes())
    if sealed != manifest(expected) or {path.name for path in directory.iterdir()} != {
        *expected, "artifact-manifest.json",
    }:
        raise ValueError("artifact manifest or artifact set differs from the recomputed results")
    for name, data in expected.items():
        if (directory / name).read_bytes() != data:
            raise ValueError(f"recomputed data differs: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        artifacts = produce()
        args.directory.mkdir(parents=True)
        for name, data in artifacts.items():
            (args.directory / name).write_bytes(data)
        (args.directory / "artifact-manifest.json").write_bytes(json_data(manifest(artifacts)))
    else:
        verify(args.directory)
        print("Week 3 artifact hashes, graph decisions, boundary fixtures and numerical statistics verified.")


if __name__ == "__main__":
    main()
