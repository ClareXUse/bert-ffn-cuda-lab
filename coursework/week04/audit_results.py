"""Independent, task-specific arithmetic audit; no measurement-code imports."""
import hashlib
import json
from pathlib import Path
import struct


SHAPES = {"decode": (1, 768), "prefill": (64, 768), "long": (256, 1024), "tail": (7, 769)}
PATHS = ("serial", "two_process", "transport")


def reference_buffers(tokens, hidden, byteorder):
    """Task formulas, evaluated with exact integer numerators in units of 1/32."""
    if byteorder not in ("little", "big"):
        raise ValueError("unsupported byte order")
    prefix = "<" if byteorder == "little" else ">"
    x = [i % 97 - 48 for i in range(tokens * hidden)]
    b = [2 * (j % 13 - 6) for j in range(hidden)]
    y = [max(0, value + b[i % hidden]) for i, value in enumerate(x)]
    # All numerators are small integers, so /32 is exactly representable in FP32.
    return tuple(struct.pack(prefix + str(len(v)) + "f", *(n / 32 for n in v)) for v in (x, b, y))


def audit_records(rows, warmups, meta, stats):
    expected_hashes = {}
    for case, (tokens, hidden) in SHAPES.items():
        x, _, y = reference_buffers(tokens, hidden, meta["byteorder"])
        expected_hashes[case] = tuple(hashlib.sha256(v).hexdigest() for v in (x, y))
    for records, trials in ((rows, range(20)), (warmups, range(-5, 0))):
        expected = {(c, p, t) for c in SHAPES for p in PATHS for t in trials}
        seen = set()
        for row in records:
            key = (row["case"], row["path"], row["trial"])
            if key not in expected or key in seen:
                raise ValueError("independent audit: unexpected or duplicate request")
            seen.add(key)
            case, path, _ = key
            if (row["tokens"], row["hidden"]) != SHAPES[case]:
                raise ValueError("independent audit: task shape differs")
            expected_hash = expected_hashes[case][0 if path == "transport" else 1]
            if row["output_sha256"] != expected_hash:
                raise ValueError("independent audit: task-formula output differs")
        if seen != expected:
            raise ValueError("independent audit: missing requests")
    if set(stats) != set(SHAPES):
        raise ValueError("independent audit: summary cases differ")
    for case in SHAPES:
        if set(stats[case]) != set(PATHS):
            raise ValueError("independent audit: summary paths differ")
        for path in PATHS:
            readings = [r for r in rows if (r["case"], r["path"]) == (case, path)]
            walls = sorted(r["wall_ns"] for r in readings)
            local = sorted(max(w["kernel_ns"] for w in r["workers"]) for r in readings)
            # Exactly 20 samples: nearest-rank P50 is 10th, P95 is 19th.
            wanted = {"samples": 20, "wall_p50_ns": walls[9], "wall_p95_ns": walls[18],
                      "max_shard_kernel_p50_ns": None if path == "transport" else local[9],
                      "both_workers_observed": sum(len({w["pid"] for w in r["workers"]}) == 2
                                                   for r in readings)}
            if stats[case][path] != wanted:
                raise ValueError("independent audit: nearest-rank statistics differ")


def audit_directory(directory):
    data = [json.loads((directory / name).read_bytes())
            for name in ("raw.json", "warmups.json", "metadata.json", "summary.json")]
    audit_records(*data)
    print("Independent task-formula and rank audit passed: 240 formal requests, 60 warmups, 12 summary rows")


if __name__ == "__main__":
    audit_directory(Path(__file__).resolve().parents[2] / "reports/week04/protocol2-20261218/data")
