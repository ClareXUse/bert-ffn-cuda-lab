"""Read-only verification of Week 4's files, separate protocols and current report."""
import hashlib
import json
from pathlib import Path

from .lab import SHAPES, csv_rows, verify
from .audit_results import audit_directory
from .efficiency import verify as verify_efficiency
from .efficiency_report import verify_report


def latency_table(stats):
    lines = ["|形状|串行 wall P50 / P95 (µs)|双进程 wall P50 / P95 (µs)|纯传输 wall P50 / P95 (µs)|串行 / 最慢片局部算子 P50 (µs)|",
             "|---|---:|---:|---:|---:|"]
    for shape in csv_rows(SHAPES):
        case = shape["case"]
        values = stats[case]
        times = [f"{values[p]['wall_p50_ns']/1000:.3f} / {values[p]['wall_p95_ns']/1000:.3f}"
                 for p in ("serial", "two_process", "transport")]
        local = [values[p]["max_shard_kernel_p50_ns"] / 1000 for p in ("serial", "two_process")]
        lines.append(f"|{case} {shape['tokens']}×{shape['hidden']}|" + "|".join(times) +
                     f"|{local[0]:.3f} / {local[1]:.3f}|")
    return "\n".join(lines)


def main():
    root = Path(__file__).resolve().parents[2]
    report = root / "reports/week04"
    manifest = json.loads((report / "delivery-manifest.json").read_bytes())
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("manifest path escapes repository")
        data = path.read_bytes()
        actual = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        if actual != expected:
            raise ValueError("delivery file differs: " + name)
    verify(report / "data")
    verify(report / "validation-20261218/data")
    current = report / "protocol2-20261218/data"
    verify(current)
    audit_directory(current)
    rows = json.loads((current / "raw.json").read_bytes())
    warmups = json.loads((current / "warmups.json").read_bytes())
    meta = json.loads((current / "metadata.json").read_bytes())
    recorded = json.loads((current.parent / "verification.json").read_bytes())
    actual = {"formal_requests": len(rows), "warmup_requests": len(warmups),
              "formal_shard_receipts": sum(len(x["workers"]) for x in rows),
              "warmup_shard_receipts": sum(len(x["workers"]) for x in warmups),
              "startup_library_receipts": len(meta["startup_receipts"]),
              "local_library_sha256": meta["library_sha256"],
              "formal_and_warmup_outputs_match": all(x["output_matches_reference"] for x in rows + warmups)}
    if any(recorded[k] != v for k, v in actual.items()):
        raise ValueError("verification summary differs from raw evidence")
    stats = json.loads((current / "summary.json").read_bytes())
    text = (report / "ACCEPTANCE.md").read_text(encoding="utf-8")
    table = text.split("<!-- latency-table-start -->\n", 1)[1].split("\n<!-- latency-table-end -->", 1)[0]
    if table != latency_table(stats):
        raise ValueError("current report latency table differs from recomputed statistics")
    efficiency = report / "efficiency-20261219/data"
    verify_efficiency(efficiency)
    verify_report(efficiency, report / "EFFICIENCY.md")
    print(f"Verified {len(manifest['files'])} delivery files and current report table; protocols remain separate")


if __name__ == "__main__":
    main()
