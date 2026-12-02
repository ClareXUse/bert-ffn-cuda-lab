"""Recompute published profiler summaries from locally preserved Chrome traces."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from scripts.profile_utils import kernel_summary
from scripts.round2_analysis import trace_gaps

from .assemble_development import write_json
from .evidence import inside


def audit(published, raw_root):
    published, raw_root = published.resolve(), raw_root.resolve()
    manifest_bytes = (published / "trace-manifest.json").read_bytes()
    inputs = json.loads(manifest_bytes)
    results = []
    for record in inputs:
        relative = Path(record["file"])
        raw = inside(raw_root, record["file"]).read_bytes()
        digest = sha256(raw).hexdigest()
        if digest != record["sha256"] or len(raw) != record["bytes"]:
            raise ValueError(f"Raw trace digest or size mismatch for {relative.parent.name}")
        run = inside(published, relative.parent.as_posix())
        metadata = json.loads((run / "metadata.json").read_bytes())
        if digest != metadata["trace_sha256"]:
            raise ValueError(f"Metadata trace digest mismatch for {relative.parent.name}")
        summary = {}
        trace = json.loads(raw)
        artifacts = {}
        for filename, computed, fields in (
            ("gaps.json", trace_gaps(trace), ("kernel_events", "kernel_union_us", "gaps_within_kernel_span_us")),
            ("kernels.json", kernel_summary(trace), ("total_kernel_us",)),
        ):
            stored = (run / filename).read_bytes()
            values = json.loads(stored)
            for field in fields:
                if not math.isclose(values[field], computed[field], rel_tol=0, abs_tol=1e-9):
                    raise ValueError(f"{field} differs from the published trace summary")
                summary[field] = computed[field]
            artifacts[filename] = sha256(stored).hexdigest()
        if summary["kernel_events"] != record["kernel_events"]:
            raise ValueError(f"Kernel event count differs for {relative.parent.name}")
        results.append({"run": relative.parent.name, "trace_sha256": digest, "bytes": len(raw),
                        "summary_sha256": artifacts, "recomputed": summary})
    if not results:
        raise ValueError("The trace manifest is empty")
    return {"trace_manifest_sha256": sha256(manifest_bytes).hexdigest(), "traces": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("published", "raw-root", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.published, args.raw_root)
    write_json(args.output, result)
    print(f"Recomputed {len(result['traces'])} registered profiler traces.")


if __name__ == "__main__":
    main()
