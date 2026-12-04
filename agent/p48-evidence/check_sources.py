"""Verify historical candidates for a separate evidence pool."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.evidence import from_csv

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, required=True, help="Prepared release evidence folder")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
source_revision = "7519faf8274efa2cffc05b83cda9520a4c2d34b4"
registry = args.root / "evidence.sqlite"
with sqlite3.connect(registry.resolve().as_uri()+"?mode=ro",uri=True) as connection:
    registered = [json.loads(row[0]) for row in connection.execute("SELECT payload FROM artifacts")]
registered_paths = {row["file"] for row in registered}
registered_measurements = {row["sha256"] for row in registered if row["file"].split("/")[-1] in {"raw.csv", "gaps.json","kernels.json"}}

candidates = {
    "reports/home-3090-windows-20261201": "Native Windows RTX 3090 timing baseline with CPU-only profiler diagnostic.",
    "reports/home-3090-wsl-20261201": "WSL RTX 3090 baseline with separately captured CPU/CUDA profiler evidence.",
    "reports/round02/4070-validation": "RTX 4070 Laptop diagnostic under recorded background load.",
}
results = {}
for directory, purpose in candidates.items():
    path = Path(directory)
    manifest_path = f"{directory}/artifact-manifest.json"
    manifest = subprocess.check_output(["git","show",f"{source_revision}:{manifest_path}"])
    rows = json.loads(manifest)
    raw_files = {row["file"]:subprocess.check_output(["git","show",f"{source_revision}:{directory}/{row['file']}"]) for row in rows}
    errors = [row["file"] for row in rows if (len(raw_files[row["file"]]),sha256(raw_files[row["file"]]).hexdigest())
              != (row["bytes"],row["sha256"])]
    assert not errors
    measured = [row for row in rows if row["file"].split("/")[-1] in {"raw.csv","gaps.json","kernels.json"}]
    summaries = []
    if directory.endswith("4070-validation"):
        for file, raw in raw_files.items():
            if file.endswith("/raw.csv") and raw.startswith(b"trial,gpu_ms,wall_ms"):
                summary = from_csv(raw, 100)
                assert summary == json.loads(raw_files[file.removesuffix("raw.csv")+"summary.json"])
                summaries.append(summary)
        assert len(summaries) == 18
    native = []
    if (path/"fp16").is_dir():
        native = [json.loads(subprocess.check_output([sys.executable,"scripts/validate_run.py",str(path/name)]))
                  for name in ("fp16","fp32")]
        assert all(row["samples"] == 1200 and row["status"] == "passed" for row in native)
    results[directory] = {
        "scope":purpose,"release_commit":source_revision,"manifest_sha256":sha256(manifest).hexdigest(),
        "artifacts":len(rows),"hashes_verified":len(rows),
        "matching_registered_artifact_paths":sum(f"{directory}/{row['file']}" in registered_paths for row in rows),
        "candidate_raw_or_trace_summary_files":len(measured),
        "matching_registered_measurement_hashes":sum(row["sha256"] in registered_measurements for row in measured),
        "validated_native_baseline_runs":native,
        "round02_timing_processes_recomputed":len(summaries),
        "round02_raw_timing_samples":sum(row["samples"] for row in summaries),
    }
with args.output.open("x", encoding="utf-8", newline="\n") as file:
    json.dump(results,file,ensure_ascii=False,indent=2)
    file.write("\n")
print({name:(data["hashes_verified"],data["matching_registered_artifact_paths"],data["matching_registered_measurement_hashes"],
             sum(row["samples"] for row in data["validated_native_baseline_runs"]),data["round02_raw_timing_samples"])
       for name,data in results.items()})
