"""Rehearse the raw-trace audit and check the published compact receipts."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.trace_window_audit import FORMAT, inspect_events
from scripts.analyze_ffn_trace import analyze


WSL_MANIFEST = Path("reports/home-3090-wsl-20261201/profile/trace-manifest.json")
WINDOWS_MANIFEST = Path("reports/home-3090-windows-20261201/profile-native-failed/trace-manifest.json")
RELEASES = (
    ("wsl_encoder", Path("home-3090-wsl-20261201/profile"), "encoder-float32-b1-s128.trace.json", "bert_encoder"),
    ("wsl_ffn", Path("home-3090-wsl-20261201/profile"), "ffn-float32-b1-s128.trace.json", "bert_ffn"),
    ("windows_failed_ffn", Path("home-3090-20261201/profile-native"), "ffn-float32-b1-s128.trace.json", "bert_ffn"),
)


def manifests():
    wsl = {row["file"]: row for row in json.loads((REPO / WSL_MANIFEST).read_bytes())}
    windows = json.loads((REPO / WINDOWS_MANIFEST).read_bytes())
    return {"wsl_encoder": wsl["encoder-float32-b1-s128.trace.json"],
            "wsl_ffn": wsl["ffn-float32-b1-s128.trace.json"], "windows_failed_ffn": windows}


def collect(raw_root, records):
    results = {}
    with TemporaryDirectory(prefix="profiler-raw-window-") as folder:
        for key, prefix, filename, annotation in RELEASES:
            source = raw_root / prefix / filename
            target = Path(folder) / f"{key}.json"
            subprocess.run([sys.executable, "-m", "agent.trace_window_audit", "--trace", str(source),
                            "--output", str(target), "--range", annotation, "--expected-sha256",
                            records[key]["sha256"]], cwd=REPO, check=True, timeout=60)
            results[key] = json.loads(target.read_bytes())
            if key == "wsl_encoder":
                raw = source.read_bytes()
                assert sha256(raw).hexdigest() == results[key]["trace_sha256"]
                original = analyze(json.loads(raw))
                document = json.loads(raw, parse_float=Decimal)
                layers = []
                for previous in original["layers"]:
                    rank = previous["layer"]
                    current = inspect_events(document, f"bert.layer.{rank}.ffn")["host_range"]
                    assert current["linked_kernels"] == previous["kernel_count"]
                    layers.append({"layer": rank, **current})
                results[key]["layer_checks"] = layers
    return {"traces": results, "windows_publication_status": records["windows_failed_ffn"]["status"],
            "raw_gpu_samples_added": 0}


def verify_receipts(report, records):
    results = report["traces"]
    assert set(results) == {key for key, *_ in RELEASES}
    assert report["windows_publication_status"] == records["windows_failed_ffn"]["status"]
    assert report["raw_gpu_samples_added"] == 0
    for key, _, filename, annotation in RELEASES:
        witness, registered = results[key], records[key]
        assert registered["file"] == filename and witness["host_range"]["name"] == annotation
        assert witness["format"] == FORMAT and witness["units"] == "microseconds"
        assert witness["trace_bytes"] == registered["bytes"]
        assert witness["input_sha256"] == witness["trace_sha256"] == registered["sha256"]
        assert witness["recorded_events"]["cpu_ops"] == registered["cpu_op_events"]
        expected = registered["cuda_kernel_events"]
        assert witness["recorded_events"]["kernels"] == expected
        assert witness["kernel_linkage"]["linked"] == expected
        assert witness["host_range"]["linked_kernels"] == expected
        assert witness["capture_window"]["status"] == "observed"
        assert witness["capture_window"]["kernels_ending_at_or_before_start"] == 0
        assert witness["capture_window"]["kernel_intervals_crossing_end"] == 0
        assert witness["capture_window"]["kernels_starting_at_or_after_end"] == 0
        window = witness["capture_window"]["kernel_window"]
        if expected:
            assert 0 <= window["first_start_from_capture_start_us"] < window["last_end_from_capture_start_us"]
            assert window["last_end_from_capture_start_us"] <= witness["capture_window"]["duration_us"]
        else:
            assert window is None
    encoder = results["wsl_encoder"]["host_range"]
    ffn = results["wsl_ffn"]["host_range"]
    assert (encoder["linked_kernel_intervals_overlapping_host_range"],
            encoder["linked_kernels_starting_at_or_after_host_range_end"]) == (585, 54)
    assert (ffn["linked_kernel_intervals_overlapping_host_range"],
            ffn["linked_kernels_starting_at_or_after_host_range_end"]) == (0, 15)
    layers = results["wsl_encoder"]["layer_checks"]
    assert [row["layer"] for row in layers] == list(range(12))
    for layer in layers:
        assert layer["instances"] == 3 and layer["linked_kernels"] == 15
        assert layer["linked_kernels_starting_at_or_after_host_range_end"] == 15


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-root", type=Path, help="The local results directory holding the registered raw traces")
    source.add_argument("--check", type=Path, help="Check saved receipts against the published manifests")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = manifests()
    report = (collect(args.raw_root.resolve(strict=True), records) if args.raw_root
              else json.loads(args.check.read_bytes()))
    verify_receipts(report, records)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
