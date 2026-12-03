"""Verify registered laptop evidence through the read-only HTTP tools."""

import argparse
import csv
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

import httpx

from .assemble_development import write_json
from .evaluation_snapshot import encode
from .evidence import NATIVE_LAPTOP, NATIVE_WSL
from .model_outage_probe import service
from .service_smoke import check


ORIGINAL = f"{NATIVE_LAPTOP}/017-encoder-b8-s512-fp32-eager-w10-p0"
RECHECK = f"{NATIVE_LAPTOP}/024-encoder-b8-s512-fp32-eager-w10-p1"
TRACE = f"{NATIVE_LAPTOP}/025-encoder-b1-s128-fp32-profile-w5-p0"
OTHER_TRACE = f"{NATIVE_WSL}/024-encoder-b1-s128-fp32-profile-w10-p0"
OTHER_TIMING = f"{NATIVE_WSL}/017-encoder-b8-s512-fp32-eager-w10-p0"


def sample_round(root, directory, round_number):
    path = root / "reports/4070-local-validation" / directory / "raw.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        return [row for row in csv.DictReader(source)
                if (row["scope"], row["batch"], row["sequence"], int(row["round"])) == ("encoder", "8", "512", round_number)]


def exercise(client, root):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + token
    observed = {}

    def invoke(name, tool, args, *, error=None):
        response = client.post("/v1/tools/" + tool, json=args)
        result = response.json()
        check((response.status_code, (result.get("error") or {}).get("code")) ==
              ((422, error) if error else (200, None)), name + " tool outcome")
        if not error:
            check(result["status"] == "ok", name + " tool result")
        observed[name] = {"http_status": response.status_code, "receipt_sha256": sha256(encode(result)).hexdigest()}
        return result

    def timing(name, run_id, directory, round_numbers):
        result = invoke(name, "get_run_config", {"run_id": run_id})
        data = result["data"]
        check(data["run_id"] == run_id and [row["round"] for row in data["native_timing"]] == list(round_numbers),
              name + " scoped timing rows")
        file = root / "reports/4070-local-validation" / directory / "raw.csv"
        sources = {row["source_id"]: row["sha256"] for row in result["sources"]}
        check(sources[run_id + "/raw.csv"] == sha256(file.read_bytes()).hexdigest(), name + " raw source")
        for row in data["native_timing"]:
            samples = sample_round(root, directory, row["round"])
            check(len(samples) == row["samples"] == 50, name + " sample count")
            for column, prefix in (("gpu_ms", "gpu"), ("wall_ms", "wall")):
                ordered = sorted(float(sample[column]) for sample in samples)
                for percentile in (50, 95):
                    check(ordered[ceil(percentile / 100 * len(ordered)) - 1] == row[f"{prefix}_p{percentile}_ms"],
                          name + " raw percentile agrees")
        return data

    original = timing("original", ORIGINAL, "fp32", (0,))
    recheck = timing("recheck", RECHECK, "timer-recheck", (0, 1))
    rejected = sample_round(root, "fp32", 1)
    check(len(rejected) == 50 and all(float(row["gpu_ms"]) - float(row["wall_ms"]) > .1 for row in rejected)
          and original["excluded_timing_rounds"] == [{"round": 1, "samples": 50, "clock_order_violations": 50}]
          and not recheck.get("excluded_timing_rounds") and original["source_commit"] != recheck["source_commit"],
          "raw clock anomaly is retained as an exclusion")
    observed["original"]["excluded_samples"] = len(rejected)
    invoke("different-device-comparison", "compare_runs", {"baseline_id": ORIGINAL, "treatment_id": OTHER_TIMING},
           error="config_conflict")
    laptop = invoke("laptop-trace", "summarize_trace", {"run_id": TRACE})["data"]
    other = invoke("3090-control-trace", "summarize_trace", {"run_id": OTHER_TRACE})["data"]
    check(laptop["kernel_events"] == other["kernel_events"] == 639 and
          laptop["original_trace_sha256"] != other["original_trace_sha256"] and
          laptop["kernel_duration_sum_us"] != other["kernel_duration_sum_us"], "devices have distinct source traces")
    check(laptop["kernel_union_us"] is None and laptop["gaps_within_kernel_span_us"] is None,
          "interval calculations remain unregistered")
    observed["laptop-trace"]["trace_sha256"] = laptop["original_trace_sha256"]
    observed["laptop-trace"]["kernel_events"] = laptop["kernel_events"]
    return {"cases": observed, "passed": len(observed), "other_device_trace_sha256": other["original_trace_sha256"],
            "new_gpu_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    with TemporaryDirectory(prefix="profiler-laptop-native-", ignore_cleanup_errors=True) as folder, socket.socket() as blocked:
        temp = Path(folder)
        blocked.bind(("127.0.0.1", 0))
        flag = temp / "offline-model"
        flag.touch()
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=40, trust_env=False) as client, service(
            Path.cwd(), temp, client, port, flag, blocked.getsockname()[1], root, root / "evidence.sqlite", root / "corpus.sqlite"
        ):
            result = exercise(client, root)
    write_json(args.output, result)
    print(json.dumps({"passed": result["passed"], "new_gpu_samples": result["new_gpu_samples"]}))


if __name__ == "__main__":
    main()
