"""Recompute round and clock requests from native baseline CSVs over HTTP/SSE."""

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
from .demo import make_request
from .evaluation_snapshot import encode
from .evidence import NATIVE_WINDOWS, NATIVE_WSL, EvidenceCatalog, EvidenceRequest
from .model_outage_probe import service
from .observability import replay
from .ollama_local import Ollama


GPU = "gpu_event"
WALL = "synchronized_wall"
WIN = f"{NATIVE_WINDOWS}/012-encoder-b1-s128-fp32-eager-w10-p0"
WSL = f"{NATIVE_WSL}/012-encoder-b1-s128-fp32-eager-w10-p0"
CASES = (
    ("win-mixed", "Windows encoder B1/S128 FP32: round 0 GPU Event P50 and round 1 synchronized wall P95.",
     WIN, ((0, GPU, "p50"), (1, WALL, "p95"))),
    ("wsl-mixed-zh", "WSL encoder B1/S128 FP32：第 1 轮 GPU Event P95、第 2 轮同步墙钟 P50。",
     WSL, ((0, GPU, "p95"), (1, WALL, "p50"))),
    ("wsl-shared-clock", f"Report GPU Event P50 for round 0 and P95 for round 1 for {WSL}.",
     WSL, ((0, GPU, "p50"), (1, GPU, "p95"))),
    ("win-shared-clock", "Windows encoder B1/S128 FP32: synchronized wall P50 for round 0 and P95 for round 1.",
     WIN, ((0, WALL, "p50"), (1, WALL, "p95"))),
    ("win-shared-rounds", "Windows encoder B1/S128 FP32: for round 0 and round 1, report GPU Event P95.",
     WIN, ((0, GPU, "p95"), (1, GPU, "p95"))),
    ("win-single-round", "Windows encoder B1/S128 FP32，第 2 轮同步墙钟 P95？", WIN, ((1, WALL, "p95"),)),
    ("wsl-one-round-two-clocks", "WSL encoder B1/S128 FP32: round 0 GPU Event P95 and synchronized wall P95.",
     WSL, ((0, GPU, "p95"), (0, WALL, "p95"))),
    ("win-wrong-platform", f"For WSL, report round 0 GPU Event P50 for run {WIN}.", WIN, ()),
    ("wsl-wrong-platform", f"Windows encoder baseline: show round 1 synchronized wall P95 for run {WSL}.", WSL, ()),
    ("wsl-unavailable-p99", "WSL encoder B1/S128 FP32: report GPU Event P99.", WSL, ()),
)


def recompute(root, catalog, run_id, expected):
    info = catalog.get_evidence(EvidenceRequest(evidence_id=f"{run_id}/raw.csv"))["source"]
    raw = (root / info["file"]).read_bytes()
    if sha256(raw).hexdigest() != info["sha256"]:
        raise ValueError("Native timing source changed while reading the raw CSV")
    rows = [row for row in csv.DictReader(raw.decode("utf-8-sig").splitlines())
            if (row["scope"], row["dtype"], row["batch"], row["sequence"]) == ("encoder", "float32", "1", "128")]
    numbers = {}
    for round_, basis, percentile in expected:
        column = "gpu_ms" if basis == GPU else "wall_ms"
        samples = sorted(float(row[column]) for row in rows if int(row["round"]) == round_)
        if len(samples) != 50:
            raise ValueError("Expected 50 raw samples in each requested round")
        numbers[(round_, basis, percentile)] = samples[ceil(len(samples) * int(percentile[1:]) / 100) - 1]
    return numbers


def exercise(client, root):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    client.headers["Authorization"] = "Bearer " + token
    catalog = EvidenceCatalog(root, root / "evidence.sqlite")
    direct = {run: client.post("/v1/tools/get_run_config", json={"run_id": run}).raise_for_status().json()
              for run in (WIN, WSL)}
    cases = {}
    for name, question, run_id, expected in CASES:
        numbers = recompute(root, catalog, run_id, expected)
        _, result, events = make_request(client, name, {"question": question, "required_sources": ["experiment"]})
        answer = result["answer"]
        replay(result, require_references=True)
        groups = [(claim["claim"].get("run_id"), row) for claim in answer["claims"]
                  for row in claim.get("native_metrics", ())]
        actual = {(row["round"], row["basis"], row["percentile"]): row["value"] for _, row in groups}
        status = "answered" if expected else "insufficient_evidence"
        sources = {(row["source_id"], row["sha256"]) for row in direct[run_id]["sources"]} if expected else set()
        refs = {(row["source_id"], row["sha256"]) for row in answer["references"]}
        passed = (result["stop_reason"] == answer["status"] == status and actual == numbers and refs == sources
                  and len(groups) == len(numbers) and all(run == run_id and row["unit"] == "ms" for run, row in groups))
        tools = [step["result"] for step in result["trace"] if step["event"] == "tool" and step["name"] == "get_run_config"]
        if tools != [direct[run_id]] or events[0]["kind"] != "created" or events[-1]["kind"] != "finished":
            raise ValueError(f"Expected the registered run receipt and complete SSE events for {name}")
        cases[name] = {"passed": passed, "expected_run": run_id, "expected_metrics": expected,
                       "reported_metrics": sorted(actual), "status": result["stop_reason"],
                       "model_calls": sum(step["event"] in {"model", "model_error"} for step in result["trace"]),
                       "result": result, "events": events}
        print(name, cases[name]["status"], passed, flush=True)
    return {"receipt_hashes": {key: sha256(encode(row)).hexdigest() for key, row in direct.items()}, "cases": cases,
            "passed": sum(row["passed"] for row in cases.values()), "total": len(cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--with-model", action="store_true", help="Allow the pinned local Ollama model")
    parser.add_argument("--observe", action="store_true", help="Allow mismatches while observing a baseline")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    root = args.root.resolve(strict=True)
    model = Ollama(output_tokens=850).describe() if args.with_model else None
    with TemporaryDirectory(prefix="profiler-native-timing-", ignore_cleanup_errors=True) as folder, socket.socket() as blocked:
        temp = Path(folder)
        blocked.bind(("127.0.0.1", 0))
        flag = temp / "offline-model"
        if not args.with_model:
            flag.touch()
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=40, trust_env=False) as client, service(
            args.workdir, temp, client, port, flag, blocked.getsockname()[1], root, root / "evidence.sqlite", root / "corpus.sqlite"
        ):
            result = exercise(client, root)
    if model is not None and Ollama(output_tokens=850).describe() != model:
        raise ValueError("The model environment changed during the native timing comparison")
    write_json(args.output, {"model": model, **result})
    print(json.dumps({key: result[key] for key in ("passed", "total")}))
    return 0 if args.observe or (result["passed"] == result["total"] and all(
        not case["model_calls"] for case in result["cases"].values())) else 2


if __name__ == "__main__":
    raise SystemExit(main())
