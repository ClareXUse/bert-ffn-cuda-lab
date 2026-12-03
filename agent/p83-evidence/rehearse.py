"""Exercise segmented telemetry and request summaries through the normal HTTP entry point."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
import socket
import subprocess
import sys
from statistics import median
from tempfile import TemporaryDirectory

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.model_outage_probe import service
from agent.release_preflight import REPO
from agent.span_files import segment_paths
from deploy.compose_recovery_smoke import RUN


SEGMENT_BYTES = 2048
RETAINED = 3


def burst(client):
    for _ in range(40):
        assert client.get("/health").status_code == 200
        assert client.get("/v1/tasks/private-missing-task").status_code == 401


def snapshot(base, private):
    paths = segment_paths(base)
    assert len(paths) == RETAINED and int(paths[0].name.rsplit("-", 1)[1]) > 1
    payloads = [path.read_bytes() for path in paths]
    assert all(raw.endswith(b"\n") and len(raw) <= SEGMENT_BYTES for raw in payloads)
    assert all(value.encode() not in raw for raw in payloads for value in private)
    rows = [json.loads(line) for raw in payloads for line in raw.splitlines()]
    requests = [row for row in rows if row["name"] == "service.request"]
    assert len({row["span_id"] for row in rows}) == len(rows)
    expected_statuses = dict(Counter(str(row["attributes"]["http_status"]) for row in requests))
    expected_duration = sorted(row["duration_ms"] for row in requests if row["attributes"]["route"] == "/health")
    raw = subprocess.check_output([sys.executable, "-m", "agent.request_health", "--spans", str(base), "--segments"],
                                  cwd=REPO, timeout=15)
    summary = json.loads(raw)
    assert summary["request_spans"] == len(requests) and summary["http_statuses"] == expected_statuses
    assert summary["failure_codes"]["unauthorized"] == expected_statuses["401"]
    assert summary["routes"]["/health"]["request_duration"] == {
        "count": len(expected_duration), "p50_ms": round(median(expected_duration), 3),
        "p95_ms": round(expected_duration[ceil(.95 * len(expected_duration)) - 1], 3),
    }
    assert summary["invalid_rows"] == summary["segments_missing_during_read"] == 0
    assert not summary["incomplete_tail"] and summary["segments_read"] == RETAINED
    return {"segment_bytes": [len(blob) for blob in payloads], "recorded_request_count": len(requests),
            "http_statuses": expected_statuses, "last_segment": int(paths[-1].name.rsplit("-", 1)[1])}


def run(evidence, directory):
    base = directory / "spans.jsonl"
    legacy = b'{"name":"legacy"}\n'
    base.write_bytes(legacy)
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    options = ("--telemetry-file", str(base), "--telemetry-segment-bytes", str(SEGMENT_BYTES),
               "--telemetry-retained-segments", str(RETAINED))
    db, corpus = evidence / "evidence.sqlite", evidence / "corpus.sqlite"
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
        with service(REPO, directory, client, port, None, 0, evidence, db, corpus, options=options):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            auth = {"Authorization": f"Bearer {token}"}
            task = client.post("/v1/tasks", headers=auth, json={"request_id":"segmented-test",
                               "spec":{"question":"private fixture question"}}).raise_for_status().json()
            trace = client.post("/v1/tools/summarize_trace", headers=auth, json={"run_id":RUN}).raise_for_status().json()
            assert trace["status"] == "ok" and trace["data"]["kernel_events"] == 639
            path = f"/v1/tasks/{task['task_id']}"
            saved_task = client.get(path, headers=auth).raise_for_status().json()
            burst(client)
            private = [token, task["task_id"], "private fixture question", "private-missing-task"]
            first = snapshot(base, private)
        with service(REPO, directory, client, port, None, 0, evidence, db, corpus, options=options):
            assert client.get(path, headers=auth).raise_for_status().json() == saved_task
            trace_again = client.post("/v1/tools/summarize_trace", headers=auth, json={"run_id":RUN}).raise_for_status().json()
            assert trace_again == trace
            burst(client)
            second = snapshot(base, private)
    assert second["last_segment"] > first["last_segment"]
    assert base.read_bytes() == legacy
    return {"segment_limit_bytes":SEGMENT_BYTES, "maximum_segments":RETAINED, "burst_requests_per_process":80,
            "first_process":first, "after_restart":second, "raw_summary_reconciled":True,
            "private_payloads_absent":True, "task_and_tool_reply_preserved":True, "legacy_file_preserved":True,
            "trace_kernel_events":639, "model_generations":0, "new_gpu_samples":0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-segments-") as folder:
        result = run(args.root.resolve(strict=True), Path(folder))
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
