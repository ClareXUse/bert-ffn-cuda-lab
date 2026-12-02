"""Reproduce the live missing-version failure and verify the corrected request."""

import argparse
import json
from pathlib import Path
import time

import httpx

from .observability import replay


def run(client, version):
    response = client.post("/v1/tasks", json={
        "request_id": version,
        "spec": {
            "question": f"先用 search_docs 工具查询 PyTorch {version} 官方文档。请说明 CUDA Graph 的单次 cudaGraphLaunch 机制。若找不到这个版本，说明证据不足。",
            "docs_version": version,
            "required_sources": ["official_docs"],
            "budget": {"max_tools": 4, "total_seconds": 80},
        },
    })
    task_id = response.raise_for_status().json()["task_id"]
    endpoint = f"/v1/tasks/{task_id}"
    client.post(endpoint + "/resume").raise_for_status()
    deadline = time.monotonic() + 95
    while time.monotonic() < deadline:
        task = client.get(endpoint).raise_for_status().json()
        if task["status"] in {"answered", "insufficient_evidence", "failed", "cancelled"}:
            return {"task_id": task_id, **replay(task["result"])}
        time.sleep(1)
    raise RuntimeError("Live task did not finish within the smoke deadline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [("99.1", "wrong_version"), ("2.7", "answered")]
    with httpx.Client(base_url=args.url, trust_env=False, timeout=10) as client:
        token = client.post("/v1/sessions").raise_for_status().json()["token"]
        client.headers["Authorization"] = "Bearer " + token
        for version, expected in cases:
            result = run(client, version)
            path = args.output / f"replay-{version}.json"
            path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
            if result["outcome"]["failure_category"] != expected:
                raise RuntimeError(f"Unexpected outcome for the targeted version {version}; see the saved replay")


if __name__ == "__main__":
    main()
