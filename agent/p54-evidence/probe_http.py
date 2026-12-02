"""Check unavailable timing metrics through the running HTTP task API."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.comparison_refusals import CODE
from agent.observability import replay
from agent.service_smoke import read_events


CASES = {"gpu-p99": ("GPU Event P99", "gpu_event", "p99"),
         "request-p95": ("end-to-end request P95", "request_latency", "p95")}


def probe(root, work):
    work.mkdir()
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    command = [sys.executable, "-m", "agent.service", "--port", str(port), "--store", str(work / "tasks.db"),
               "--root", str(root), "--db", str(root / "evidence.sqlite"), "--corpus", str(root / "corpus.sqlite")]
    results = {}
    with (work / "http.log").open("wb") as log, httpx.Client(
            base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
        service = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline and service.poll() is None:
                try:
                    if client.get("/health").is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(.2)
            else:
                raise RuntimeError("Service did not start")
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = "Bearer " + token
            for name, (metric, basis, percentile) in CASES.items():
                question = (f"For cohort 3090-p00-20261202-02, compare {metric} "
                            "for encoder B1/S128 FP16 eager and Graph at warmup 100.")
                payload = {"request_id": name, "spec": {"question": question, "required_sources": ["experiment"]}}
                task = client.post("/v1/tasks", json=payload).raise_for_status().json()["task_id"]
                endpoint = f"/v1/tasks/{task}"
                client.post(endpoint + "/resume").raise_for_status()
                cursor, terminal = 0, None
                deadline = time.monotonic() + 30
                while terminal is None and time.monotonic() < deadline:
                    for event in read_events(client, task, cursor, wait_seconds=.6):
                        cursor = event["id"]
                        if event["kind"] == "finished":
                            terminal = event["kind"]
                final = client.get(endpoint).raise_for_status().json()
                result = final["result"]
                checks = replay(result, require_references=True)["metrics"]
                proof = result["answer"]["refusal_evidence"]
                if (final["status"] != "insufficient_evidence" or terminal != "finished"
                    or (checks["model_calls"], checks["tool_calls"]) != (0, 2)
                    or (proof["code"], proof["requested_basis"], proof["requested_percentile"]) != (CODE,basis,percentile)):
                    raise ValueError("The HTTP task did not return the expected comparison evidence")
                write_json(work / f"{name}.json", result)
                results[name] = {"terminal": terminal, "status": final["status"], "model_calls": checks["model_calls"],
                                 "tool_calls": checks["tool_calls"], "answer": result["answer"]}
        finally:
            service.terminate()
            try:
                service.wait(timeout=8)
            except subprocess.TimeoutExpired:
                service.kill()
                service.wait(timeout=8)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "workdir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = probe(args.root, args.workdir)
    write_json(args.output, report)
    print(json.dumps({name: report[name]["status"] for name in report}))


if __name__ == "__main__":
    main()
