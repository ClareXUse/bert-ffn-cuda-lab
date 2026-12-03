"""Measure the Agent deadline against controlled loopback HTTP responses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import ceil
from pathlib import Path
from statistics import median
from threading import Thread, enumerate as threads
from time import perf_counter, sleep
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.ollama_local import Ollama
from agent.runtime import Budget, run


TIMEOUT = 0.080
BUDGET = Budget(total_seconds=TIMEOUT, model_timeout=TIMEOUT, model_retries=0)
REPLY = json.dumps({"message": {"role": "assistant", "content": json.dumps({
    "status": "insufficient_evidence", "answer": "No evidence was requested.", "citations": [],
})}}).encode()
EXPECTED = {"slow-headers": "model_timeout", "slow-body": "model_timeout",
            "no-bytes": "model_timeout", "near-deadline": "insufficient_evidence", "array": "model_response_invalid"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            identifier = request["messages"][-1]["content"]
            mode = identifier.split()[0]
            body = b"[]" if mode == "array" else REPLY
            if mode == "near-deadline":
                sleep(.048)
            elif mode == "no-bytes":
                sleep(.305)
            if mode == "near-deadline":
                self.server.ready[identifier] = perf_counter()
            self.wfile.write(b"HTTP/1.0 200 OK\r\n")
            if mode == "slow-headers":
                for _ in range(24):
                    self.wfile.write(b"X-Slow: a\r\n")
                    sleep(.016)
            self.wfile.write(f"Content-Length: {len(body)}\r\n\r\n".encode())
            if mode == "slow-body":
                for part in range(0, len(body), 3):
                    self.wfile.write(body[part:part + 3])
                    sleep(.016)
            else:
                self.wfile.write(body)
        except OSError:
            pass


class NoTools:
    def invoke(self, *_args):
        raise AssertionError("The HTTP boundary probe must not call tools")


def probe_case(mode, server, sample):
    identifier = f"{mode} request-{sample}"
    before = perf_counter()
    result = run(identifier, Ollama(port=server.server_port), NoTools(), budget=BUDGET)
    elapsed = (perf_counter() - before) * 1000
    trace = result["trace"][-1] if result["trace"] else {}
    outcome = trace.get("code") if trace.get("event") == "model_error" else result["stop_reason"]
    return {"mode": mode, "elapsed_ms": round(elapsed, 3), "outcome": outcome,
            "stop_reason": result["stop_reason"], "model_ms": round(trace.get("wall_seconds", 0) * 1000, 3),
            "_measurement": (identifier, before)}


def measure(samples):
    outputs = []
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.ready = {}
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .005}, daemon=True)
        thread.start()
        try:
            for mode in EXPECTED:
                probe_case(mode, server, "warmup")
                outputs.extend(probe_case(mode, server, index) for index in range(samples))
            mixed = ["near-deadline", "slow-headers", "near-deadline", "slow-body"]
            with ThreadPoolExecutor(4) as pool:
                outputs.extend(pool.map(lambda item: probe_case(item[1], server, f"concurrent-{item[0]}"),
                                        enumerate(mixed)))
        finally:
            server.shutdown()
            thread.join()
    drain_deadline = perf_counter() + .5
    while any(worker.name == "ollama-http" for worker in threads()):
        if perf_counter() >= drain_deadline:
            raise AssertionError("A timed-out loopback worker did not exit")
        sleep(.005)
    for row in outputs:
        identifier, before = row.pop("_measurement")
        if row["mode"] == "near-deadline":
            ready = server.ready.get(identifier)
            row["server_ready_ms"] = round((ready - before) * 1000, 3) if ready is not None else None
    return outputs


def summarize(outputs, samples):
    grouped = {}
    for mode, expected in EXPECTED.items():
        rows = [row for row in outputs if row["mode"] == mode]
        elapsed = sorted(row["elapsed_ms"] for row in rows)
        grouped[mode] = {"samples": len(rows), "expected_outcome": expected,
                         "correct_outcomes": sum(row["outcome"] == expected for row in rows),
                         "outcomes": {name: sum(row["outcome"] == name for row in rows)
                                      for name in sorted({row["outcome"] for row in rows})},
                         "p50_ms": round(median(elapsed), 3), "p95_ms": elapsed[ceil(.95 * len(elapsed)) - 1],
                         "max_ms": elapsed[-1]}
    return {"deadline_ms": TIMEOUT * 1000, "sequential_samples_per_mode": samples, "cases": grouped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", default=24, type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    rows = measure(args.samples)
    summary = summarize(rows, args.samples)
    write_json(args.output, {"summary": summary, "observations": rows})
    if any(row["correct_outcomes"] != row["samples"] for mode, row in summary["cases"].items()
           if mode != "near-deadline"):
        parser.exit(1, "Unexpected model terminal outcome\n")
    if any(row["mode"] == "near-deadline" and row["outcome"] not in {
            "insufficient_evidence", "model_timeout", "time_budget_exhausted"} for row in rows):
        parser.exit(1, "A valid reply was misclassified\n")


if __name__ == "__main__":
    main()
