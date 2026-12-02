"""Check timing-evidence dispatch while the model worker is occupied."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.comparison_refusals import CODE
from agent.evidence_dispatch_probe import MODEL_ORDER, event, finish, slow_model, specification
from agent.model_outage_probe import service
from agent.observability import replay
from agent.service_smoke import check


TIMING = {"gpu-p99": ("GPU Event P99", "gpu_event", "p99"),
          "request-p95": ("end-to-end request P95", "request_latency", "p95")}
ORDER = ("model-first", "gpu-p99", "model-second", "request-p95")


def rehearse(workdir, root, separate):
    base_specs = specification()
    specs = {name: base_specs[name] for name in MODEL_ORDER}
    for name, (metric, _, _) in TIMING.items():
        # One request relies on the cohort named in the question.
        specs[name] = {"question": (f"For cohort 3090-p00-20261202-02, compare {metric} "
                                   "for encoder B1/S128 FP16 eager and Graph at warmup 100."),
                       "required_sources": ["experiment"] if name == "gpu-p99" else []}

    with TemporaryDirectory(prefix="timing-dispatch-") as folder, slow_model() as fixture:
        temp = Path(folder)
        fixture_port, entered, release, calls = fixture
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        redirect = temp / "model-fixture"
        redirect.touch()
        options = ("--separate-evidence-worker",) if separate else ("--no-separate-evidence-worker",)
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client, service(
                workdir, temp, client, port, redirect, fixture_port, root, root / "evidence.sqlite",
                root / "corpus.sqlite", options=options):
            owner, foreign = (client.post("/v1/sessions").raise_for_status().json()["token"] for _ in range(2))
            client.headers["Authorization"] = f"Bearer {owner}"
            tasks = {name: client.post("/v1/tasks", json={"request_id": name, "spec": spec})
                     .raise_for_status().json()["task_id"] for name, spec in specs.items()}
            boundaries = [client.get(f"/v1/tasks/{task}", headers={"Authorization": f"Bearer {foreign}"}).status_code
                          for task in tasks.values()]
            check(boundaries == [404] * len(tasks), "queue tasks remain isolated by session")
            client.post(f"/v1/tasks/{tasks['stalled']}/resume").raise_for_status()
            check(entered.wait(10), "the model request reached the stall fixture")
            for name in ORDER:
                response = client.post(f"/v1/tasks/{tasks[name]}/resume").raise_for_status()
                check(response.json()["scheduled"], "task joined the durable queue")
            records = finish(client, tasks)
            release.set()
    stalled, first, second = (records[name] for name in MODEL_ORDER)
    check(calls == list(MODEL_ORDER), "model work was serialized in FIFO order")
    check((stalled["status"], stalled["result"]["stop_reason"]) == ("failed", "model_timeout"),
          "the first model call actually reached its timeout")
    for normal in (first, second):
        check(normal["status"] == "answered", "ordinary tasks still complete")
    model_events = [event(row, kind)["id"] for row in (stalled, first, second) for kind in ("started", "finished")]
    check(model_events == sorted(set(model_events)), "model work did not overlap")
    check([event(records[name], "dispatch_requested")["id"] for name in ORDER] ==
          sorted(event(records[name], "dispatch_requested")["id"] for name in ORDER), "submitted order was persisted")

    timing = {}
    for name, (_, basis, percentile) in TIMING.items():
        row = records[name]
        result = row["result"]
        proof = result["answer"]["refusal_evidence"]
        metrics = replay(result, require_references=True)["metrics"]
        check(row["status"] == result["stop_reason"] == "insufficient_evidence"
              and (proof["code"], proof["requested_basis"], proof["requested_percentile"]) == (CODE, basis, percentile),
              "timing task returned a replayable proof")
        check((metrics["tool_calls"], metrics["model_calls"]) == (2, 0), "only registered timing tools ran")
        submitted = event(row, "dispatch_requested")
        completed = event(row, "finished")
        timing[name] = {"finished_before_model_timeout": completed["id"] < event(stalled, "finished")["id"],
                        "queue_to_finish_ms": round((completed["at"] - submitted["at"]) * 1000, 3),
                        "proof": proof, "tool_calls": metrics["tool_calls"], "model_calls": metrics["model_calls"]}
    return {"separate_worker": separate, "model_calls": calls, "foreign_statuses": boundaries,
            "timing_tasks": timing, "finished_before_model_timeout": sum(
                row["finished_before_model_timeout"] for row in timing.values()),
            "runtime_sha256": sha256((workdir / "agent/runtime.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--expect-early", type=int, choices=(0, 2), required=True)
    args = parser.parse_args()
    result = rehearse(args.workdir.resolve(strict=True), args.root.resolve(strict=True), args.separate)
    write_json(args.output, result)
    check(result["finished_before_model_timeout"] == args.expect_early, "timing dispatch count")
    print(json.dumps({"separate_worker": args.separate,
                      "finished_before_model_timeout": result["finished_before_model_timeout"]}))


if __name__ == "__main__":
    main()
