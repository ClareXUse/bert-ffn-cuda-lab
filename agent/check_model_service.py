"""Run a bounded repeated workload against the loopback model task service."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import httpx
from pydantic import TypeAdapter

from .assemble_development import write_json
from .eval_freeze import Case, Label, read_bundle
from .evaluate_answers import BUDGET, score, summarize
from .ollama_local import Ollama
from .service_smoke import read_events
from .task_store import TERMINAL


def submission(case, sequence):
    spec = case.model_dump(mode="json", exclude={"id", "leakage_groups"}, exclude_none=True)
    return {"request_id": f"model-load-{sequence}-{case.id}", "spec": {**spec, "budget": vars(BUDGET)}}


def register(client, case, sequence):
    return client.post("/v1/tasks", json=submission(case, sequence)).raise_for_status().json()["task_id"]


def watch(client, task_id, initial_events=()):
    events = list(initial_events)
    cursor = events[-1]["id"] if events else 0
    path = f"/v1/tasks/{task_id}"
    deadline = perf_counter() + BUDGET.total_seconds + 40
    while perf_counter() < deadline:
        for event in read_events(client, task_id, cursor):
            if event["id"] <= cursor:
                raise RuntimeError("The event stream repeated or reordered events")
            cursor = event["id"]
            events.append(event)
        status = client.get(path).raise_for_status().json()
        if status["status"] in TERMINAL:
            return status, events
        if any(event["kind"] == "worker_error" for event in events):
            raise RuntimeError("A worker stopped before the task reached its terminal state")
    raise TimeoutError("The task did not finish within the workload deadline")


def exercise(port, cases, labels, rounds, output):
    output.mkdir(parents=True, exist_ok=False)
    results = []
    busy_count = 0
    started = perf_counter()
    with ExitStack() as stack:
        clients = []
        for _ in range(3):
            client = stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=40, trust_env=False))
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {token}"
            clients.append(client)
        jobs = []
        for sequence, case in enumerate(cases * rounds, 1):
            client = clients[(sequence - 1) % len(clients)]
            jobs.append((sequence, case, client, register(client, case, sequence)))
        for index, (sequence, case, client, task_id) in enumerate(jobs):
            path = f"/v1/tasks/{task_id}"
            foreign = next(other for other in clients if other is not client)
            isolated = foreign.get(path).status_code
            timestamp = perf_counter()
            admitted = client.post(path + "/resume", params={"queued": "false"}).raise_for_status().json()
            if not admitted["scheduled"]:
                raise RuntimeError("A registered task was not scheduled")
            deferred = None
            if index + 1 < len(jobs):
                _, _, next_client, next_id = jobs[index + 1]
                next_path = f"/v1/tasks/{next_id}"
                attempted = next_client.post(next_path + "/resume", params={"queued": "false"})
                queued = next_client.get(next_path).raise_for_status().json()["status"]
                deferred = {"status": attempted.status_code, "queued_after_attempt": queued}
                if attempted.status_code != 202:
                    deferred["code"] = (attempted.json().get("error") or {}).get("code")
                busy_count += int(deferred.get("code") == "worker_busy" and queued == "queued")
            health = client.get("/health").status_code
            task, events = watch(client, task_id)
            elapsed = (perf_counter() - timestamp) * 1000
            result = task["result"]
            raw = output / f"{sequence:03d}-{case.id}.json"
            write_json(raw, {"result": result, "events": events})
            metric = score(labels[case.id], result)
            row = {"case": case.id, "sequence": sequence, "status": task["status"], "score": metric,
                   "client_ms": round(elapsed, 3), "foreign_status": isolated, "health_status": health,
                   "overlapping_admission": deferred, "raw_file": raw.name,
                   "raw_sha256": sha256(raw.read_bytes()).hexdigest()}
            results.append(row)
            print(sequence, case.id, task["status"], metric["deterministic_gate"], flush=True)
    return {"verified_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": perf_counter() - started,
            "sessions": len(clients), "busy_with_queued_task": busy_count,
            "evaluation": summarize([row["score"] for row in results]), "tasks": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--case", required=True, action="append")
    for name in ("questions", "labels", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if (not 1 <= args.port <= 65535 or not 1 <= args.rounds <= 8
        or not 2 <= len(set(args.case)) == len(args.case) <= 6 or len(args.case) * args.rounds > 36):
        parser.error("Choose a loopback port, 2–6 distinct cases and at most 36 tasks")
    schema, *_ = read_bundle(args.questions, args.labels, "development")
    cases = {row.id: row for row in TypeAdapter(list[Case]).validate_json(args.questions.read_bytes())}
    labels = {row.id: row for row in TypeAdapter(list[Label]).validate_json(args.labels.read_bytes())}
    if not set(args.case) <= cases.keys():
        parser.error("A requested case is missing from the development bundle")
    model = Ollama(output_tokens=850)
    details = model.describe()
    result = exercise(args.port, [cases[key] for key in args.case], labels, args.rounds, args.output)
    same_model = model.describe() == details
    write_json(args.output / "summary.json", {"bundle": schema, "model": details, "model_unchanged": same_model, **result})
    failures = result["evaluation"]["deterministic_gate"]["passed"] != len(result["tasks"])
    protected = all(row["foreign_status"] == 404 and row["health_status"] == 200
                    for row in result["tasks"]) and result["busy_with_queued_task"] == len(result["tasks"]) - 1
    return 2 if failures or not protected or not same_model else 0


if __name__ == "__main__":
    raise SystemExit(main())
