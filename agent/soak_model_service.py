"""Measure fixed-rate loopback task arrivals with periodic bursts and saved receipts."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import httpx
from pydantic import TypeAdapter

from .assemble_development import write_json
from .check_model_service import submission, watch
from .eval_freeze import Case, Label, read_bundle
from .evaluate_answers import score, summarize
from .ollama_local import Ollama
from .service_smoke import read_events

SESSIONS = 4
MAX_PENDING = 12


def arrivals(seconds, interval, burst_every):
    for index, offset in enumerate(range(0, seconds, interval)):
        yield offset
        if index and index % burst_every == 0:
            yield offset
            yield offset


def client_for(port, token=None):
    headers = {"Authorization": "Bearer " + token} if token else None
    return httpx.Client(base_url=f"http://127.0.0.1:{port}", headers=headers, timeout=40, trust_env=False)


def register_with_retry(client, case, sequence, attempts):
    payload = submission(case, sequence)
    for _ in range(3):
        response = client.post("/v1/tasks", json=payload)
        if response.status_code != 503 or response.json().get("error", {}).get("code") != "store_busy":
            return response.raise_for_status().json()["task_id"]
        attempts.append({"status": 503, "code": "store_busy"})
        if len(attempts) == 3:
            response.raise_for_status()
        delay = int(response.headers["Retry-After"])
        if not 1 <= delay <= 3:
            raise RuntimeError("Unexpected task-store retry delay")
        sleep(delay)


def admit(client, path, sequence, attempts, deadline, fifo):
    params = {} if fifo else {"queued": "false"}
    while perf_counter() < deadline:
        response = client.post(path + "/resume", params=params)
        if response.status_code == 202 and response.json()["scheduled"]:
            return
        error = response.json().get("error") or {}
        code = error.get("code")
        attempts.append({"status": response.status_code, "code": code})
        if response.status_code == 503 and code == "worker_busy":
            delay = min(2.5, .65 + .35 * len(attempts)) + .1 * (sequence % 4)
        elif response.status_code == 503 and code in {"queue_full", "store_busy"}:
            delay = int(response.headers["Retry-After"])
        elif response.status_code == 429 and code in {"rate_limited", "session_queue_full"}:
            delay = int(response.headers["Retry-After"])
            if delay < 1:
                raise RuntimeError("Invalid rate-limit delay")
        else:
            raise RuntimeError("An unexpected response refused admission")
        if perf_counter() + delay >= deadline:
            break
        sleep(delay)
    client.post(path + "/cancel").raise_for_status()
    raise TimeoutError("Queued task exceeded the client admission deadline")


def wait_for_dispatch(client, task_id, initial, deadline):
    events = list(initial)
    while perf_counter() < deadline:
        window = max(.1, min(20, deadline - perf_counter()))
        page = read_events(client, task_id, events[-1]["id"], first_only=True, wait_seconds=window)
        if not page:
            continue
        event = page[0]
        if event["id"] <= events[-1]["id"]:
            raise RuntimeError("The event stream repeated or reordered events")
        events.append(event)
        if event["kind"] in {"started", "resumed"}:
            return events
        if event["kind"] in {"worker_error", "cancelled", "source_changed", "finished"}:
            raise RuntimeError("Task stopped before acquiring a model slot")
    client.post(f"/v1/tasks/{task_id}/cancel").raise_for_status()
    raise TimeoutError("Queued task exceeded the client admission deadline")


def run_job(port, tokens, case, label, sequence, offered, started, output, fifo):
    owner = (sequence - 1) % len(tokens)
    queued = perf_counter()
    row = {"sequence": sequence, "case": case.id, "session": owner + 1, "offered_seconds": offered,
           "dispatched_seconds": round(queued - started, 4), "attempt_failures": [], "registration_failures": []}
    try:
        with client_for(port, tokens[owner]) as client, client_for(port, tokens[(owner + 1) % len(tokens)]) as foreign:
            task_id = register_with_retry(client, case, sequence, row["registration_failures"])
            path = f"/v1/tasks/{task_id}"
            row["foreign_status"] = foreign.get(path).status_code
            initial = read_events(client, task_id, first_only=True)
            if not initial or initial[0]["kind"] != "created":
                raise RuntimeError("Expected the initial created event")
            deadline = perf_counter() + 75
            admit(client, path, sequence, row["attempt_failures"], deadline, fifo)
            if fifo:
                initial = wait_for_dispatch(client, task_id, initial, deadline)
            admitted = perf_counter()
            row["health_status"] = client.get("/health").status_code
            terminal, events = watch(client, task_id, initial)
        response = terminal["result"]
        row.update({"status": terminal["status"], "queue_and_admission_ms": round((admitted - queued) * 1000, 3),
                    "end_to_end_ms": round((perf_counter() - started - offered) * 1000, 3)})
        raw = output / f"{sequence:03d}-{case.id}.json"
        write_json(raw, {"result": response, "events": events})
        row.update(raw_file=raw.name, raw_sha256=sha256(raw.read_bytes()).hexdigest())
        row["score"] = score(label, response)
    except (httpx.HTTPError, RuntimeError, ValueError, TimeoutError, KeyError, TypeError) as exc:
        row.update(status="client_failure", error_type=type(exc).__name__)
        if isinstance(exc, httpx.HTTPStatusError):
            row["error_status"] = exc.response.status_code
    print(sequence, case.id, row["status"], row.get("score", {}).get("deterministic_gate"),
          "busy", sum(entry["status"] == 503 for entry in row["attempt_failures"]), flush=True)
    return row


def rate_test(port):
    with client_for(port) as mint:
        owner, other = [mint.post("/v1/sessions").raise_for_status().json()["token"] for _ in range(2)]
    with client_for(port, owner) as client, client_for(port, other) as separate:
        # Read-only, isolated per-session probe. Its absent task ID is never registered.
        path = "/v1/tasks/rate-check-absent"
        prior = Counter(client.get(path).status_code for _ in range(120))
        limited = client.get(path)
        return {"first_requests": dict(prior), "limited_status": limited.status_code,
                "retry_after": limited.headers.get("Retry-After"), "other_session_status": separate.get(path).status_code}


def latency(values):
    ordered = sorted(values)
    return {"count": len(ordered), "p50_ms": median(ordered),
            "p95_ms": ordered[ceil(.95 * len(ordered)) - 1], "max_ms": ordered[-1]} if ordered else {"count": 0}


def exercise(args, cases, labels):
    args.output.mkdir(parents=True, exist_ok=False)
    with client_for(args.port) as client:
        client.get("/health").raise_for_status()
        tokens = [client.post("/v1/sessions").raise_for_status().json()["token"] for _ in range(SESSIONS)]
    jobs = []
    rejected = []
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=MAX_PENDING) as pool:
        for sequence, offset in enumerate(arrivals(args.seconds, args.interval, args.burst_every), 1):
            sleep(max(0, started + offset - perf_counter()))
            case = cases[(sequence - 1) % len(cases)]
            if sum(not job.done() for job in jobs) >= MAX_PENDING:
                rejected.append({"sequence": sequence, "offered_seconds": offset, "case": case.id,
                                 "status": "client_backlog_full"})
            else:
                jobs.append(pool.submit(run_job, args.port, tokens, case, labels[case.id], sequence, offset, started,
                                        args.output, args.fifo))
    elapsed = perf_counter() - started
    rows = sorted([job.result() for job in jobs] + rejected, key=lambda row: row["sequence"])
    completed = [row for row in rows if "score" in row]
    attempts = Counter(item["status"] for row in rows for item in row.get("attempt_failures", ()))
    registrations = Counter(item["status"] for row in rows for item in row.get("registration_failures", ()))
    return {"verified_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": elapsed,
            "schedule": {"seconds": args.seconds, "interval_seconds": args.interval, "burst_every": args.burst_every,
                         "cases": [case.id for case in cases], "sessions": SESSIONS, "client_slots": MAX_PENDING},
            "dispatch_mode": "fifo" if args.fifo else "retry",
            "offered": len(rows), "completed": len(completed), "admission_attempt_failures": dict(attempts),
            "registration_attempt_failures": dict(registrations),
            "end_to_end": latency(row["end_to_end_ms"] for row in completed),
            "queue_and_admission": latency(row["queue_and_admission_ms"] for row in completed),
            "evaluation": summarize([row["score"] for row in completed]) if completed else None,
            "tasks": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fifo", action="store_true", help="Request server-owned FIFO dispatch")
    parser.add_argument("--seconds", type=int, default=480)
    parser.add_argument("--interval", type=int, default=6)
    parser.add_argument("--burst-every", type=int, default=8)
    parser.add_argument("--case", required=True, action="append")
    for name in ("questions", "labels", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if (not 1 <= args.port <= 65535 or not 60 <= args.seconds <= 900 or not 5 <= args.interval <= 30
        or not 4 <= args.burst_every <= 30 or not 4 <= len(set(args.case)) == len(args.case) <= 16):
        parser.error("Choose 4–16 distinct cases, 60–900 seconds and a bounded loopback arrival rate")
    schema, *_ = read_bundle(args.questions, args.labels, "development")
    cases = {row.id: row for row in TypeAdapter(list[Case]).validate_json(args.questions.read_bytes())}
    labels = {row.id: row for row in TypeAdapter(list[Label]).validate_json(args.labels.read_bytes())}
    if not set(args.case) <= cases.keys():
        parser.error("A selected case is absent from the development bundle")
    model = Ollama(output_tokens=850)
    details = model.describe()
    report = exercise(args, [cases[key] for key in args.case], labels)
    limit = rate_test(args.port)
    same = model.describe() == details
    write_json(args.output / "summary.json", {"bundle": schema, "model": details, "model_unchanged": same,
                                              "rate_limit_probe": limit, **report})
    outcomes = all(row.get("score", {}).get("deterministic_gate", False) and row["foreign_status"] == 404
                   and row["health_status"] == 200 for row in report["tasks"])
    rate_verified = (limit["first_requests"] == {404: 120} and limit["limited_status"] == 429
                     and limit["retry_after"] and limit["other_session_status"] == 404)
    return 0 if outcomes and rate_verified and same else 2


if __name__ == "__main__":
    raise SystemExit(main())
