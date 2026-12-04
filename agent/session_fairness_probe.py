"""Compare queue policies with the same local HTTP burst and model fixture."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

import httpx

from .assemble_development import write_json
from .evidence_dispatch_probe import event, finish, slow_model, specification
from .model_outage_probe import service


ARRIVALS = ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "B1", "C1", "B2", "C2")
ROUND_ROBIN = ("A0", "A1", "B1", "C1", "A2", "B2", "C2", "A3", "A4", "A5", "A6", "A7")


def measure(clients, entered, release, calls, policy):
    specs = specification()
    kinds = {name: "stalled" if name == "A0" else "model-first" if name[0] == "A" else "model-second"
             for name in ARRIVALS}
    specs["stalled"]["budget"]["model_timeout"] = 10
    tasks = {}
    for name in ARRIVALS:
        spec = specs[kinds[name]]
        query = spec["question"].replace("record the kernel event count", "report the kernel event count")
        reply = clients[name[0]].post("/v1/tasks", json={"request_id": name, "spec": {**spec, "question": query}})
        tasks[name] = reply.raise_for_status().json()["task_id"]

    try:
        for name in ARRIVALS:
            reply = clients[name[0]].post(f"/v1/tasks/{tasks[name]}/resume")
            if reply.status_code != 202 or not reply.json()["scheduled"]:
                raise ValueError(f"Unexpected admission for {name}")
            if name == "A0" and not entered.wait(8):
                raise ValueError("The first model request did not reach the fixture")
        if calls != ["stalled"] or clients["A"].get(f"/v1/tasks/{tasks['B1']}").status_code != 404:
            raise ValueError("The queue did not remain blocked or a foreign session could read a task")
    finally:
        release.set()

    cases = {}
    for owner, client in clients.items():
        cases.update(finish(client, {name: task for name, task in tasks.items() if name[0] == owner}))
    order = tuple(sorted(cases, key=lambda name: event(cases[name], "started")["id"]))
    expected = ROUND_ROBIN if policy == "session-round-robin" else ARRIVALS
    if order != expected or calls != [kinds[name] for name in expected]:
        raise ValueError(f"Unexpected dispatch order for {policy}: {order}")
    kernel_count = {"field": "kernel_events", "unit": "count", "value": 639}
    for name, row in cases.items():
        if row["status"] != "answered" or row["result"]["answer"]["claims"][0]["trace_metrics"] != [kernel_count]:
            raise ValueError(f"Missing grounded kernel count for {name}: {row['result']['stop_reason']}")
    if any(event(cases[before], "finished")["id"] >= event(cases[after], "started")["id"]
           for before, after in zip(order, order[1:])):
        raise ValueError("Two requests occupied the model queue at once")
    return {"policy": policy, "arrival_order": ARRIVALS, "dispatch_order": order,
            "first_dispatch_positions": {owner: next(i for i, name in enumerate(order, 1) if name[0] == owner)
                                         for owner in clients},
            "model_calls": calls, "cross_session_status": 404, "receipts": cases}


def run(workdir, root, policy):
    with TemporaryDirectory(prefix="profiler-session-fairness-") as folder, slow_model() as fixture, ExitStack() as stack:
        temp = Path(folder)
        upstream, entered, release, calls = fixture
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        flag = temp / "model-fixture"
        flag.touch()
        base = f"http://127.0.0.1:{port}"
        clients = {owner: stack.enter_context(httpx.Client(base_url=base, timeout=10, trust_env=False))
                   for owner in "ABC"}
        args = ["--queue-policy", policy, "--session-queue-limit", "8", "--no-separate-evidence-worker"]
        with service(workdir, temp, clients["A"], port, flag, upstream, root, root / "evidence.sqlite",
                     root / "corpus.sqlite", options=args):
            for client in clients.values():
                token = client.post("/v1/sessions").raise_for_status().json()["token"]
                client.headers["Authorization"] = "Bearer " + token
            return measure(clients, entered, release, calls, policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Prepared evidence snapshot")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    output = {policy: run(Path.cwd(), root, policy) for policy in ("fifo", "session-round-robin")}
    for name in ARRIVALS:
        answers = [row["receipts"][name]["result"]["answer"] for row in output.values()]
        if answers[0] != answers[1]:
            raise ValueError(f"Queue policy changed the answer for {name}")
    write_json(args.output, output)
    print(json.dumps({policy: row["first_dispatch_positions"] for policy, row in output.items()}))


if __name__ == "__main__":
    main()
