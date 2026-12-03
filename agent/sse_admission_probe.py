"""Check event-stream admission, isolation and recovery over loopback HTTP."""

import argparse
import asyncio
from collections import Counter
from contextlib import AsyncExitStack
from hashlib import sha256
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import time

from anyio import fail_after
import httpx

from .assemble_development import write_json
from .evaluation_snapshot import encode
from .model_outage_probe import service
from .request_health import summarize
from .service_smoke import COMPARE, check


EVENT_ROUTE = "/v1/tasks/{id}/events"
TERMINAL = ["cancel_requested", "cancelled"]


async def task_events(response):
    async for line in response.aiter_lines():
        if line.startswith("data: "):
            yield json.loads(line.removeprefix("data: "))


async def exercise(base, mode):
    limited = mode == "session-limit"
    global_code = "worker_busy" if mode == "baseline" else "stream_full"
    global_retry = None if mode == "baseline" else "1"
    rejected = Counter()
    limits = httpx.Limits(max_connections=48, max_keepalive_connections=32)
    async with httpx.AsyncClient(base_url=base, timeout=10, limits=limits, trust_env=False) as client, AsyncExitStack() as streams:
        owners = {}
        for owner in "ABCDE":
            session = (await client.post("/v1/sessions")).raise_for_status().json()
            auth = {"Authorization": "Bearer " + session["token"]}
            task = (await client.post("/v1/tasks", headers=auth, json={
                "request_id": f"admission-{owner}", "spec": {"question": "Check recorded encoder latency"},
            })).raise_for_status().json()
            owners[owner] = (auth, "/v1/tasks/" + task["task_id"])

        async def compare():
            response = await client.post("/v1/tools/compare_runs", headers=owners["E"][0], json=COMPARE)
            data = response.raise_for_status().json()
            check(data and data.get("status") == "ok", "registered comparison succeeds")
            return sha256(encode(data)).hexdigest()

        initial_compare = await compare()

        async def connect(owner):
            auth, path = owners[owner]
            async with AsyncExitStack() as connection:
                response = await connection.enter_async_context(client.stream(
                    "GET", path + "/events", headers=auth, params={"wait_seconds": 25},
                ))
                code = None
                if response.is_success:
                    check(response.headers["content-type"].startswith("text/event-stream"), "SSE response")
                    events = task_events(response)
                    first = await anext(events)
                    check(first["kind"] == "created", "new owner receives its starting event")
                    holder = connection.pop_all()
                    streams.push_async_callback(holder.aclose)
                    return (response.status_code, code, None), (holder, events, first)
                await response.aread()
                code = response.json()["error"]["code"]
                rejected[code] += 1
                return (response.status_code, code, response.headers.get("Retry-After")), None

        async def offer(owner, count):
            return await asyncio.gather(*(connect(owner) for _ in range(count)))

        ok = (200, None, None)
        session_full = (429, "session_stream_full", "1")
        global_full = (503, global_code, global_retry)
        first = await offer("A", 16)
        expected_first = Counter({ok: 4, session_full: 12}) if limited else Counter({ok: 16})
        check(Counter(outcome for outcome, _ in first) == expected_first, "first session burst outcomes")
        peers = await asyncio.gather(*(offer(owner, 4) for owner in "BCD"))
        peer_expected = ok if limited else global_full
        check(all([outcome for outcome, _ in peer] == [peer_expected] * 4 for peer in peers), "three peer bursts")
        fifth = await offer("E", 8)
        check([outcome for outcome, _ in fifth] == [global_full] * 8, "global overload and backoff")
        health, ready, foreign = await asyncio.gather(
            client.get("/health"),
            client.get("/ready"),
            client.get(owners["A"][1] + "/events", headers=owners["E"][0]),
        )
        check((health.status_code, ready.status_code, foreign.status_code) == (200, 200, 404),
              "health and evidence readiness during saturation, with foreign stream isolated")
        saturated_compare = await compare()
        check(saturated_compare == initial_compare, "registered comparison stays identical during saturation")

        first_connection = next(connection for _, connection in first if connection is not None)
        await first_connection[0].aclose()
        started = time.perf_counter()
        attempts = []
        with fail_after(3):
            while True:
                outcome, recovered = await connect("E")
                attempts.append(outcome)
                if outcome == ok:
                    break
                check(outcome == global_full, "only global overload is expected before slot recovery")
                await asyncio.sleep(.05)
        recovery_ms = round((time.perf_counter() - started) * 1000, 3)
        holder, events, cursor = recovered
        auth, path = owners["E"]
        (await client.post(path + "/cancel", headers=auth)).raise_for_status()
        with fail_after(3):
            live = [event async for event in events]
        await holder.aclose()
        async with client.stream("GET", path + "/events", headers=auth | {"Last-Event-ID": str(cursor["id"])},
                                 params={"wait_seconds": .5}) as response:
            replay = [event async for event in task_events(response.raise_for_status())]
        check([event["kind"] for event in live] == TERMINAL and replay == live and
              cursor["id"] < live[0]["id"] < live[1]["id"], "exact ordered cursor replay after disconnect")
        counts = {"first_session": sum(outcome == ok for outcome, _ in first),
                  "peers": [sum(outcome == ok for outcome, _ in group) for group in peers],
                  "rejected_at_global_limit": len(fifth)}
        return {"mode": mode, "session_limit": 4 if limited else 0, "counts": counts,
                "saturation_code": global_code, "saturation_retry_after": global_retry,
                "http_while_saturated": {"health": health.status_code, "ready": ready.status_code, "foreign": foreign.status_code},
                "comparison_sha256": initial_compare, "disconnect_recovery_ms": recovery_ms, "replay": TERMINAL,
                "admission_rejections": dict(rejected),
                "comparison_hashes": [initial_compare, saturated_compare],
                "offers": {owner: [outcome for outcome, _ in group]
                           for owner, group in zip("ABCDE", (first, *peers, fifth))},
                "recovery": {"attempts": attempts, "cursor": cursor, "live": live, "replay": replay}}


def run(root, workdir, mode):
    with TemporaryDirectory(prefix="profiler-sse-admission-") as directory, socket.socket() as blocked:
        temp = Path(directory)
        blocked.bind(("127.0.0.1", 0))
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        flag, spans = temp / "offline", temp / "spans.jsonl"
        flag.touch()
        base = f"http://127.0.0.1:{port}"
        options = ["--telemetry-file", str(spans)]
        if mode != "baseline":
            options.extend(("--session-stream-limit", "4" if mode == "session-limit" else "0"))
        with httpx.Client(base_url=base, timeout=8, trust_env=False) as bootstrap:
            launch = (workdir, temp, bootstrap, port, flag, blocked.getsockname()[1],
                      root, root / "evidence.sqlite", root / "corpus.sqlite")
            with service(*launch, options=options):
                result = asyncio.run(exercise(base, mode))
                failures = summarize(spans)["routes"][EVENT_ROUTE]["failure_codes"]
                check(failures == (result["admission_rejections"] | {"not_found": 1}), "request telemetry agrees with HTTP")
                result["stream_failure_spans"] = failures
    result["service_sha256"] = sha256((workdir / "agent/service.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("session-limit", "global-only", "baseline"), default="session-limit")
    args = parser.parse_args()
    result = run(args.root.resolve(strict=True), args.workdir.resolve(strict=True), args.mode)
    write_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("mode", "counts", "admission_rejections", "replay")}))


if __name__ == "__main__":
    main()
