"""Check loopback document-tool admission and recovery on an isolated service."""

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx


QUERY = {"query": "cudaGraphLaunch Why CUDA Graphs CPU overhead", "version": "2.7",
         "kind": "official_docs", "limit": 2}
CONCURRENCY = (1, 4, 16)
TRIALS = 5


async def timed_request(client, method, path, **kwargs):
    start = perf_counter()
    try:
        response = await client.request(method, path, **kwargs)
    except httpx.RequestError:
        return {"status": None, "latency_ms": round((perf_counter() - start) * 1000, 3),
                "error": "request_failed", "sources": []}
    elapsed_ms = round((perf_counter() - start) * 1000, 3)
    result = {"status": response.status_code, "latency_ms": elapsed_ms, "error": None, "sources": []}
    try:
        data = response.json()
        error = (data.get("error") or {}).get("code")
        sources = [row["source_id"] for row in data.get("sources", [])]
        if (error is not None and not isinstance(error, str)) or not all(isinstance(item, str) for item in sources):
            raise ValueError("Unexpected response fields")
        result.update(error=error, sources=sources)
    except (AttributeError, KeyError, TypeError, ValueError):
        result["error"] = "invalid_response"
    return result


def latency_summary(rows, status):
    values = sorted(row["latency_ms"] for row in rows if row["status"] == status)
    summary = {"count": len(values)}
    if values:
        summary.update(p50_ms=round(median(values), 3), p95_nearest_rank_ms=values[ceil(len(values) * .95) - 1])
    return summary


def check_waves(waves, expected):
    aggregate = {}
    violations = []
    for count in CONCURRENCY:
        selected = [wave for wave in waves if wave["concurrency"] == count]
        requests = [row for wave in selected for row in wave["requests"]]
        statuses = Counter((row["status"], row["error"]) for row in requests)
        if set(statuses) - {(200, None), (503, "tool_busy")}:
            violations.append(f"Unexpected tool responses at concurrency {count}")
        if (count == 16) != bool(statuses[(503, "tool_busy")]) or not statuses[(200, None)]:
            violations.append(f"Unexpected admission at concurrency {count}")
        if any(row["sources"] != expected for row in requests if row["status"] == 200):
            violations.append(f"Document lookup changed its references at concurrency {count}")
        if any(wave["health"]["status"] != 200 or wave["health"]["error"] for wave in selected):
            violations.append(f"Health probe failed during concurrency {count}")
        aggregate[str(count)] = {"accepted": latency_summary(requests, 200), "busy": latency_summary(requests, 503),
                                 "max_health_ms": max(wave["health"]["latency_ms"] for wave in selected)}
    return aggregate, violations


async def run(port):
    url = f"http://127.0.0.1:{port}"
    limits = httpx.Limits(max_connections=24, max_keepalive_connections=24)
    waves = []
    async with httpx.AsyncClient(base_url=url, timeout=10, trust_env=False, limits=limits) as client:
        session = await client.post("/v1/sessions")
        token = session.raise_for_status().json()["token"]
        headers = {"Authorization": "Bearer " + token}

        def retrieve():
            return timed_request(client, "POST", "/v1/tools/search_docs", json=QUERY, headers=headers)

        first = await retrieve()
        for count in CONCURRENCY:
            for trial in range(1, TRIALS + 1):
                *rows, health = await asyncio.gather(*(retrieve() for _ in range(count)),
                                                     timed_request(client, "GET", "/health"))
                waves.append({"concurrency": count, "trial": trial, "requests": rows, "health": health})
        last = await retrieve()
    aggregate, violations = check_waves(waves, first["sources"])
    if first["status"] != 200 or not first["sources"]:
        violations.append("Warmup did not return document references")
    if last["status"] != 200 or last["sources"] != first["sources"]:
        violations.append("Document tool failed to recover its initial result after the bursts")
    return {"executed_utc": datetime.now(timezone.utc).isoformat(), "method": "HTTP loopback document tool",
            "fixture": QUERY, "sources_checked": first["sources"], "aggregate": aggregate,
            "warmup": first, "recovery": last, "waves": waves, "violations": violations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.output.exists():
        parser.error("Provide a valid loopback port and a new output file")
    results = asyncio.run(run(args.port))
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")
    print(json.dumps(results["aggregate"]))
    for violation in results["violations"]:
        print(violation)
    return 2 if results["violations"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
