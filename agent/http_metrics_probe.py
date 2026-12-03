"""Exercise live Prometheus metrics and request spans during an SSE long poll."""

import argparse
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import time

import httpx

from .assemble_development import write_json
from .model_outage_probe import service
from .request_health import summarize


EVENTS = "/v1/tasks/{id}/events"


def sample(exposition, name, **labels):
    encoded = ",".join(f'{key}="{value}"' for key, value in labels.items())
    name += "{" + encoded + "}" if encoded else ""
    values = [line.split(" ", 1)[1] for line in exposition.splitlines() if line.startswith(name + " ")]
    assert len(values) == 1, (name, values)
    return float(values[0])


def scrape(client):
    reply = client.get("/metrics").raise_for_status()
    assert reply.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert reply.headers["cache-control"] == "no-store"
    return reply.text


def exercise(client, spans):
    token = client.post("/v1/sessions").raise_for_status().json()["token"]
    owner = {"Authorization": "Bearer " + token}
    question = "Private metrics fixture question"
    task_id = client.post("/v1/tasks", headers=owner, json={
        "request_id": "metrics-observation", "spec": {"question": question},
    }).raise_for_status().json()["task_id"]
    path = f"/v1/tasks/{task_id}/events"
    with client.stream("GET", path, headers=owner, params={"wait_seconds": 1.5}) as stream:
        assert stream.status_code == 200
        active = scrape(client)
        assert sample(active, "profiler_http_in_flight", route=EVENTS) == 1
        assert sample(active, "profiler_http_response_start_seconds_count", route=EVENTS) == 1
        assert "profiler_http_request_duration_seconds_count{route=" + json.dumps(EVENTS) + "}" not in active
        refused = client.get(path, headers=owner, params={"wait_seconds": .1})
        assert (refused.status_code, refused.json()["error"]["code"]) == (429, "session_stream_full")
        assert "event: created" in stream.read().decode()

    def completed_report():
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            report = summarize(spans)
            route = report["routes"].get(EVENTS)
            if route and route["request_duration"]["count"] == 2:
                return route
            time.sleep(.025)
        raise ValueError("Completed SSE spans did not reach the request health report")

    route = completed_report()
    exposition = scrape(client)
    assert sample(exposition, "profiler_http_in_flight", route=EVENTS) == 0
    requests = {status: int(sample(exposition, "profiler_http_requests_total", route=EVENTS, method="GET",
                                   status=status)) for status in ("200", "429")}
    assert requests == {"200": 1, "429": 1}
    refused = sample(exposition, "profiler_http_failures_total", route=EVENTS, reason="session_stream_full")
    assert refused == 1
    for kind in ("response_start", "request_duration"):
        metric = f"profiler_http_{kind}_seconds"
        assert sample(exposition, metric + "_count", route=EVENTS) == 2
        assert sample(exposition, metric + "_bucket", route=EVENTS, le="+Inf") == 2
    assert route["response_start_duration"]["count"] == 2
    assert route["request_duration"]["p95_ms"] - route["response_start_duration"]["p95_ms"] > 750
    assert not any(private in exposition for private in (task_id, token, question))
    assert 'route="/metrics"' not in exposition
    denied = client.get("/metrics", headers={"Host": "untrusted.invalid"})
    assert denied.status_code == 403
    return {"requests": requests, "failure_code": "session_stream_full",
            "in_flight": {"open": 1, "closed": 0}, "trace": route, "scrapes_excluded": True,
            "scope": "loopback", "nonlocal_host": denied.status_code}, exposition


def run(root, workdir):
    with TemporaryDirectory(prefix="profiler-http-metrics-") as temp, socket.socket() as model:
        scratch = Path(temp)
        spans = scratch / "spans.jsonl"
        model.bind(("127.0.0.1", 0))
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=8, trust_env=False) as client:
            launch = (workdir, scratch, client, port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite")
            with service(*launch, options=("--no-prometheus-metrics",)):
                assert client.get("/metrics").status_code == 404
            with service(*launch, options=("--prometheus-metrics", "--session-stream-limit", "1",
                                            "--model-port", str(model.getsockname()[1]), "--telemetry-file", str(spans))):
                report, exposition = exercise(client, spans)
            return {**report, "disabled_status": 404}, exposition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exposition", type=Path)
    args = parser.parse_args()
    report, exposition = run(args.root.resolve(strict=True), Path.cwd())
    write_json(args.output, report)
    if args.exposition is not None:
        with args.exposition.open("x", encoding="utf-8", newline="\n") as output:
            output.write(exposition)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
