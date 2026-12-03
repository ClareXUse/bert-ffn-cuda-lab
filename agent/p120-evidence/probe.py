"""Compare loopback metrics with a held worker and its live durable queue."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.http_metrics_probe import sample, scrape
from agent.model_outage_probe import service
from agent.model_retry_probe import QUESTION, model_fixture, wait_for
from agent.task_admission import set_paused


STATES = ("waiting", "running", "model_backoff", "recoverable", "expired")


@contextmanager
def endpoint(root, scratch, model_port, *, gateway=False):
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    options = ["--model-port", str(model_port), "--prometheus-metrics"]
    if gateway:
        options.append("--gateway-only")
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
        REPO, scratch, client, port, None, model_port, root, root / "evidence.sqlite", root / "corpus.sqlite", options=options,
    ):
        yield client


def register(client, key):
    return client.post("/v1/tasks", json={"request_id": key, "spec": {
        "question": QUESTION, "required_sources": ["experiment"],
    }}).raise_for_status().json()["task_id"]


def enqueue(client, key, **params):
    task = register(client, key)
    assert client.post(f"/v1/tasks/{task}/resume", params=params).raise_for_status().json()["scheduled"]
    return task


def depths(metrics):
    return {state: int(sample(metrics, "profiler_scheduler_queue_tasks", state=state)) for state in STATES}


def exercise(root, scratch, *, baseline):
    entered, release = Event(), Event()

    def hold():
        entered.set()
        if not release.wait(24):
            raise TimeoutError("The test model was not released")

    records = {}
    report = {"model_fixture": True, "new_gpu_samples": 0}
    with model_fixture(before_chat=hold) as (model_port, model):
        model["mode"] = "ready"
        with endpoint(root, scratch, model_port, gateway=True) as gateway, endpoint(root, scratch, model_port) as worker:
            token = gateway.post("/v1/sessions").raise_for_status().json()["token"]
            gateway.headers["Authorization"] = f"Bearer {token}"
            try:
                running = enqueue(gateway, "model-held")
                assert entered.wait(12), "The model did not enter the requested task"
                waiting = enqueue(gateway, "ordinary-waiting")
                expiring = enqueue(gateway, "deadline-waiting", queue_wait_seconds=2)
                registered = register(gateway, "created-but-unsubmitted")
                records["backlog"] = scrape(worker)
                records["gateway"] = scrape(gateway)
                assert "profiler_scheduler_" not in records["gateway"]
                assert "profiler_http_requests_total" in records["gateway"]
                assert all(private not in value for private in (token, QUESTION, running, waiting, expiring, registered)
                           for value in records.values())
                if baseline:
                    assert "profiler_scheduler_" not in records["backlog"]
                else:
                    debt = depths(records["backlog"])
                    assert debt == dict.fromkeys(STATES, 0) | {"waiting": 2, "running": 1}
                    assert sample(records["backlog"], "profiler_scheduler_oldest_wait_seconds") >= 0
                    assert sample(records["backlog"], "profiler_scheduler_running") == 1
                    assert sample(records["backlog"], "profiler_scheduler_lane_in_use", lane="model") == 1
                    assert sample(records["backlog"], "profiler_scheduler_queue_snapshot_available") == 1
                    assert sample(records["backlog"], "profiler_scheduler_queue_capacity") == 16
                    report["held_model"] = {"queue": debt, "model_slot_in_use": True, "registered_without_dispatch_excluded": True}
                timed = wait_for(gateway, expiring, "queue_wait_timeout")
                assert timed["result"]["stop_reason"] == "queue_wait_timeout"
                assert gateway.get(f"/v1/tasks/{running}").raise_for_status().json()["status"] == "running"
                assert gateway.get(f"/v1/tasks/{waiting}").raise_for_status().json()["status"] == "queued"
                if not baseline:
                    records["after_expiry"] = scrape(worker)
                    report["after_expiry"] = depths(records["after_expiry"])
                    assert report["after_expiry"] == dict.fromkeys(STATES, 0) | {"waiting": 1, "running": 1}
                    assert sample(records["after_expiry"], "profiler_scheduler_oldest_wait_seconds") > 0
            finally:
                release.set()
            for task in (running, waiting):
                result = wait_for(gateway, task, "finished")
                assert result["status"] == "answered"
            assert model["calls"].count("/api/chat") == 2
            report.update(held_http_tasks_completed=2, deadline_tasks_expired=1, gateway_shared_metrics_omitted=True)
            if baseline:
                return {**report, "scheduler_metrics_present": False}, records

            model["mode"] = "empty"
            retrying = enqueue(gateway, "model-unavailable", retry_model="true")
            paused = wait_for(gateway, retrying, "model_retry_scheduled", count=3)
            records["model_backoff"] = scrape(worker)
            report["model_backoff"] = depths(records["model_backoff"])
            assert report["model_backoff"] == dict.fromkeys(STATES, 0) | {"model_backoff": 1}
            assert sample(records["model_backoff"], "profiler_scheduler_lane_in_use", lane="model") == 0
            model["mode"] = "ready"
            assert wait_for(gateway, retrying, "finished", cursor=paused["cursor"])["status"] == "answered"
            assert model["calls"].count("/api/chat") == 3

            database = scratch / "tasks.sqlite"
            set_paused(database, True)
            records["paused_idle"] = scrape(worker)
            assert depths(records["paused_idle"]) == dict.fromkeys(STATES, 0)
            assert sample(records["paused_idle"], "profiler_scheduler_admission_paused") == 1
            assert sample(records["paused_idle"], "profiler_scheduler_oldest_wait_seconds") == 0
            set_paused(database, False)
            offline = scratch / "temporarily-offline.sqlite"
            deadline = time.monotonic() + 3
            while True:
                try:
                    database.rename(offline)
                    break
                except PermissionError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.03)
            try:
                records["store_absent"] = scrape(worker)
                assert sample(records["store_absent"], "profiler_scheduler_queue_snapshot_available") == 0
                assert "profiler_scheduler_queue_tasks{" not in records["store_absent"]
                assert "profiler_scheduler_admission_paused " not in records["store_absent"]
                assert "profiler_scheduler_oldest_wait_seconds " not in records["store_absent"]
            finally:
                offline.rename(database)
            records["restored"] = scrape(worker)
            assert depths(records["restored"]) == dict.fromkeys(STATES, 0)
            assert sample(records["restored"], "profiler_scheduler_queue_snapshot_available") == 1
            assert sample(records["restored"], "profiler_scheduler_admission_paused") == 0
            return {**report, "scheduler_metrics_present": True, "model_retry_completed": True,
                    "idle_oldest_wait_seconds": 0, "admission_pause_visible": True,
                    "store_absence_omits_queue_gauges": True, "store_restore_reports_empty_queue": True}, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-scheduler-metrics-") as directory:
        summary, records = exercise(args.root.resolve(strict=True), Path(directory), baseline=args.baseline)
    write_json(args.output, summary)
    if args.raw_output:
        write_json(args.raw_output, records)
    print(summary)


if __name__ == "__main__":
    main()
