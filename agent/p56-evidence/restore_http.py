"""Rehearse a live task-store backup and HTTP recovery in isolated directories."""

import argparse
from contextlib import closing, contextmanager
import json
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import time

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.comparison_refusals import CODE
from agent.observability import replay
from agent.service_smoke import check, read_events
from agent.task_backup import backup, readonly, restore, verify


@contextmanager
def application(root, store, log):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [sys.executable, "-m", "agent.service", "--port", str(port), "--store", str(store),
               "--root", str(root), "--db", str(root / "evidence.sqlite"), "--corpus", str(root / "corpus.sqlite")]
    with log.open("wb") as output, httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as http:
        service = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 25
            while service.poll() is None and time.monotonic() < deadline:
                try:
                    if http.get("/health").is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(.2)
            else:
                raise RuntimeError("Local test service did not start")
            yield http
        finally:
            service.terminate()
            try:
                service.wait(timeout=8)
            except subprocess.TimeoutExpired:
                service.kill()
                service.wait(timeout=8)


def auth(http, token):
    http.headers["Authorization"] = f"Bearer {token}"


def request(request_id, metric):
    question = (f"For cohort 3090-p00-20261202-02, compare {metric} "
                "for encoder B1/S128 FP16 eager and Graph at warmup 100.")
    return {"request_id": request_id, "spec": {"question": question, "required_sources": ["experiment"]}}


def finish(http, task):
    path = f"/v1/tasks/{task}"
    http.post(path + "/resume").raise_for_status()
    cursor = 0
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        rows = read_events(http, task, cursor, wait_seconds=.6)
        if rows:
            cursor = rows[-1]["id"]
        if any(row["kind"] == "finished" for row in rows):
            final = http.get(path).raise_for_status().json()
            check(final["status"] == "insufficient_evidence", "grounded refusal completed")
            result = final["result"]
            check(result["answer"]["refusal_evidence"]["code"] == CODE, "comparison proof survived")
            check(replay(result)["metrics"]["model_calls"] == 0, "no model was needed")
            return final, cursor
    raise ValueError("No terminal event was received")


def rehearse(root, work):
    work.mkdir()
    source, package, target = work / "source.sqlite", work / "private-backup", work / "restored.sqlite"
    original = request("before", "GPU Event P99")
    pending = request("pending", "end-to-end request P95")
    with application(root, source, work / "source.log") as http, closing(sqlite3.connect(source)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM tasks").fetchone()
        owner, foreign = (http.post("/v1/sessions").raise_for_status().json()["token"] for _ in range(2))
        auth(http, owner)
        completed = http.post("/v1/tasks", json=original).raise_for_status().json()["task_id"]
        before, cursor = finish(http, completed)
        queued = http.post("/v1/tasks", json=pending).raise_for_status().json()["task_id"]
        with closing(readonly(source, immutable=True)) as main_file:
            check(main_file.execute("SELECT count(*) FROM tasks").fetchone() == (0,), "rows remained in WAL")
        saved = backup(source, package)
        check(saved == verify(package) and saved["counts"]["tasks"] == 2, "validated snapshot contains live rows")
        later = http.post("/v1/tasks", json=request("after", "GPU Event P99")).raise_for_status().json()["task_id"]
        check(http.get(f"/v1/tasks/{later}").is_success, "source remained writable")
    check(restore(package, target) == saved, "restored bytes and integrity matched")

    with application(root, target, work / "restored.log") as http:
        auth(http, foreign)
        check(http.get(f"/v1/tasks/{completed}").status_code == 404, "foreign session cannot read restored result")
        auth(http, owner)
        check(http.get(f"/v1/tasks/{completed}").raise_for_status().json() == before, "result survived byte for byte")
        check(http.get(f"/v1/tasks/{later}").status_code == 404, "post-snapshot write was excluded")
        duplicate = http.post("/v1/tasks", json=original).raise_for_status().json()
        check(duplicate["task_id"] == completed, "snapshot preserved idempotence")
        events = read_events(http, completed, cursor, wait_seconds=.6)
        check(len(events) == 1 and events[0]["id"] > cursor and events[0]["kind"] == "duplicate_request",
              "restored SSE cursor delivered only the new event")
        check(http.get(f"/v1/tasks/{queued}").raise_for_status().json()["status"] == "queued", "pending task was restored")
        finish(http, queued)
    return {"snapshot_tasks": 2, "snapshot_sessions": saved["counts"]["sessions"], "committed_wal_captured": True,
            "post_snapshot_write_excluded": True, "restored_completed_result": True, "restored_idempotence": True,
            "restored_sse_cursor": True, "foreign_session_404": True, "restored_pending_task_completed": True,
            "model_generations": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "workdir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    summary = rehearse(args.root, args.workdir)
    write_json(args.output, summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
