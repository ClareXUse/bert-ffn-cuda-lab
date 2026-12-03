"""Submit and follow one profiler task with a durable local event journal."""

import argparse
import asyncio
from contextlib import closing
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import uuid

import httpx
from httpx_sse import SSEError, aconnect_sse

from .task_store import REUSABLE_RESULTS, TERMINAL, TaskSpec, dump


RETRY_HTTP = {429, 502, 503, 504}
STATUSES = {"queued", "running"} | TERMINAL
TASK_ID = re.compile(r"[a-f0-9]{32}")
SESSION_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
EVENT_ID = re.compile(r"[0-9]{1,19}")


class ClientError(ValueError):
    """A failed or inconsistent local client operation."""


class RetryRequest(Exception):
    def __init__(self, seconds):
        self.seconds = seconds


class Journal:
    def __init__(self, db, origin, bearer, spec=None):
        self.db = db
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS task (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                origin TEXT NOT NULL, owner TEXT NOT NULL, request_id TEXT NOT NULL,
                spec TEXT NOT NULL, task_id TEXT, dispatched INTEGER NOT NULL DEFAULT 0, final TEXT
            );
            CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, payload TEXT NOT NULL);
        """)
        owner = sha256(bearer.encode("ascii")).hexdigest()
        serialized = dump(spec.model_dump(mode="json")) if spec is not None else None
        if serialized is not None:
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO task(singleton, origin, owner, request_id, spec) VALUES (1,?,?,?,?)",
                                (origin, owner, uuid.uuid4().hex, serialized))
        saved = self.task()
        if saved is None:
            raise ClientError("Provide --question or --spec to start a new journal.")
        if (saved["origin"], saved["owner"]) != (origin, owner):
            raise ClientError("This journal belongs to a different service origin or session.")
        if serialized is not None and saved["spec"] != serialized:
            raise ClientError("This journal already contains a different task specification.")

    def task(self):
        return self.db.execute("SELECT * FROM task WHERE singleton = 1").fetchone()

    def bind(self, task_id):
        with self.db:
            updated = self.db.execute("UPDATE task SET task_id = ? WHERE task_id IS NULL OR task_id = ?",
                                      (task_id, task_id))
            if updated.rowcount != 1:
                raise ClientError("The service returned a different task ID for this journal.")

    def mark_dispatched(self):
        with self.db:
            self.db.execute("UPDATE task SET dispatched = 1 WHERE singleton = 1")

    def cursor(self):
        return self.db.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0]

    def record(self, event):
        serialized = dump(event)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO events VALUES (?,?)", (event["id"], serialized))
            existing = self.db.execute("SELECT payload FROM events WHERE id = ?", (event["id"],)).fetchone()[0]
            if existing != serialized:
                raise ClientError("An event ID was reused with different content.")

    def finish(self, status):
        with self.db:
            self.db.execute("UPDATE task SET final = ? WHERE singleton = 1", (dump(status),))


def check_response(response):
    if response.status_code in RETRY_HTTP:
        delay = response.headers.get("retry-after", "")
        raise RetryRequest(int(delay) if re.fullmatch(r"[0-9]{1,9}", delay) else 1)
    if not response.is_success:
        raise ClientError(f"Service returned HTTP {response.status_code}.")


def task_status(reply, expected_id=None):
    check_response(reply)
    data = reply.json()
    if (not isinstance(data, dict) or not isinstance(data.get("task_id"), str)
        or not TASK_ID.fullmatch(data["task_id"]) or type(data.get("status")) is not str
        or data["status"] not in STATUSES or (expected_id is not None and data["task_id"] != expected_id)):
        raise ClientError("The service returned an invalid task response.")
    return data


async def capture(client, path, journal):
    cursor = journal.cursor()
    async with aconnect_sse(client, "GET", path + "/events", params={"wait_seconds": 4},
                             headers={"Last-Event-ID": str(cursor)}) as stream:
        check_response(stream.response)
        async for frame in stream.aiter_sse():
            if frame.data:
                data = frame.json()
                if (not EVENT_ID.fullmatch(frame.id) or not isinstance(data, dict)
                    or type(data.get("id")) is not int or data["id"] != int(frame.id)
                    or not cursor < data["id"] < 2**63 or data.get("kind") != frame.event):
                    raise ClientError("The service returned an invalid event or cursor.")
                journal.record(data)
                cursor = data["id"]
            if frame.retry is not None and frame.retry >= 0:
                raise RetryRequest(frame.retry / 1000)


async def follow(client, journal):
    while True:
        saved = journal.task()
        if saved["final"] is not None:
            return json.loads(saved["final"])
        try:
            task_id = saved["task_id"]
            if task_id is None:
                reply = await client.post("/v1/tasks", json={"request_id": saved["request_id"],
                                                            "spec": json.loads(saved["spec"])})
                registered = task_status(reply)
                task_id = registered["task_id"]
                journal.bind(task_id)
            path = f"/v1/tasks/{task_id}"
            status = task_status(await client.get(path), expected_id=task_id)
            if not saved["dispatched"] and status["status"] not in TERMINAL:
                reply = await client.post(path + "/resume", params={"retry_model": "true"})
                task_status(reply, expected_id=task_id)
                journal.mark_dispatched()
            await capture(client, path, journal)
            if status["status"] in TERMINAL:
                journal.finish(status)
                return status
        except RetryRequest as exc:
            await asyncio.sleep(max(.1, exc.seconds))
        except httpx.TransportError:
            await asyncio.sleep(1)


async def run(journal, origin, bearer, wait_seconds):
    async with httpx.AsyncClient(base_url=origin, headers={"Authorization": "Bearer " + bearer},
                                 timeout=8, trust_env=False, follow_redirects=False) as client:
        return await asyncio.wait_for(follow(client, journal), timeout=wait_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", required=True, type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--question")
    inputs.add_argument("--spec", type=Path, help="JSON object matching the API task specification")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ipv6", action="store_true")
    parser.add_argument("--wait-seconds", type=float, default=60)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not math.isfinite(args.wait_seconds) or args.wait_seconds <= 0:
        parser.error("Use a valid service port and a positive, finite wait time.")
    token = os.environ.get("PROFILER_SESSION_TOKEN", "")
    if not SESSION_TOKEN.fullmatch(token):
        parser.error("Set PROFILER_SESSION_TOKEN to the service session token.")
    origin = f"http://{'[::1]' if args.ipv6 else '127.0.0.1'}:{args.port}"
    try:
        spec = None
        if args.spec is not None:
            spec = TaskSpec.model_validate_json(args.spec.read_bytes())
        elif args.question is not None:
            spec = TaskSpec(question=args.question)
        if spec is None and not args.journal.is_file():
            raise ClientError("Provide --question or --spec to start a new journal.")
        with closing(sqlite3.connect(args.journal, timeout=1)) as db:
            journal = Journal(db, origin, token, spec)
            try:
                result = asyncio.run(run(journal, origin, token, args.wait_seconds))
            except asyncio.TimeoutError:
                print(dump({"task_id": journal.task()["task_id"], "cursor": journal.cursor(), "pending": True}))
                return 3
            print(json.dumps({"task": result, "cursor": journal.cursor()}, allow_nan=False))
            return 0 if result["status"] in REUSABLE_RESULTS else 4
    except ClientError as exc:
        parser.exit(2, f"{exc}\n")
    except (OSError, ValueError, sqlite3.Error, SSEError):
        parser.exit(2, "Check the journal, task specification and local service response.\n")


if __name__ == "__main__":
    raise SystemExit(main())
