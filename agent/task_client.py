"""Submit and follow one profiler task with a durable local event journal."""

import argparse
import asyncio
from contextlib import AsyncExitStack, closing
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

from .task_affinity import AFFINITY, TASK_STORE_HEADER, TASK_STORE_ROUTE
from .task_store import REUSABLE_RESULTS, TERMINAL, TaskSpec, dump


GATEWAY_HTTP = {502, 503, 504}
RETRY_HTTP = {429} | GATEWAY_HTTP
STREAM_CAPACITY = {(429, "session_stream_full"), (503, "stream_full")}
STATUSES = {"queued", "running"} | TERMINAL
TASK_ID = re.compile(r"[a-f0-9]{32}")
SESSION_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
EVENT_ID = re.compile(r"[0-9]{1,19}")
STREAM_WAIT_SECONDS = 4
MAX_GATEWAY_SECONDS = 6


class ClientError(ValueError):
    """A failed or inconsistent local client operation."""


class RetryRequest(Exception):
    def __init__(self, seconds, *, switch_gateway=False):
        self.seconds = seconds
        self.switch_gateway = switch_gateway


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
            CREATE TABLE IF NOT EXISTS terminal_receipt (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1), count INTEGER NOT NULL, cursor INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS task_store_affinity (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1), value TEXT NOT NULL
            );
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

    def affinity(self):
        row = self.db.execute("SELECT value FROM task_store_affinity WHERE singleton = 1").fetchone()
        return row[0] if row else None

    def pin_affinity(self, value):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO task_store_affinity VALUES (1,?)", (value,))
            if self.affinity() != value:
                raise ClientError("The gateway belongs to a different local task store.")

    def record(self, event):
        serialized = dump(event)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO events VALUES (?,?)", (event["id"], serialized))
            existing = self.db.execute("SELECT payload FROM events WHERE id = ?", (event["id"],)).fetchone()[0]
            if existing != serialized:
                raise ClientError("An event ID was reused with different content.")

    def saved_result(self, task):
        if task["final"] is None:
            return None
        status = json.loads(task["final"])
        receipt = self.db.execute("SELECT count, cursor FROM terminal_receipt WHERE singleton = 1").fetchone()
        return status if self.history_matches(status, receipt) else None

    def history_matches(self, status, receipt):
        cursor = receipt["cursor"] if receipt is not None else self.cursor()
        if receipt is not None:
            count, last = self.db.execute("SELECT COUNT(*), MAX(id) FROM events WHERE id <= ?", (cursor,)).fetchone()
            if (count, last) != (receipt["count"], cursor):
                return False
        reason = (status.get("result") or {}).get("stop_reason")
        for row in self.db.execute("SELECT payload FROM events WHERE id <= ? ORDER BY id DESC", (cursor,)):
            event = json.loads(row[0])
            if event["kind"] == "finished" and event.get("detail") == {"status": status["status"], "reason": reason}:
                return True
            if reason and status["status"] in {"failed", "cancelled"} and event["kind"] == reason:
                return True
        return False

    def finish(self, status, receipt):
        with self.db:
            if receipt is not None:
                self.db.execute("INSERT OR REPLACE INTO terminal_receipt VALUES (1,?,?)",
                                (receipt["count"], receipt["cursor"]))
            self.db.execute("UPDATE task SET final = ? WHERE singleton = 1", (dump(status),))


def is_json_response(response):
    media = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    return media == "application/json" or media.endswith("+json")


def check_response(response, *, stream_capacity=False):
    if response.status_code in RETRY_HTTP:
        delay = response.headers.get("retry-after", "")
        # Task API errors carry JSON. A proxy error page can be local to this gateway.
        switch_gateway = stream_capacity or (response.status_code in GATEWAY_HTTP and not is_json_response(response))
        raise RetryRequest(int(delay) if re.fullmatch(r"[0-9]{1,9}", delay) else 1,
                           switch_gateway=switch_gateway)
    if not response.is_success:
        raise ClientError(f"Service returned HTTP {response.status_code}.")


async def gateway_operation(operation, timeout):
    if timeout is None:
        return await operation
    try:
        return await asyncio.wait_for(operation, timeout)
    except asyncio.TimeoutError:
        raise RetryRequest(1, switch_gateway=True) from None


async def read_json(client, method, path, **options):
    async with client.stream(method, path, **options) as reply:
        check_response(reply)
        await reply.aread()
        return reply.json()


def task_status(data, expected_id=None):
    if (not isinstance(data, dict) or not isinstance(data.get("task_id"), str)
        or not TASK_ID.fullmatch(data["task_id"]) or type(data.get("status")) is not str
        or data["status"] not in STATUSES or (expected_id is not None and data["task_id"] != expected_id)):
        raise ClientError("The service returned an invalid task response.")
    return data


def event_receipt(status):
    if "event_receipt" not in status:
        return None
    receipt = status.pop("event_receipt")
    if (status["status"] not in TERMINAL or not isinstance(receipt, dict) or set(receipt) != {"count", "cursor"}
            or any(type(value) is not int for value in receipt.values())
            or not 1 <= receipt["count"] <= receipt["cursor"] < 2**63):
        raise ClientError("The service returned an invalid terminal event receipt.")
    return receipt


async def stream_capacity_error(response):
    if response.status_code not in (429, 503) or not is_json_response(response):
        return False
    body = bytearray()
    async for chunk in response.aiter_bytes():
        if len(body) + len(chunk) > 4096:
            return False
        body.extend(chunk)
    try:
        data = json.loads(body)
    except ValueError:
        return False
    error = data.get("error") if isinstance(data, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    return isinstance(code, str) and (response.status_code, code) in STREAM_CAPACITY


async def capture(client, path, journal, *, after=None, allow_failover=False, wait_seconds=STREAM_WAIT_SECONDS):
    cursor = journal.cursor() if after is None else after
    async with aconnect_sse(client, "GET", path + "/events", params={"wait_seconds": wait_seconds},
                             headers={"Last-Event-ID": str(cursor)}) as stream:
        limited = allow_failover and await stream_capacity_error(stream.response)
        check_response(stream.response, stream_capacity=limited)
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


async def check_store(client, journal, timeout):
    data = await gateway_operation(read_json(client, "GET", TASK_STORE_ROUTE), timeout)
    value = data.get("affinity") if isinstance(data, dict) else None
    if not isinstance(value, str) or not AFFINITY.fullmatch(value):
        raise ClientError("The gateway returned an invalid task store identity.")
    journal.pin_affinity(value)
    client.headers[TASK_STORE_HEADER] = value


async def follow(client, journal, *, fallback=None, gateway_seconds=None):
    primary = client
    loop = asyncio.get_running_loop()
    gateway_retry_at = {}
    # Leave time for the stream to close normally after the server's long poll.
    stream_wait = STREAM_WAIT_SECONDS if gateway_seconds is None else min(
        STREAM_WAIT_SECONDS, max(.1, gateway_seconds * .75))
    while True:
        saved = journal.task()
        if final := journal.saved_result(saved):
            return final
        delay = gateway_retry_at.get(client, 0) - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
        try:
            timeout = gateway_seconds if journal.affinity() is not None else None
            if (fallback is not None or journal.affinity() is not None) and TASK_STORE_HEADER not in client.headers:
                await check_store(client, journal, timeout)
                timeout = gateway_seconds
            task_id = saved["task_id"]
            if task_id is None:
                registered = await gateway_operation(read_json(client, "POST", "/v1/tasks",
                    json={"request_id": saved["request_id"], "spec": json.loads(saved["spec"])}), timeout)
                task_id = task_status(registered)["task_id"]
                journal.bind(task_id)
            path = f"/v1/tasks/{task_id}"
            data = await gateway_operation(read_json(client, "GET", path, params={"include_event_receipt": "true"}), timeout)
            status = task_status(data, expected_id=task_id)
            receipt = event_receipt(status)
            if not saved["dispatched"] and status["status"] not in TERMINAL:
                dispatched = await gateway_operation(read_json(
                    client, "POST", path + "/resume", params={"retry_model": "true"}), timeout)
                task_status(dispatched, expected_id=task_id)
                journal.mark_dispatched()
            terminal = status["status"] in TERMINAL
            if not terminal or not journal.history_matches(status, receipt):
                await gateway_operation(capture(client, path, journal, allow_failover=fallback is not None,
                                                wait_seconds=stream_wait), timeout)
            if terminal:
                if receipt and journal.cursor() >= receipt["cursor"] and not journal.history_matches(status, receipt):
                    await gateway_operation(capture(client, path, journal, after=0,
                                                    allow_failover=fallback is not None, wait_seconds=stream_wait), timeout)
                if journal.history_matches(status, receipt):
                    journal.finish(status, receipt)
                    return status
                await asyncio.sleep(.1)
        except RetryRequest as exc:
            delay = max(.1, exc.seconds)
            if exc.switch_gateway and fallback is not None and journal.affinity() is not None:
                gateway_retry_at[client] = loop.time() + delay
                other = fallback if client is primary else primary
                if gateway_retry_at.get(other, 0) < gateway_retry_at[client]:
                    client = other
                    client.headers.pop(TASK_STORE_HEADER, None)
            else:
                await asyncio.sleep(delay)
        except httpx.TransportError:
            if fallback is not None and journal.affinity() is not None:
                client = fallback if client is primary else primary
                client.headers.pop(TASK_STORE_HEADER, None)
            await asyncio.sleep(1)


async def run(journal, origin, bearer, wait_seconds, *, fallback_origin=None):
    async with AsyncExitStack() as stack:
        options = {"headers": {"Authorization": "Bearer " + bearer}, "timeout": 8,
                   "trust_env": False, "follow_redirects": False}
        client = await stack.enter_async_context(httpx.AsyncClient(base_url=origin, **options))
        fallback = (await stack.enter_async_context(httpx.AsyncClient(base_url=fallback_origin, **options))
                    if fallback_origin is not None else None)
        gateway_seconds = min(MAX_GATEWAY_SECONDS, wait_seconds / 3) if fallback is not None else None
        return await asyncio.wait_for(follow(client, journal, fallback=fallback,
                                            gateway_seconds=gateway_seconds), timeout=wait_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", required=True, type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--question")
    inputs.add_argument("--spec", type=Path, help="JSON object matching the API task specification")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fallback-port", type=int, help="Another loopback gateway using the same local task store")
    parser.add_argument("--ipv6", action="store_true")
    parser.add_argument("--wait-seconds", type=float, default=60)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not math.isfinite(args.wait_seconds) or args.wait_seconds <= 0:
        parser.error("Use a valid service port and a positive, finite wait time.")
    if args.fallback_port is not None and (not 1 <= args.fallback_port <= 65535 or args.fallback_port == args.port):
        parser.error("Use a valid fallback port distinct from the primary port.")
    token = os.environ.get("PROFILER_SESSION_TOKEN", "")
    if not SESSION_TOKEN.fullmatch(token):
        parser.error("Set PROFILER_SESSION_TOKEN to the service session token.")
    host = "[::1]" if args.ipv6 else "127.0.0.1"
    origin = f"http://{host}:{args.port}"
    fallback_origin = f"http://{host}:{args.fallback_port}" if args.fallback_port is not None else None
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
                result = asyncio.run(run(journal, origin, token, args.wait_seconds, fallback_origin=fallback_origin))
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
