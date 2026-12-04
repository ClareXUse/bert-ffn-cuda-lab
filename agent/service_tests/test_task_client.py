import asyncio
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from agent.task_affinity import TASK_STORE_HEADER, TASK_STORE_ROUTE
from agent.task_client import ClientError, Journal, follow, run
from agent.task_store import TaskSpec, TaskStore


ORIGIN = "http://127.0.0.1:8765"


class TaskClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_failover_retries_lost_registration_on_the_same_store(self):
        with TemporaryDirectory() as folder, closing(sqlite3.connect(":memory:")) as db:
            store = TaskStore(Path(folder) / "tasks.sqlite")
            token = store.new_session()
            spec = TaskSpec(question="Find a registered result")
            journal = Journal(db, ORIGIN, token, spec)
            affinity = "a" * 64
            submitted = []

            def handler(request):
                path = request.url.path
                if path == TASK_STORE_ROUTE:
                    return httpx.Response(200, json={"affinity": affinity})
                self.assertEqual(request.headers[TASK_STORE_HEADER], affinity)
                if path == "/v1/tasks":
                    payload = json.loads(request.content)
                    submitted.append(payload["request_id"])
                    registered = store.create(token, spec, payload["request_id"])
                    if request.url.port == 8765:
                        raise httpx.ReadError("Response lost after committing the task", request=request)
                    return httpx.Response(201, json=registered)
                task = path.split("/")[3]
                if path.endswith("/resume"):
                    store.enqueue(token, task, 16)
                    return httpx.Response(202, json=store.cancel(token, task))
                if path.endswith("/events"):
                    _, events = store.event_page(token, task, int(request.headers["Last-Event-ID"]))
                    body = "".join(f"id: {row['id']}\nevent: {row['kind']}\ndata: {json.dumps(row)}\n\n" for row in events)
                    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
                return httpx.Response(200, json=store.status(token, task, include_event_receipt=True))

            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(base_url=ORIGIN, transport=transport) as primary, httpx.AsyncClient(
                base_url="http://127.0.0.1:8877", transport=transport,
            ) as standby:
                with patch("agent.task_client.asyncio.sleep", new=AsyncMock()):
                    final = await asyncio.wait_for(follow(primary, journal, fallback=standby), timeout=2)
            self.assertEqual(submitted, [journal.task()["request_id"]] * 2)
            self.assertEqual(journal.affinity(), affinity)
            self.assertEqual(final["status"], "cancelled")
            self.assertEqual(final["task_id"], journal.task()["task_id"])
            with closing(sqlite3.connect(store.path)) as tasks:
                self.assertEqual(tasks.execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 1)

    async def test_failover_refuses_unpinned_or_different_store(self):
        for preflight_passed, gateway_error in ((False, None), (True, None), (False, 503), (True, 504)):
            with self.subTest(preflight_passed=preflight_passed, gateway_error=gateway_error), closing(
                sqlite3.connect(":memory:"),
            ) as db:
                journal = Journal(db, ORIGIN, "a" * 43, TaskSpec(question="Local task only"))
                requests = []

                def handler(request):
                    requests.append((request.url.port, request.url.path))
                    if request.url.port == 8877:
                        self.assertEqual(request.url.path, TASK_STORE_ROUTE)
                        return httpx.Response(200, json={"affinity": "b" * 64})
                    if preflight_passed and request.url.path == TASK_STORE_ROUTE:
                        return httpx.Response(200, json={"affinity": "a" * 64})
                    if gateway_error:
                        return httpx.Response(gateway_error, text="Upstream unavailable", headers={"Retry-After": "10"})
                    raise httpx.ConnectError("Primary is unavailable", request=request)

                transport = httpx.MockTransport(handler)
                async with httpx.AsyncClient(base_url=ORIGIN, transport=transport) as primary, httpx.AsyncClient(
                    base_url="http://127.0.0.1:8877", transport=transport,
                ) as standby:
                    if preflight_passed:
                        with patch("agent.task_client.asyncio.sleep", new=AsyncMock()):
                            with self.assertRaisesRegex(ClientError, "different local task store"):
                                await asyncio.wait_for(follow(primary, journal, fallback=standby), timeout=2)
                        self.assertEqual(requests[-1], (8877, TASK_STORE_ROUTE))
                        self.assertEqual(journal.affinity(), "a" * 64)
                    else:
                        with self.assertRaises(asyncio.TimeoutError):
                            await asyncio.wait_for(follow(primary, journal, fallback=standby), timeout=.08)
                        self.assertEqual(requests, [(8765, TASK_STORE_ROUTE)])
                        self.assertIsNone(journal.affinity())
                    self.assertIsNone(journal.task()["task_id"])

    async def test_completed_status_requires_full_event_receipt_even_across_global_id_gaps(self):
        task_id = "b" * 32
        rows = [{"id": 3, "kind": "created", "detail": {}}, {"id": 8, "kind": "tool", "detail": {}},
                {"id": 12, "kind": "finished", "detail": {"status": "answered", "reason": "answered"}}]
        status = {"task_id": task_id, "status": "answered", "result": {"stop_reason": "answered"}}

        for failure in ("tail", "middle"):
            with self.subTest(failure=failure), closing(sqlite3.connect(":memory:")) as db:
                journal = Journal(db, ORIGIN, "a" * 43, TaskSpec(question="Recovered event log"))
                journal.bind(task_id)
                journal.mark_dispatched()
                cursors = []

                def handle(request):
                    if request.url.path.endswith("/events"):
                        cursor = int(request.headers["Last-Event-ID"])
                        cursors.append(cursor)
                        batch = [row for row in rows if row["id"] > cursor]
                        if len(cursors) == 1:
                            batch.pop(-1 if failure == "tail" else 1)
                        body = "".join(f"id: {row['id']}\nevent: {row['kind']}\ndata: {json.dumps(row)}\n\n" for row in batch)
                        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
                    self.assertEqual(request.url.params.get("include_event_receipt"), "true")
                    return httpx.Response(200, json={**status, "event_receipt": {"count": len(rows), "cursor": rows[-1]["id"]}})

                async with httpx.AsyncClient(base_url=ORIGIN, transport=httpx.MockTransport(handle)) as client:
                    final = await asyncio.wait_for(follow(client, journal), timeout=2)
                self.assertEqual(final, status)
                self.assertEqual(cursors, [0, 8] if failure == "tail" else [0, 0])
                self.assertEqual([json.loads(row[0]) for row in db.execute("SELECT payload FROM events ORDER BY id")], rows)
                self.assertEqual(journal.saved_result(journal.task()), status)
                with db:
                    db.execute("DELETE FROM events WHERE id = 8")
                self.assertIsNone(journal.saved_result(journal.task()))

    async def test_stream_failover_respects_backoff_on_both_gateways_and_keeps_shared_errors_local(self):
        task_id = "b" * 32
        for status, response_body, ports in (
            (429, {"json": {"error": {"code": "session_stream_full"}}}, [8765, 8877]),
            (503, {"json": {"error": {"code": "stream_full"}}}, [8765, 8877]),
            (503, {"text": "Proxy upstream unavailable"}, [8765, 8877]),
            (429, {"json": {"error": {"code": "rate_limited"}}}, [8765]),
            (503, {"json": {"error": {"code": "store_busy"}}}, [8765]),
            (429, {"json": {"error": {"code": ["session_stream_full"]}}}, [8765]),
        ):
            with self.subTest(status=status, body=response_body), closing(sqlite3.connect(":memory:")) as db:
                journal = Journal(db, ORIGIN, "a" * 43, TaskSpec(question="Read queued evidence"))
                journal.bind(task_id)
                journal.mark_dispatched()
                streams = []

                def handle(request):
                    if request.url.path == TASK_STORE_ROUTE:
                        return httpx.Response(200, json={"affinity": "a" * 64})
                    if request.url.path.endswith("/events"):
                        streams.append(request.url.port)
                        self.assertEqual(request.headers[TASK_STORE_HEADER], "a" * 64)
                        return httpx.Response(status, headers={"Retry-After": "10"}, **response_body)
                    return httpx.Response(200, json={"task_id": task_id, "status": "running"})

                transport = httpx.MockTransport(handle)
                async with httpx.AsyncClient(base_url=ORIGIN, transport=transport) as primary, httpx.AsyncClient(
                    base_url="http://127.0.0.1:8877", transport=transport,
                ) as standby:
                    with self.assertRaises(asyncio.TimeoutError):
                        await asyncio.wait_for(follow(primary, journal, fallback=standby), timeout=.2)
                self.assertEqual(streams, ports)
                self.assertIsNone(journal.task()["final"])

    async def test_persistently_missing_terminal_history_times_out_without_caching(self):
        task_id = "b" * 32

        def handle(request):
            if request.url.path.endswith("/events"):
                return httpx.Response(200, headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={"task_id": task_id, "status": "answered",
                                             "result": {"stop_reason": "answered"},
                                             "event_receipt": {"count": 2, "cursor": 9}})

        with closing(sqlite3.connect(":memory:")) as db:
            journal = Journal(db, ORIGIN, "a" * 43, TaskSpec(question="Recover an incomplete event log"))
            journal.bind(task_id)
            journal.mark_dispatched()
            async with httpx.AsyncClient(base_url=ORIGIN, transport=httpx.MockTransport(handle)) as client:
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(follow(client, journal), timeout=.2)
            self.assertIsNone(journal.task()["final"])

    async def test_lost_registration_response_and_sse_retry_reuse_ids(self):
        with TemporaryDirectory() as folder, closing(sqlite3.connect(":memory:")) as db:
            store = TaskStore(Path(folder) / "tasks.sqlite")
            token = store.new_session()
            journal = Journal(db, ORIGIN, token, TaskSpec(question="Saved client request"))
            task_id, submitted, dispatched, cursors = None, [], [], []

            def stream(status, rows, trailer=""):
                data = "".join(f"id: {event['id']}\nevent: {event['kind']}\ndata: {json.dumps(event)}\n\n"
                               for event in rows)
                return httpx.Response(status, text=data + trailer, headers={"content-type": "text/event-stream"})

            async def handle(request):
                nonlocal task_id
                if request.url.path == "/v1/tasks":
                    payload = json.loads(request.content)
                    submitted.append(payload["request_id"])
                    registered = store.create(token, TaskSpec.model_validate_json(json.dumps(payload["spec"])),
                                              payload["request_id"])
                    if task_id is None:
                        task_id = registered["task_id"]
                        raise httpx.ReadError("Response lost after registration committed", request=request)
                    self.assertEqual(task_id, registered["task_id"])
                    return httpx.Response(201, json=registered)
                if request.url.path.endswith("/resume"):
                    dispatched.append(request.url.path)
                    store.enqueue(token, task_id, 16)
                    if len(dispatched) == 1:
                        raise httpx.ReadError("Response lost after dispatch committed", request=request)
                    return httpx.Response(202, json={"task_id": task_id, "status": "queued", "scheduled": True})
                if request.url.path.endswith("/events"):
                    cursor = int(request.headers["Last-Event-ID"])
                    cursors.append(cursor)
                    if len(cursors) == 1:
                        return httpx.Response(503, headers={"Retry-After": "2"})
                    _, rows = store.event_page(token, task_id, cursor)
                    if len(cursors) == 2:
                        store.cancel(token, task_id)
                        return stream(200, rows, "retry: 2750\n\n")
                    return stream(200, rows)
                return httpx.Response(200, json=store.status(token, task_id))

            delays = []

            async def pause(seconds):
                delays.append(seconds)

            async with httpx.AsyncClient(base_url=ORIGIN, transport=httpx.MockTransport(handle)) as client:
                with patch("agent.task_client.asyncio.sleep", new=AsyncMock(side_effect=pause)):
                    result = await asyncio.wait_for(follow(client, journal), timeout=2)
            self.assertEqual(result["status"], "cancelled")
            self.assertEqual(len(submitted), 2)
            self.assertEqual(len(set(submitted)), 1)
            self.assertEqual(dispatched, [f"/v1/tasks/{task_id}/resume"] * 2)
            self.assertEqual(cursors, [0, 0, 3])
            self.assertEqual(delays, [1, 1, 2, 2.75])
            self.assertEqual(journal.cursor(), 5)
            self.assertEqual(journal.task()["task_id"], task_id)
            self.assertEqual(json.loads(journal.task()["final"]), result)

    async def test_journal_refuses_wrong_session_origin_and_event_content(self):
        with closing(sqlite3.connect(":memory:")) as db:
            token = "a" * 43
            journal = Journal(db, ORIGIN, token, TaskSpec(question="First request"))
            with self.assertRaisesRegex(ClientError, "different service origin or session"):
                Journal(db, ORIGIN, "b" * 43)
            with self.assertRaisesRegex(ClientError, "different service origin or session"):
                Journal(db, "http://127.0.0.1:8877", token)
            with self.assertRaisesRegex(ClientError, "different task specification"):
                Journal(db, ORIGIN, token, TaskSpec(question="Second request"))
            journal.record({"id": 7, "kind": "started"})
            journal.record({"id": 7, "kind": "started"})
            with self.assertRaisesRegex(ClientError, "reused with different content"):
                journal.record({"id": 7, "kind": "cancelled"})
            self.assertEqual(journal.cursor(), 7)

    async def test_total_wait_budget_preserves_events_when_stream_keeps_sending_bytes(self):
        class SlowStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'id: 1\nevent: started\ndata: {"id":1,"kind":"started"}\n\n'
                while True:
                    await asyncio.sleep(.01)
                    yield b": keepalive\n\n"

        task_id = "b" * 32

        def handle(request):
            if request.url.path.endswith("/events"):
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=SlowStream())
            return httpx.Response(200, json={"task_id": task_id, "status": "running"})

        with closing(sqlite3.connect(":memory:")) as db:
            token = "a" * 43
            journal = Journal(db, ORIGIN, token, TaskSpec(question="Slow response"))
            journal.bind(task_id)
            journal.mark_dispatched()
            client = httpx.AsyncClient(base_url=ORIGIN, transport=httpx.MockTransport(handle))
            with patch("agent.task_client.httpx.AsyncClient", return_value=client):
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(run(journal, ORIGIN, token, .08), timeout=1)
            self.assertEqual(journal.cursor(), 1)
            self.assertIsNone(journal.task()["final"])

    async def test_success_status_body_deadline_switches_to_verified_standby(self):
        class SlowBody(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'{"task_id":'
                await asyncio.Event().wait()

        task_id = "b" * 32
        terminal = {"task_id": task_id, "status": "answered", "result": {"stop_reason": "answered"}}
        finished = {"id": 5, "kind": "finished", "detail": {"status": "answered", "reason": "answered"}}
        calls = []

        def handle(request):
            port, path = request.url.port, request.url.path
            calls.append((port, path))
            if path == TASK_STORE_ROUTE:
                return httpx.Response(200, json={"affinity": "a" * 64})
            self.assertEqual(request.headers[TASK_STORE_HEADER], "a" * 64)
            if port == 8765:
                return httpx.Response(200, stream=SlowBody(), headers={"Content-Type": "application/json"})
            if path.endswith("/events"):
                self.assertEqual(request.headers["Last-Event-ID"], "2")
                return httpx.Response(200, text=f"id: 5\nevent: finished\ndata: {json.dumps(finished)}\n\n",
                                      headers={"Content-Type": "text/event-stream"})
            return httpx.Response(200, json={**terminal, "event_receipt": {"count": 2, "cursor": 5}})

        with closing(sqlite3.connect(":memory:")) as db:
            journal = Journal(db, ORIGIN, "a" * 43, TaskSpec(question="Follow the original task"))
            journal.bind(task_id)
            journal.mark_dispatched()
            journal.pin_affinity("a" * 64)
            journal.record({"id": 2, "kind": "started"})
            transport = httpx.MockTransport(handle)
            async with httpx.AsyncClient(base_url=ORIGIN, transport=transport) as primary, httpx.AsyncClient(
                base_url="http://127.0.0.1:8877", transport=transport,
            ) as standby:
                result = await asyncio.wait_for(follow(primary, journal, fallback=standby, gateway_seconds=.1), timeout=1)
            task_path = f"/v1/tasks/{task_id}"
            self.assertEqual(calls, [(8765, TASK_STORE_ROUTE), (8765, task_path), (8877, TASK_STORE_ROUTE),
                                     (8877, task_path), (8877, task_path + "/events")])
            self.assertEqual(result, terminal)
            self.assertEqual(journal.saved_result(journal.task()), terminal)
