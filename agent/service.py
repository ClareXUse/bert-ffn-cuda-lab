"""Loopback HTTP, SSE and MCP entry point for the profiler agent."""

import argparse
import asyncio
from collections import OrderedDict, deque
from contextlib import ExitStack, asynccontextmanager, nullcontext
from functools import partial
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Annotated
from weakref import WeakValueDictionary

import anyio
from fastapi import FastAPI, Header, Query, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPBearer
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.datastructures import Headers
from starlette.routing import Mount
import uvicorn

from .evidence import EvidenceError, EvidenceRequest
from .http_metrics import RequestMetrics
from .local_lock import FileLockBusy, FileLockUnavailable, exclusive_file_lock
from .observability import error_code, OUTCOMES
from .ollama_local import ModelFailure, add_model_port
from .queue_preflight import assess
from .readiness import Readiness
from .scheduler_metrics import read_queue, render_scheduler
from .span_files import SegmentedSpans
from .task_affinity import TASK_STORE_HEADER, TASK_STORE_ROUTE, task_store_affinity
from .runtime import ToolTransport
from .runtime_tools import ToolResult, failure, schemas, validate_call
from .task_store import (
    ADMISSION_PAUSED, QUEUE_WAIT_TIMEOUT, STORE_RETRYABLE, TERMINAL, StoredOwner, TaskError, TaskSpec, TaskStore, hash_value,
)
from .tasks import run_local, source_snapshot
from .telemetry import REQUEST_ROUTES, active, capture_trace_parent, http_failure_code, phase, telemetry_file
from .tool_workers import ToolWorkers

LOG = logging.getLogger(__name__)
MAX_BODY = 16 * 1024
TOOL_SLOTS = 4
STREAM_SLOTS = 16
QUEUE_LIMIT = 16
QUEUE_POLICIES = ("fifo", "session-round-robin")
TASK_LEASE_SECONDS = 12
TASK_HEARTBEAT_SECONDS = 2
DISPATCH_FALLBACK_SECONDS = .5
EVENT_FALLBACK_SECONDS = 1
HOSTS = ["127.0.0.1", "localhost", "[::1]"]
HOST = re.compile(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?", re.ASCII)
AUTH = re.compile(r"Bearer ([a-zA-Z0-9_-]{43})", re.IGNORECASE | re.ASCII)
BEARER = HTTPBearer(auto_error=False, scheme_name="SessionToken")
SESSION = "/v1/sessions"
ERROR_STATUS = {
    "unauthorized": 401, "not_found": 404, "unknown_tool": 404,
    "idempotency_conflict": 409, "already_running": 409,
    "invalid_arguments": 422, "invalid_request": 422, "invalid_cursor": 422, "session_queue_full": 429,
    "worker_busy": 503, "store_busy": 503, "store_unavailable": 503, "queue_full": 503, ADMISSION_PAUSED: 503,
    "tool_busy": 503, "tool_failed": 503, "tool_timeout": 504,
    "stream_full": 503, "session_stream_full": 429,
    "unknown_evidence": 404,
}


class ErrorResponse(JSONResponse):
    def __init__(self, code, message, *, status_code, headers):
        super().__init__({"error": {"code": code, "message": message}}, status_code=status_code, headers=headers)
        self.failure_code = http_failure_code(code)

    async def __call__(self, scope, receive, send):
        scope.setdefault("state", {})["failure_code"] = self.failure_code
        await super().__call__(scope, receive, send)


def error_response(code, message, *, status=None, headers=None):
    if code == "unauthorized":
        headers = {"WWW-Authenticate": "Bearer"}
    elif code in STORE_RETRYABLE | {ADMISSION_PAUSED, "worker_busy", "queue_full", "session_queue_full", "stream_full", "session_stream_full"}:
        headers = {"Retry-After": "1"}
    return ErrorResponse(code, message, status_code=status or ERROR_STATUS.get(code, 422), headers=headers)


class RequestTelemetry:
    def __init__(self, app, prometheus=None):
        self.app = app
        self.prometheus = prometheus

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or (self.prometheus is None and not active()):
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        if self.prometheus is not None and path == "/metrics":
            await self.app(scope, receive, send)
            return
        task_path = re.fullmatch(r"/v1/tasks/[^/]+(?:/(events|cancel|resume))?", path)
        if task_path:
            route = "/v1/tasks/{id}" + ("/" + task_path[1] if task_path[1] else "")
        elif path.startswith("/v1/tools/"):
            route = "/v1/tools/{name}"
        elif path in REQUEST_ROUTES or path == TASK_STORE_ROUTE:
            route = path
        else:
            route = "unmatched"
        method = scope["method"]
        method = method if method in {"GET", "POST", "DELETE"} else "other"
        started = time.perf_counter()
        if self.prometheus is not None:
            self.prometheus.begin(route)
        with phase("service.request", {"route": route, "method": method}) as metrics:
            async def observe_response(message):
                if message["type"] == "http.response.start":
                    status = message["status"]
                    elapsed = time.perf_counter() - started
                    metrics["http_status"] = status
                    metrics["response_start_ms"] = round(elapsed * 1000, 6)
                    if (after := scope.get("state", {}).get("event_after")) is not None:
                        metrics["event_after"] = after
                    reason = None
                    if status >= 400:
                        metrics["error"] = "http_response"
                        if code := scope.get("state", {}).get("failure_code"):
                            metrics["failure_code"] = code
                        reason = metrics.get("failure_code", "unclassified")
                    if self.prometheus is not None:
                        self.prometheus.headers(route, method, str(status), reason, elapsed)
                await send(message)

            try:
                await self.app(scope, receive, observe_response)
            finally:
                if self.prometheus is not None:
                    self.prometheus.finish(route, method, "http_status" in metrics, time.perf_counter() - started)


class RequestGate:
    def __init__(self, app, store, request_limit):
        self.app = app
        self.store = store
        self.request_limit = request_limit
        self.shared_limit = 4 * request_limit
        self.buckets = {}
        self.known_credentials = OrderedDict()

    def prune(self, now):
        for old in list(self.buckets):
            if self.buckets[old][-1] <= now - 60:
                del self.buckets[old]

    def retry_after(self, key, limit, now):
        times = self.buckets.get(key)
        if times is None:
            return None
        while times and times[0] <= now - 60:
            times.popleft()
        if len(times) >= limit:
            return max(1, math.ceil(times[0] + 60 - now))
        if not times:
            del self.buckets[key]
        return None

    def charge(self, key, now):
        self.buckets.setdefault(key, deque()).append(now)

    def verified_limit(self, owner, now):
        session = self.retry_after(owner, self.request_limit, now)
        ingress = self.retry_after("ingress", self.shared_limit, now)
        if session is not None and (ingress is None or session >= ingress):
            return "rate_limited", session
        if ingress is not None:
            return "ingress_rate_limited", ingress
        return None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def respond(code, message, **kwargs):
            await error_response(code, message, **kwargs)(scope, receive, send)

        async def limited(code, retry):
            await respond(code, "Retry after the request limit resets", status=429,
                          headers={"Retry-After": str(retry)})

        headers = Headers(scope=scope)
        host = headers.get("host", "")
        origin = headers.get("origin")
        if not HOST.fullmatch(host) or (origin is not None and origin != f"http://{host}"):
            await respond("forbidden_origin", "Use the local service origin", status=403)
            return

        path = scope["path"]
        mint = path == SESSION and scope["method"] == "POST"
        protected = (path.startswith("/v1/") and not mint) or path == "/mcp" or path.startswith("/mcp/")
        if protected or mint:
            now = time.monotonic()
            self.prune(now)
        if mint:
            if retry := self.retry_after("mint", 12, now):
                await limited("rate_limited", retry)
                return
            self.charge("mint", now)
        if protected:
            match = AUTH.fullmatch(headers.get("authorization", ""))
            if not match:
                await respond("unauthorized", "A valid session credential is required")
                return
            bearer = match[1]
            fingerprint = hash_value(bearer)
            known_owner = self.known_credentials.get(fingerprint)
            if known_owner is None:
                if retry := self.retry_after("credentials", self.shared_limit, now):
                    await limited("auth_rate_limited", retry)
                    return
                self.charge("credentials", now)
            elif rejection := self.verified_limit(known_owner, now):
                await limited(*rejection)
                return
            try:
                owner = await anyio.to_thread.run_sync(self.store.authenticate, bearer)
            except TaskError as exc:
                if exc.code == "unauthorized":
                    self.known_credentials.pop(fingerprint, None)
                await respond(exc.code, str(exc))
                return
            now = time.monotonic()
            if rejection := self.verified_limit(owner, now):
                await limited(*rejection)
                return
            self.charge(owner, now)
            self.charge("ingress", now)
            # This cache can reject a saturated session early; accepted requests still check SQLite.
            self.known_credentials[fingerprint] = owner
            self.known_credentials.move_to_end(fingerprint)
            if len(self.known_credentials) > self.shared_limit:
                self.known_credentials.popitem(last=False)
            scope.setdefault("state", {}).update(bearer=bearer, owner=owner)
            affinities = headers.getlist(TASK_STORE_HEADER)
            if path == TASK_STORE_ROUTE or affinities:
                try:
                    affinity = task_store_affinity(self.store.path, owner)
                except OSError:
                    await respond("store_unavailable", "The local task store identity is unavailable")
                    return
                if affinities and affinities != [affinity]:
                    await respond("task_store_mismatch", "The request belongs to another local task store", status=409)
                    return
                scope["state"]["task_store_affinity"] = affinity

        if scope["method"] == "POST":
            length = headers.get("content-length")
            if length is not None and not re.fullmatch(r"[0-9]{1,20}", length):
                await respond("invalid_request", "Invalid Content-Length")
                return
            if length is not None and int(length) > MAX_BODY:
                await respond("body_too_large", "Request body exceeds 16 KiB", status=413)
                return
            body = bytearray()
            try:
                with anyio.fail_after(5):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        chunk = message.get("body", b"")
                        if len(body) + len(chunk) > MAX_BODY:
                            await respond("body_too_large", "Request body exceeds 16 KiB", status=413)
                            return
                        body.extend(chunk)
                        if not message.get("more_body"):
                            break
            except TimeoutError:
                await respond("body_timeout", "Request body deadline exceeded", status=408)
                return

            async def replay():
                nonlocal body
                if body is None:
                    return await receive()
                payload, body = bytes(body), None
                return {"type": "http.request", "body": payload, "more_body": False}

            await self.app(scope, replay, send)
            return
        await self.app(scope, receive, send)


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    request_id: str = Field(min_length=1, max_length=128)
    spec: TaskSpec

    @field_validator("spec", mode="before")
    @classmethod
    def validate_spec(cls, value):
        if isinstance(value, dict):
            return TaskSpec.model_validate_json(json.dumps(value))
        return value


class EventSlots:
    """Track stream admission on the service event loop without waiting."""

    def __init__(self, session_limit):
        self.session_limit = session_limit
        self.open = 0
        self.sessions = {}

    def acquire(self, owner):
        count = self.sessions.get(owner, 0)
        if self.session_limit and count >= self.session_limit:
            return "session_stream_full"
        if self.open >= STREAM_SLOTS:
            return "stream_full"
        self.open += 1
        self.sessions[owner] = count + 1
        return None

    def release(self, owner):
        self.open -= 1
        if self.sessions[owner] == 1:
            del self.sessions[owner]
        else:
            self.sessions[owner] -= 1


class EventStream(StreamingResponse):
    def __init__(self, content, slots):
        super().__init__(content, media_type="text/event-stream",
                         headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        self.slots = slots

    async def __call__(self, scope, receive, send):
        owner = scope["state"]["owner"]
        if code := self.slots.acquire(owner):
            message = ("This session's event stream slots are busy; retry shortly" if code == "session_stream_full"
                       else "All event stream slots are busy; retry shortly")
            response = error_response(code, message)
            await response(scope, receive, send)
            return
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.slots.release(owner)


class TaskEventSignal:
    def __init__(self):
        self.changed = asyncio.Event()

    def notify(self):
        previous = self.changed
        self.changed = asyncio.Event()
        previous.set()


def create_app(store, transport, run_task, *, request_limit=120, stream_seconds=30, reuse_tool_workers=False,
               run_evidence_task=None, session_queue_limit=0, session_stream_limit=0, queue_policy="fifo", readiness=None,
               expose_metrics=False, gateway_only=False, model_slot_file=None):
    workers = {}
    lanes = {}
    dispatch_lock = asyncio.Lock()
    queue_changed = asyncio.Event()
    stopping = False
    dispatcher = None
    tool_slots = anyio.CapacityLimiter(TOOL_SLOTS)
    tool_pool = ToolWorkers(transport.command, TOOL_SLOTS) if reuse_tool_workers else None
    stream_slots = EventSlots(session_stream_limit)
    task_signals = WeakValueDictionary()
    mcp_server = Server("bert-ffn-profiler", version="1.0.0")
    definitions = (item["function"] for item in schemas())
    tool_list = [types.Tool(name=t["name"], description=t["description"], inputSchema=t["parameters"])
                 for t in definitions]

    async def invoke_tool(name, arguments):
        request = validate_call(name, arguments)
        if isinstance(request, ToolResult):
            return request
        try:
            tool_slots.acquire_nowait()
        except anyio.WouldBlock:
            return failure("tool_busy", "All tool slots are busy; retry shortly")
        try:
            if tool_pool is not None:
                return await tool_pool.invoke(name, request.model_dump(exclude_none=True), 8)
            return await anyio.to_thread.run_sync(transport.invoke, name, request.model_dump(exclude_none=True), 8)
        finally:
            tool_slots.release()

    @mcp_server.list_tools()
    async def list_tools():
        return tool_list

    @mcp_server.call_tool(validate_input=False)
    async def mcp_tool(name, arguments):
        result = await invoke_tool(name, arguments)
        return types.CallToolResult(content=[types.TextContent(type="text", text=result.model_dump_json())],
                                    structuredContent=result.model_dump(mode="json"), isError=result.status == "error")

    manager = StreamableHTTPSessionManager(
        mcp_server, stateless=True, json_response=True, max_request_body_size=MAX_BODY,
        security_settings=TransportSecuritySettings(allowed_hosts=[*HOSTS, *(h + ":*" for h in HOSTS)],
                                                     allowed_origins=["http://" + h for h in HOSTS] +
                                                     ["http://" + h + ":*" for h in HOSTS]))

    @asynccontextmanager
    async def lifespan(app):
        nonlocal stopping, dispatcher, dispatch_lock, queue_changed
        dispatch_lock, queue_changed = asyncio.Lock(), asyncio.Event()
        loop = asyncio.get_running_loop()

        def notify_tasks(task_ids):
            for task_id in task_ids:
                if signal := task_signals.get(task_id):
                    signal.notify()

        def task_events_committed(task_ids):
            try:
                loop.call_soon_threadsafe(notify_tasks, task_ids)
            except RuntimeError:
                if not loop.is_closed():
                    raise

        async with manager.run(), (tool_pool if tool_pool is not None else nullcontext()):
            stopping = False
            store.event_listener = task_events_committed
            if not gateway_only:
                dispatcher = asyncio.create_task(dispatch_queue())
            try:
                yield
            finally:
                stopping = True
                queue_changed.set()
                try:
                    if dispatcher is not None:
                        await dispatcher
                    if workers:
                        await asyncio.gather(*workers.values(), return_exceptions=True)
                finally:
                    store.event_listener = None
                    dispatcher = None

    app = FastAPI(title="BERT FFN Profiler Agent", version="1.0.0", lifespan=lifespan,
                  docs_url=None, redoc_url=None)
    app.add_middleware(RequestGate, store=store, request_limit=request_limit)
    prometheus = RequestMetrics() if expose_metrics else None
    app.add_middleware(RequestTelemetry, prometheus=prometheus)
    app.router.routes.append(Mount("/mcp", app=manager.handle_request))

    def session(request: Request, _credentials=Security(BEARER)):
        return request.state.bearer

    Session = Annotated[str, Security(session)]

    @app.exception_handler(TaskError)
    async def task_error(request, exc):
        return error_response(exc.code, str(exc))

    @app.exception_handler(RequestValidationError)
    async def bad_request(request, exc):
        return error_response("invalid_request", "Request does not match the endpoint schema")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    if prometheus is not None:
        metrics_reads = anyio.CapacityLimiter(1)

        @app.get("/metrics", include_in_schema=False)
        async def scrape_metrics():
            scheduler = ""
            if not gateway_only:
                snapshot = await anyio.to_thread.run_sync(read_queue, store.path, store.clock, limiter=metrics_reads)
                scheduler = render_scheduler(snapshot, dispatcher_running=bool(dispatcher and not dispatcher.done() and not stopping),
                                             lanes=lanes, capacity=QUEUE_LIMIT)
            return Response(prometheus.render() + scheduler, headers={
                "Content-Type": "text/plain; version=0.0.4; charset=utf-8", "Cache-Control": "no-store",
            })

    if readiness is not None:
        async def readiness_response(request, *, include_model):
            checks = await readiness.check(include_model=include_model)
            if dispatcher is not None and dispatcher.done():
                checks = {**checks, "task_store": {"status": "unavailable", "code": "dispatcher_stopped"}}
            ready = all(check["status"] == "ready" for check in checks.values())
            headers = {"Cache-Control": "no-store"}
            if not ready:
                request.state.failure_code = "dependency_unavailable"
                headers["Retry-After"] = "1"
            return JSONResponse({"status": "ready" if ready else "unavailable", "checks": checks},
                                status_code=200 if ready else 503, headers=headers)

        @app.get("/ready")
        async def evidence_ready(request: Request):
            return await readiness_response(request, include_model=False)

        @app.get("/ready/model")
        async def model_ready(request: Request):
            return await readiness_response(request, include_model=True)

    @app.post(SESSION, status_code=201, description="Create a loopback session. Save the token securely.")
    def new_session():
        return JSONResponse({"token": store.new_session()}, status_code=201, headers={"Cache-Control": "no-store"})

    @app.get(TASK_STORE_ROUTE, description="Check whether an authenticated session uses the same local task store.")
    def task_store_identity(request: Request, token: Session):
        return JSONResponse({"affinity": request.state.task_store_affinity}, headers={"Cache-Control": "no-store"})

    @app.post("/v1/tasks", status_code=201, description="Register a task without starting the model.")
    def create_task(payload: Submission, token: Session):
        return store.create(token, payload.spec, payload.request_id)

    @app.get("/v1/tasks/{task_id}", description="Read task status and optionally its terminal event count and cursor.")
    def get_task(task_id: str, token: Session, include_event_receipt: bool = False):
        if include_event_receipt:
            return store.status(token, task_id, include_event_receipt=True)
        return store.status(token, task_id)

    @app.post("/v1/tasks/{task_id}/cancel")
    async def cancel(task_id: str, token: Session):
        result = await anyio.to_thread.run_sync(store.cancel, token, task_id)
        queue_changed.set()
        return result

    async def run_worker(token, task_id, lane, runner):
        trace_parent = token.trace_parent if isinstance(token, StoredOwner) else None
        with phase("agent.task", {"task.id": task_id, "lane": lane}, trace_parent=trace_parent) as metrics:
            try:
                for attempt in range(2):
                    try:
                        completed = await anyio.to_thread.run_sync(runner, token, task_id)
                        break
                    except TaskError as exc:
                        if exc.code not in STORE_RETRYABLE or attempt:
                            raise
                        current = await anyio.to_thread.run_sync(store.status, token, task_id)
                        if current["status"] != "queued":
                            raise
                        metrics["store_retries"] = 1
                        await asyncio.sleep(.1)
                if completed and isinstance(completed.get("result"), dict):
                    result = completed["result"]
                    reason = result["stop_reason"]
                    metrics["stop_reason"] = reason if reason in OUTCOMES or reason == QUEUE_WAIT_TIMEOUT else error_code(reason)
                    if completed["status"] == "failed" or result.get("retryable") is True:
                        metrics["error"] = metrics["stop_reason"]
            except (TaskError, ModelFailure) as exc:
                metrics["error"] = error_code(exc.code)
                try:
                    await anyio.to_thread.run_sync(store.worker_error, token, task_id, exc.code)
                except TaskError as write_error:
                    if write_error.code not in STORE_RETRYABLE:
                        raise
                    LOG.warning("Task store unavailable while recording worker failure (task %s)", task_id)
            except Exception as exc:
                metrics["error"] = "worker_failed"
                LOG.error("Profiler worker failed with %s", type(exc).__name__)
                await anyio.to_thread.run_sync(store.worker_error, token, task_id, "worker_failed")

    def start_worker(token, task_id, lane, runner):
        with ExitStack() as reservation:
            if lane == "model" and model_slot_file is not None:
                try:
                    reservation.enter_context(exclusive_file_lock(model_slot_file))
                except FileLockBusy:
                    return False
            worker_reservation = reservation.pop_all()
            try:
                worker = asyncio.create_task(run_worker(token, task_id, lane, runner))
            except BaseException:
                worker_reservation.close()
                raise

            def release_worker(_):
                try:
                    worker_reservation.close()
                finally:
                    workers.pop(task_id, None)
                    lanes.pop(lane, None)
                    queue_changed.set()

            worker.add_done_callback(release_worker)
            workers[task_id] = worker
            lanes[lane] = task_id
        return True

    async def pending_worker(select):
        try:
            item = await anyio.to_thread.run_sync(select)
        except TaskError as exc:
            if exc.code not in STORE_RETRYABLE:
                raise
            return None
        if item and not stopping:
            owner, task_id, lease_until = item
            if task_id not in workers and (lease_until is None or lease_until <= store.clock()):
                return owner, task_id

    async def dispatch_queue():
        while not stopping:
            queue_changed.clear()
            deadline = None
            try:
                _, deadline = await anyio.to_thread.run_sync(store.sweep_queue_expirations)
            except TaskError as exc:
                if exc.code not in STORE_RETRYABLE:
                    raise
            async with dispatch_lock:
                shared_slot_busy = False
                if "model" not in lanes and not stopping:
                    evidence_task = lanes.get("evidence")
                    select = store.pending_dispatch
                    if queue_policy == "session-round-robin":
                        select = partial(store.pending_session_dispatch, evidence_task)
                    elif evidence_task is not None:
                        select = partial(store.pending_dispatch, evidence_task=evidence_task)
                    if pending := await pending_worker(select):
                        shared_slot_busy = not start_worker(*pending, "model", run_task)
                if (run_evidence_task is not None and ("model" in lanes or shared_slot_busy)
                        and "evidence" not in lanes and not stopping):
                    pending = await pending_worker(partial(store.pending_evidence, lanes.get("model")))
                    if pending and ("model" in lanes or shared_slot_busy):
                        start_worker(*pending, "evidence", run_evidence_task)
            wait = DISPATCH_FALLBACK_SECONDS
            if deadline is not None:
                wait = min(wait, max(0, deadline - store.clock()))
            with anyio.move_on_after(wait):
                await queue_changed.wait()

    @app.post("/v1/tasks/{task_id}/resume", status_code=202,
              description="Request durable dispatch with an optional queue wait limit, or try immediate dispatch.")
    async def resume(task_id: str, token: Session, queued: bool = True,
                     queue_wait_seconds: Annotated[float | None, Query(ge=.1, le=300)] = None,
                     retry_model: bool = False):
        if not queued and (queue_wait_seconds is not None or retry_model):
            raise TaskError("invalid_request", "Queue wait limits and automatic model retries require queued dispatch")
        async with dispatch_lock:
            current = await anyio.to_thread.run_sync(store.status, token, task_id)
            if gateway_only and not queued:
                raise TaskError("invalid_request", "This API gateway only supports queued dispatch")
            if task_id in workers:
                return {"task_id": task_id, "status": current["status"], "scheduled": True}
            if queued and current["status"] not in TERMINAL:
                enqueue = partial(store.enqueue, token, task_id, QUEUE_LIMIT,
                                  evidence_worker=run_evidence_task is not None, queue_wait_seconds=queue_wait_seconds,
                                  session_limit=session_queue_limit, retry_model=retry_model, trace_parent=capture_trace_parent())
                status, scheduled = await anyio.to_thread.run_sync(enqueue)
                queue_changed.set()
                return {"task_id": task_id, "status": status, "scheduled": scheduled}
            if gateway_only or current["status"] in {"failed", "cancelled"}:
                return {"task_id": task_id, "status": current["status"], "scheduled": False}
            if current["status"] not in TERMINAL:
                await anyio.to_thread.run_sync(store.require_admission_open)
            pending = partial(store.pending_dispatch, include_waiting=True)
            if workers or await anyio.to_thread.run_sync(pending) is not None:
                raise TaskError("worker_busy", "The model worker is busy; retry shortly")
            try:
                if not start_worker(token, task_id, "model", run_task):
                    raise TaskError("worker_busy", "The shared model slot is busy; retry shortly")
            except FileLockUnavailable:
                LOG.exception("The shared model slot file is unavailable")
                raise TaskError("worker_busy", "The shared model slot is unavailable; retry shortly") from None
            return {"task_id": task_id, "status": current["status"], "scheduled": True}

    @app.get("/v1/tasks/{task_id}/events", response_class=StreamingResponse,
             responses={200: {"content": {"text/event-stream": {}}},
                        429: {"description": "Session stream quota or request rate exceeded"},
                        503: {"description": "Global event stream slots are busy"}},
             description="Follow task events. On disconnect send the last received ID in Last-Event-ID.")
    async def events(task_id: str, token: Session, request: Request, last_event_id: Annotated[str | None, Header()] = None,
                     wait_seconds: Annotated[float | None, Query(ge=.1, le=30)] = None):
        if last_event_id is not None and (not re.fullmatch(r"[0-9]{1,19}", last_event_id)
                                          or int(last_event_id) >= 2**63):
            raise TaskError("invalid_cursor", "Last-Event-ID must be a nonnegative event ID")
        after = int(last_event_id or 0)
        signal = task_signals.get(task_id)
        if signal is None:
            signal = task_signals[task_id] = TaskEventSignal()
        first_signal = signal.changed
        first_page = await anyio.to_thread.run_sync(store.event_page, token, task_id, after)
        request.state.event_after = after

        async def stream():
            cursor = after
            observed = first_signal
            status, page = first_page
            window = stream_seconds if wait_seconds is None else min(stream_seconds, wait_seconds)
            deadline = time.monotonic() + window
            heartbeat = time.monotonic() + 8
            while True:
                for event in page:
                    cursor = event["id"]
                    yield f"id: {cursor}\nevent: {event['kind']}\ndata: {json.dumps(event)}\n\n"
                if time.monotonic() >= deadline:
                    break
                if len(page) < 128:
                    if status in TERMINAL:
                        break
                    if time.monotonic() >= heartbeat:
                        yield ": keepalive\n\n"
                        heartbeat = time.monotonic() + 8
                    with anyio.move_on_after(min(EVENT_FALLBACK_SECONDS, max(0, deadline - time.monotonic()))):
                        await observed.wait()
                    if time.monotonic() >= deadline:
                        break
                observed = signal.changed
                try:
                    status, page = await anyio.to_thread.run_sync(store.event_page, token, task_id, cursor)
                except TaskError as exc:
                    if exc.code not in STORE_RETRYABLE:
                        raise
                    yield "retry: 1000\n\n"
                    return

        return EventStream(stream(), stream_slots)

    async def http_tool(name, arguments):
        result = await invoke_tool(name, arguments)
        if result.status == "error":
            return error_response(result.error.code, result.error.message)
        return result

    @app.post("/v1/tools/{name}", response_model=ToolResult)
    async def tool(name: str, arguments: dict, token: Session):
        return await http_tool(name, arguments)

    @app.get("/v1/evidence", response_model=ToolResult)
    async def evidence(evidence_id: Annotated[str, Field(min_length=1, max_length=300)], token: Session):
        return await http_tool("get_evidence", EvidenceRequest(evidence_id=evidence_id).model_dump())

    return app


def serve(args, queue_policy, parser):
    if not args.gateway_only and args.store.exists() and not args.allow_incompatible_queue:
        try:
            preflight = assess(args.store, lambda: source_snapshot(args.root, args.db, args.corpus), queued_only=True)
        except (OSError, ValueError, sqlite3.Error, EvidenceError):
            parser.exit(2, "Cannot check the existing task queue against the candidate sources.\n")
        if preflight["blockers"]:
            parser.exit(3, f"Queue preflight blocked startup: {json.dumps(preflight, sort_keys=True)}\n")
    store = TaskStore(args.store, lease_seconds=TASK_LEASE_SECONDS, heartbeat_seconds=TASK_HEARTBEAT_SECONDS)
    locations = {"root": args.root, "db": args.db, "corpus": args.corpus}
    runner = partial(run_local, store, **locations, model_port=args.model_port)
    evidence = partial(runner, evidence_only=True) if args.separate_evidence_worker else None
    app = create_app(store, ToolTransport(**locations), runner, reuse_tool_workers=args.reuse_tool_workers,
                     run_evidence_task=evidence, session_queue_limit=args.session_queue_limit, queue_policy=queue_policy,
                     session_stream_limit=args.session_stream_limit,
                     readiness=Readiness(**locations, store=args.store, model_port=args.model_port),
                     expose_metrics=args.prometheus_metrics, gateway_only=args.gateway_only,
                     model_slot_file=args.model_slot_file)
    span_target = args.telemetry_file
    if args.telemetry_segment_bytes:
        span_target = SegmentedSpans(span_target, args.telemetry_segment_bytes, args.telemetry_retained_segments)
    with telemetry_file(span_target):
        uvicorn.run(app, host=args.host, port=args.port, proxy_headers=False, access_log=False,
                    limit_concurrency=64, timeout_graceful_shutdown=12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=("127.0.0.1", "::1"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    add_model_port(parser)
    parser.add_argument("--telemetry-file", type=Path, help="Opt-in OpenTelemetry JSONL span output")
    parser.add_argument("--prometheus-metrics", action=argparse.BooleanOptionalAction, default=None,
                        help="Expose HTTP metrics and, on the dispatcher, durable queue metrics at loopback /metrics")
    parser.add_argument("--allow-incompatible-queue", action="store_true",
                        help="Let dispatch fail tasks bound to a different source snapshot")
    parser.add_argument("--gateway-only", action="store_true",
                        help="Serve HTTP, SSE and MCP without starting a task dispatcher")
    parser.add_argument("--model-slot-file", type=Path,
                        help="Coordinate one model worker across local dispatchers that share this lock file")
    parser.add_argument("--telemetry-segment-bytes", type=int, default=os.environ.get("PROFILER_TELEMETRY_SEGMENT_BYTES", "0"),
                        help="Maximum bytes per JSONL segment (0 writes one append-only file)")
    parser.add_argument("--telemetry-retained-segments", type=int,
                        default=os.environ.get("PROFILER_TELEMETRY_RETAINED_SEGMENTS", "4"),
                        help="Number of telemetry segments to retain, including the active segment")
    parser.add_argument("--reuse-tool-workers", action="store_true",
                        help="Reuse bounded subprocesses for direct HTTP and MCP tools")
    parser.add_argument("--separate-evidence-worker", action=argparse.BooleanOptionalAction, default=None,
                        help="Allow one bounded evidence worker alongside the FIFO model worker")
    parser.add_argument("--session-queue-limit", type=int, default=os.environ.get("PROFILER_SESSION_QUEUE_LIMIT", "0"),
                        help="Maximum durable queue entries per session (0 disables the per-session limit)")
    parser.add_argument("--session-stream-limit", type=int, default=os.environ.get("PROFILER_SESSION_STREAM_LIMIT", "0"),
                        help="Maximum simultaneous SSE streams per session (0 uses only the global limit)")
    parser.add_argument("--queue-policy", choices=QUEUE_POLICIES,
                        help="Order the model queue by arrival or by session turns")
    for arg in ("store", "root", "db", "corpus"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    if args.telemetry_segment_bytes < 0 or args.telemetry_retained_segments <= 0:
        parser.error("Use a nonnegative segment size and a positive retained segment count")
    if args.telemetry_segment_bytes and args.telemetry_file is None:
        parser.error("A telemetry base path is required when segmenting spans")
    if args.prometheus_metrics is None:
        metrics_setting = os.environ.get("PROFILER_PROMETHEUS_METRICS", "0")
        if metrics_setting not in {"0", "1"}:
            parser.error("PROFILER_PROMETHEUS_METRICS must be 0 or 1")
        args.prometheus_metrics = metrics_setting == "1"
    if not 0 <= args.session_queue_limit <= QUEUE_LIMIT:
        parser.error(f"--session-queue-limit must be between 0 and {QUEUE_LIMIT}")
    if not 0 <= args.session_stream_limit <= STREAM_SLOTS:
        parser.error(f"--session-stream-limit must be between 0 and {STREAM_SLOTS}")
    queue_policy = args.queue_policy or os.environ.get("PROFILER_QUEUE_POLICY", "fifo")
    if queue_policy not in QUEUE_POLICIES:
        parser.error("PROFILER_QUEUE_POLICY must be fifo or session-round-robin")
    if args.separate_evidence_worker is None:
        setting = os.environ.get("PROFILER_SEPARATE_EVIDENCE_WORKER", "0")
        if setting not in {"0", "1"}:
            parser.error("PROFILER_SEPARATE_EVIDENCE_WORKER must be 0 or 1")
        args.separate_evidence_worker = setting == "1"
    if not args.root.is_dir() or not args.db.is_file() or not args.corpus.is_file():
        parser.error("The operator must provide an existing evidence root and both indexes")
    args.store = args.store.resolve()
    dispatcher_lock = args.store.with_name(args.store.name + ".dispatcher.lock")
    if args.model_slot_file is not None:
        args.model_slot_file = args.model_slot_file.resolve()
        if args.gateway_only or args.model_slot_file in {args.store, dispatcher_lock, args.db.resolve(), args.corpus.resolve()}:
            parser.error("Use a dedicated model slot file for a dispatching service.")
        try:
            with args.model_slot_file.open("a+b"):
                pass
        except OSError:
            parser.error("Cannot open the shared model slot file.")
    guard = nullcontext() if args.gateway_only else exclusive_file_lock(dispatcher_lock)
    try:
        with guard:
            serve(args, queue_policy, parser)
    except FileLockUnavailable as exc:
        parser.exit(2, f"{exc}. Use one dispatcher per local task store or start this process with --gateway-only.\n")


if __name__ == "__main__":
    main()
