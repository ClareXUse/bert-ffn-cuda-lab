"""Opt-in OpenTelemetry spans and read-only tool worker timing receipts."""

from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import re
import threading
import time

_phases = ContextVar("profiler_phases", default=None)
_tracer = None
_status = None
WORKER_STAGES = {"retrieval.resolve_version", "retrieval.bm25", "retrieval.dense",
                 "retrieval.fusion", "retrieval.rerank", "retrieval.code"}
REQUEST_ROUTES = {
    "/v1/sessions", "/v1/tasks", "/v1/tasks/{id}", "/v1/tasks/{id}/events", "/v1/tasks/{id}/cancel",
    "/v1/tasks/{id}/resume", "/v1/tools/{name}", "/v1/evidence", "/mcp", "/mcp/", "/health", "/openapi.json",
    "/ready", "/ready/model",
}
HTTP_FAILURE_CODES = {
    "already_running", "auth_rate_limited", "body_timeout", "body_too_large", "dependency_unavailable",
    "forbidden_origin", "idempotency_conflict", "ingress_rate_limited",
    "invalid_arguments", "invalid_cursor", "invalid_request", "not_found", "queue_full", "rate_limited",
    "session_queue_full", "session_stream_full", "store_busy", "store_unavailable", "stream_full", "task_admission_paused",
    "tool_busy", "tool_failed", "tool_timeout", "unauthorized",
    "unknown_evidence", "unknown_tool", "worker_busy",
}
HASH = re.compile(r"[a-f0-9]{64}")


def active():
    return _tracer is not None


def capture_trace_parent():
    if not active():
        return None
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    carrier = {}
    TraceContextTextMapPropagator().inject(carrier)
    return carrier.get("traceparent")


def http_failure_code(value):
    return value if isinstance(value, str) and value in HTTP_FAILURE_CODES else "other_failure"


@contextmanager
def telemetry_file(path):
    """Write allowlisted span data to an operator-selected JSONL file."""
    global _tracer, _status
    if path is None:
        yield
        return
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
    from opentelemetry.trace import StatusCode

    with path.open("a", encoding="utf-8", newline="\n") as output:
        lock = threading.Lock()

        class Exporter(SpanExporter):
            def export(self, spans):
                with lock:
                    for span in spans:
                        row = {"name": span.name, "trace_id": f"{span.context.trace_id:032x}",
                               "span_id": f"{span.context.span_id:016x}",
                               "parent_id": f"{span.parent.span_id:016x}" if span.parent else None,
                               "ended_unix_ns": span.end_time,
                               "duration_ms": (span.end_time - span.start_time) / 1_000_000,
                               "status": span.status.status_code.name, "attributes": dict(span.attributes)}
                        output.write(json.dumps(row, ensure_ascii=True) + "\n")
                    output.flush()
                return SpanExportResult.SUCCESS

        provider = TracerProvider(resource=Resource({"service.name": "bert-ffn-profiler"}))
        provider.add_span_processor(SimpleSpanProcessor(Exporter()))
        previous = _tracer, _status
        _tracer, _status = provider.get_tracer("agent.profiler"), StatusCode.ERROR
        try:
            yield
        finally:
            _tracer, _status = previous
            provider.shutdown()


@contextmanager
def collect_worker_stages():
    stages = []
    token = _phases.set(stages)
    try:
        yield stages
    finally:
        _phases.reset(token)


@contextmanager
def phase(name, attributes=None, *, trace_parent=None):
    data = dict(attributes or {})
    if _tracer is None:
        detached = _phases.get()
        if detached is None:
            yield data
            return
        started = time.time_ns()
        try:
            yield data
        finally:
            detached.append({"name": name, "start_ns": started, "end_ns": time.time_ns(), "fields": data})
        return
    context = None
    if isinstance(trace_parent, str) and len(trace_parent) == 55:
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

        context = TraceContextTextMapPropagator().extract({"traceparent": trace_parent})
    with _tracer.start_as_current_span(name, context=context, record_exception=False, set_status_on_exception=False) as span:
        try:
            yield data
        except BaseException:
            span.set_status(_status)
            raise
        finally:
            span.set_attributes(data)
            if "error" in data:
                span.set_status(_status)


def ranked_fields(fields, ranking):
    if not active() and _phases.get() is None:
        return
    fields["candidate_count"] = len(ranking)
    fields["candidate_sha256"] = [source_key(source) for source, _ in ranking[:20]]


def source_key(source):
    serialized = json.dumps(source, ensure_ascii=True)
    return sha256(serialized.encode("ascii")).hexdigest()


def accept_worker_stages(payload):
    if _tracer is None or len(payload) > 14_000:
        return
    try:
        stages = json.loads(payload)
    except ValueError:
        return
    if not isinstance(stages, list):
        return
    now = time.time_ns()
    for step in stages[:12]:
        if not isinstance(step, dict) or step.get("name") not in WORKER_STAGES:
            continue
        start, end = step.get("start_ns"), step.get("end_ns")
        fields = step.get("fields")
        if type(start) is not int or type(end) is not int or not now - 60_000_000_000 <= start <= end <= now:
            continue
        if not isinstance(fields, dict):
            continue
        attrs = {}
        for key in ("passages", "candidate_count"):
            value = fields.get(key)
            if type(value) is int and 0 <= value < 1_000_000:
                attrs[key] = value
        version = fields.get("requested_version")
        if isinstance(version, str) and re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,2}", version):
            attrs["requested_version"] = version
        if fields.get("error") == "source_version_missing":
            attrs["error"] = "source_version_missing"
        candidates = fields.get("candidate_sha256")
        if isinstance(candidates, list) and len(candidates) <= 20 and all(
            isinstance(value, str) and HASH.fullmatch(value) for value in candidates
        ):
            attrs["candidate_sha256"] = candidates
        span = _tracer.start_span(step["name"], attributes=attrs, start_time=start)
        if "error" in attrs:
            span.set_status(_status)
        span.end(end_time=end)
