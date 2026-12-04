"""SQLite task ownership, bounded leases and durable graph checkpoints."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
from pathlib import Path
import secrets
import sqlite3
from threading import Event, Lock, Thread
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .ollama_local import ModelFailure, remaining_time
from .runtime import BUDGET_RECEIPT_REASONS, Budget, evidence_worker_candidate, run
from .runtime_tools import TOOLS, TOOL_OPERATIONAL_ERRORS
from .telemetry import phase
from .trace_requests import PARTIAL_ANSWER

BUSY_WAIT_SECONDS = 3
STORE_RETRYABLE = {"store_busy", "store_unavailable"}
ADMISSION_PAUSED = "task_admission_paused"
LOG = logging.getLogger(__name__)
REUSABLE_RESULTS = {"answered", PARTIAL_ANSWER, "insufficient_evidence"}
TERMINAL = REUSABLE_RESULTS | {"cancelled", "failed"}
QUEUE_WAIT_TIMEOUT = "queue_wait_timeout"
QUEUE_DEADLINE = ("FROM task_queue_deadlines d JOIN tasks t ON t.id=d.task "
                  "WHERE d.deadline<=?")
MODEL_RETRY_DELAYS = (1, 2, 4)
MODEL_RETRY_ERRORS = {"model_unavailable", "model_busy", "model_timeout", "model_not_installed"}
MODEL_RETRY_EXHAUSTED = "model_retry_exhausted"
MODEL_RETRY_DEADLINE = ("FROM task_model_retries r JOIN tasks t ON t.id=r.task "
                        "WHERE r.deadline<=? AND (t.lease_until IS NULL OR t.lease_until<=?)")
KINDS = Literal["experiment", "official_docs", "code", "review_case", "experiment_report"]


class TaskError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class DeferredModel(TaskError):
    """A model admission failure before generation. The task can resume."""


class ModelSlotRequired(Exception):
    """The evidence worker reached the model boundary."""


def contention(exc):
    # SQLite exceptions expose result codes starting in Python 3.11.
    code = getattr(exc, "sqlite_errorcode", None)
    if code is None:
        return str(exc) in {"database is locked", "database table is locked", "database schema is locked"}
    return (code & 0xff) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}


@contextmanager
def _translate_store_errors():
    try:
        yield
    except sqlite3.Error as exc:
        if contention(exc):
            raise TaskError("store_busy", "The task store is busy; retry shortly") from exc
        code = getattr(exc, "sqlite_errorcode", None)
        if code is None:
            unavailable = str(exc) in {
                "unable to open database file", "disk I/O error", "attempt to write a readonly database",
                "database or disk is full", "database disk image is malformed", "file is not a database",
                "access permission denied",
            }
        else:
            unavailable = (code & 0xff) in {
                sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_IOERR, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_FULL,
                sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_PERM,
            }
        if unavailable:
            raise TaskError("store_unavailable", "The task store is unavailable; retry shortly") from exc
        raise


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=1500, pattern=r"\S")
    cohort: str | None = Field(default=None, pattern=r"^[a-z0-9-]{1,80}$")
    docs_version: str | None = Field(default=None, pattern=r"^[0-9]+\.[0-9]+(?:\.[0-9]+)?$", max_length=24)
    required_sources: list[KINDS] = Field(default_factory=list, max_length=5)
    verify_claims: bool = True
    budget: Budget = Field(default_factory=Budget)


def dump(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def hash_value(value):
    return sha256(value.encode()).hexdigest()


def encode_state(state):
    return dump({**state, "seen_calls": sorted(state["seen_calls"])})


def decode_state(raw):
    if not raw:
        return None
    state = json.loads(raw)
    state["seen_calls"] = {tuple(item) for item in state["seen_calls"]}
    return state


@dataclass(frozen=True)
class StoredOwner:
    """Internal task identity for dispatch after the submitting session disconnects."""

    id: str
    trace_parent: str | None = None


@dataclass
class Lease:
    store: "TaskStore"
    task_id: str
    owner: str
    key: str
    spec: TaskSpec
    resume_state: dict | None
    elapsed_before: float
    started_utc: str

    def cancel_requested(self):
        return self.store.lease_cancelled(self)

    def save(self, state, elapsed):
        self.store.checkpoint(self, state, elapsed)


def model_fingerprint(adapter, timeout):
    return hash_value(dump(adapter.admit(timeout)))


class LeaseModel:
    def __init__(self, adapter, lease, *, evidence_only=False):
        self.adapter, self.lease = adapter, lease
        self.admitted = False
        self.evidence_only = evidence_only

    def chat(self, messages, tools, timeout, **options):
        if self.evidence_only:
            raise ModelSlotRequired
        deadline = time.perf_counter() + timeout
        if not self.admitted:
            with phase("model.admission") as metrics:
                try:
                    fingerprint = model_fingerprint(self.adapter, remaining_time(deadline))
                    self.lease.store.pin_model(self.lease, fingerprint)
                except ModelFailure as exc:
                    metrics["error"] = exc.code
                    raise DeferredModel(exc.code, str(exc)) from exc
            self.admitted = True
        if self.lease.cancel_requested():
            raise ModelFailure("cancelled", "Cancelled before generation")
        return self.adapter.chat(messages, tools, remaining_time(deadline), **options)


class TaskStore:
    def __init__(self, path: Path, *, lease_seconds=180.0, heartbeat_seconds=None, clock=time.time):
        self.path = path
        uri = path.absolute().as_uri()
        self._database_uri = uri if uri.startswith("file:///") else "file:////" + uri.removeprefix("file://")
        self._writer = Lock()
        self.lease_seconds = lease_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.clock = clock
        self.event_listener = None
        self._pending_event_tasks = None
        with closing(self._connect(create=True)) as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS sessions(
                    id TEXT PRIMARY KEY, token_hash TEXT NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS tasks(
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES sessions,
                    idempotency_key TEXT NOT NULL, request TEXT NOT NULL,
                    status TEXT NOT NULL, started REAL, elapsed REAL NOT NULL DEFAULT 0,
                    cancelled INTEGER NOT NULL DEFAULT 0, lease TEXT, lease_until REAL,
                    snapshot TEXT, checkpoint TEXT, result TEXT,
                    UNIQUE(owner, idempotency_key)
                );
                CREATE TABLE IF NOT EXISTS task_events(
                    seq INTEGER PRIMARY KEY, task TEXT NOT NULL REFERENCES tasks,
                    at REAL NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS task_events_task_seq ON task_events(task, seq);
                CREATE TABLE IF NOT EXISTS task_queue(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, task TEXT NOT NULL UNIQUE REFERENCES tasks(id)
                );
                CREATE TABLE IF NOT EXISTS task_queue_traces(
                    task TEXT PRIMARY KEY REFERENCES task_queue(task) ON DELETE CASCADE,
                    trace_parent TEXT NOT NULL CHECK (length(trace_parent) = 55)
                );
                CREATE TABLE IF NOT EXISTS task_admission(
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1), paused_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS task_models(
                    task TEXT PRIMARY KEY REFERENCES tasks(id), fingerprint TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS task_evidence_queue(
                    task TEXT PRIMARY KEY REFERENCES task_queue(task) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS task_queue_deadlines(
                    task TEXT PRIMARY KEY REFERENCES task_queue(task) ON DELETE CASCADE,
                    deadline REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS task_model_retries(
                    task TEXT PRIMARY KEY REFERENCES task_queue(task) ON DELETE CASCADE,
                    attempts INTEGER NOT NULL DEFAULT 0, not_before REAL, deadline REAL
                );
                CREATE TABLE IF NOT EXISTS session_model_turns(
                    owner TEXT PRIMARY KEY REFERENCES sessions(id), last_started_seq INTEGER NOT NULL
                );
            """)

    def _connect(self, *, create=False):
        mode = "rwc" if create else "rw"
        db = sqlite3.connect(f"{self._database_uri}?mode={mode}", uri=True, timeout=BUSY_WAIT_SECONDS)
        try:
            db.execute("PRAGMA foreign_keys=ON")
        except sqlite3.Error:
            db.close()
            raise
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def _read(self):
        with _translate_store_errors(), closing(self._connect()) as db:
            yield db

    @contextmanager
    def _write(self):
        if not self._writer.acquire(timeout=BUSY_WAIT_SECONDS):
            raise TaskError("store_busy", "The task store is busy; retry shortly")
        listener = self.event_listener
        changed = set() if listener is not None else None
        self._pending_event_tasks = changed
        try:
            with _translate_store_errors(), closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            self._pending_event_tasks = None
            self._writer.release()
        if changed:
            listener(changed)

    def _event(self, db, task, kind, detail=None):
        event = db.execute("INSERT INTO task_events(task,at,kind,detail) VALUES (?,?,?,?)",
                           (task, self.clock(), kind, dump(detail or {})))
        if self._pending_event_tasks is not None:
            self._pending_event_tasks.add(task)
        return event.lastrowid

    def _owner(self, db, bearer):
        if isinstance(bearer, StoredOwner):
            return bearer.id
        if not isinstance(bearer, str) or len(bearer) != 43:
            raise TaskError("unauthorized", "A valid session credential is required")
        row = db.execute("SELECT id FROM sessions WHERE token_hash=?", (hash_value(bearer),)).fetchone()
        if not row:
            raise TaskError("unauthorized", "A valid session credential is required")
        return row[0]

    @staticmethod
    def _task(db, owner, task_id):
        row = db.execute("SELECT * FROM tasks WHERE id=? AND owner=?", (task_id, owner)).fetchone()
        if not row:
            raise TaskError("not_found", "Task not found")
        return row

    @staticmethod
    def _view(row):
        return {"task_id": row["id"], "status": row["status"], "cancel_requested": bool(row["cancelled"]),
                "elapsed_seconds": row["elapsed"],
                "result": json.loads(row["result"]) if row["result"] else None}

    def new_session(self):
        token = secrets.token_urlsafe(32)
        with self._write() as db:
            db.execute("INSERT INTO sessions VALUES (?,?)", (secrets.token_hex(16), hash_value(token)))
        return token

    def authenticate(self, bearer):
        with self._read() as db:
            return self._owner(db, bearer)

    @staticmethod
    def _require_admission_open(db, *, queued_task=None):
        if db.execute("SELECT 1 FROM task_admission WHERE singleton=1").fetchone() is None:
            return
        if queued_task is not None and db.execute("SELECT 1 FROM task_queue WHERE task=?", (queued_task,)).fetchone():
            return
        raise TaskError(ADMISSION_PAUSED, "New task admission is paused for maintenance")

    def require_admission_open(self):
        with self._read() as db:
            self._require_admission_open(db)

    def create(self, bearer, spec: TaskSpec, request_id):
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            raise TaskError("invalid_request_id", "Use a request ID of 1 to 128 characters")
        payload = dump(spec.model_dump(mode="json"))
        with self._write() as db:
            owner = self._owner(db, bearer)
            row = db.execute("SELECT * FROM tasks WHERE owner=? AND idempotency_key=?",
                             (owner, hash_value(request_id))).fetchone()
            if row:
                if row["request"] != payload:
                    raise TaskError("idempotency_conflict", "Request ID is already bound to different arguments")
                self._event(db, row["id"], "duplicate_request")
                return self._view(row)
            self._require_admission_open(db)
            key = secrets.token_hex(16)
            db.execute("INSERT INTO tasks(id,owner,idempotency_key,request,status) VALUES (?,?,?,?,'queued')",
                       (key, owner, hash_value(request_id), payload))
            self._event(db, key, "created")
            return self._view(self._task(db, owner, key))

    def inspect(self, bearer, task_id):
        with self._read() as db:
            row = self._task(db, self._owner(db, bearer), task_id)
            status = self._view(row)
            status["events"] = [{"kind": e["kind"], "at": e["at"], "detail": json.loads(e["detail"])}
                                for e in db.execute("SELECT kind,at,detail FROM task_events WHERE task=? ORDER BY seq",
                                                    (task_id,))]
            return status

    def status(self, bearer, task_id, *, include_event_receipt=False):
        with self._read() as db:
            if include_event_receipt:
                db.execute("BEGIN")
            status = self._view(self._task(db, self._owner(db, bearer), task_id))
            if include_event_receipt and status["status"] in TERMINAL:
                count, cursor = db.execute("SELECT COUNT(*), MAX(seq) FROM task_events WHERE task=?", (task_id,)).fetchone()
                status["event_receipt"] = {"count": count, "cursor": cursor}
            return status

    def event_page(self, bearer, task_id, after):
        with self._read() as db:
            db.execute("BEGIN")
            owner = self._owner(db, bearer)
            row = db.execute("SELECT status FROM tasks WHERE id=? AND owner=?", (task_id, owner)).fetchone()
            if row is None:
                raise TaskError("not_found", "Task not found")
            events = [{"id": e["seq"], "kind": e["kind"], "at": e["at"], "detail": json.loads(e["detail"])}
                      for e in db.execute("SELECT seq,kind,at,detail FROM task_events WHERE task=? AND seq>? "
                                          "ORDER BY seq LIMIT 128", (task_id, after))]
            return row["status"], events

    def enqueue(self, bearer, task_id, limit, *, evidence_worker=False, queue_wait_seconds=None, session_limit=0,
                retry_model=False, trace_parent: str | None = None):
        with self._write() as db:
            owner = self._owner(db, bearer)
            row = self._task(db, owner, task_id)
            now = self.clock()
            if self._expire_queued(db, now):
                row = self._task(db, owner, task_id)
            if row["status"] in TERMINAL:
                return row["status"], False
            if not db.execute("SELECT 1 FROM task_queue WHERE task=?", (task_id,)).fetchone():
                self._require_admission_open(db)
                if db.execute("SELECT COUNT(*) FROM task_queue").fetchone()[0] >= limit:
                    raise TaskError("queue_full", "The task queue is full; retry shortly")
                if session_limit:
                    owned = db.execute("SELECT COUNT(*) FROM task_queue q JOIN tasks t ON t.id=q.task WHERE t.owner=?",
                                       (owner,)).fetchone()[0]
                    if owned >= session_limit:
                        raise TaskError("session_queue_full", "This session's task queue is full; retry shortly")
                db.execute("INSERT INTO task_queue(task) VALUES (?)", (task_id,))
                if trace_parent is not None:
                    db.execute("INSERT INTO task_queue_traces VALUES (?,?)", (task_id, trace_parent))
                if retry_model:
                    db.execute("INSERT INTO task_model_retries(task) VALUES (?)", (task_id,))
                if queue_wait_seconds is not None and (row["lease_until"] is None or row["lease_until"] <= now):
                    db.execute("INSERT INTO task_queue_deadlines VALUES (?,?)", (task_id, now + queue_wait_seconds))
                if evidence_worker:
                    spec = TaskSpec.model_validate_json(row["request"])
                    if spec.verify_claims and evidence_worker_candidate(
                        spec.question, spec.cohort, spec.docs_version, spec.required_sources, spec.budget
                    ):
                        db.execute("INSERT INTO task_evidence_queue(task) VALUES (?)", (task_id,))
                self._event(db, task_id, "dispatch_requested")
            return row["status"], True

    def _expire_queued(self, db, now):
        expired = db.execute(f"SELECT t.id,t.owner {QUEUE_DEADLINE} ORDER BY d.deadline,t.id", (now,)).fetchall()
        for row in expired:
            self._stop(db, row, QUEUE_WAIT_TIMEOUT, "failed")
        retries = db.execute(f"SELECT t.* {MODEL_RETRY_DEADLINE} ORDER BY r.deadline,t.id", (now, now)).fetchall()
        for row in retries:
            self._end_model_retry(db, row, "time_budget_exhausted")
        return len(expired) + len(retries)

    def expire_queued(self):
        expired, _ = self.sweep_queue_expirations()
        return expired

    @staticmethod
    def _next_queue_expiration(db):
        return db.execute(
            "SELECT MIN(expiration) FROM ("
            "SELECT deadline AS expiration FROM task_queue_deadlines UNION ALL "
            "SELECT MAX(r.deadline, COALESCE(t.lease_until, r.deadline)) AS expiration "
            "FROM task_model_retries r JOIN tasks t ON t.id=r.task WHERE r.deadline IS NOT NULL)"
        ).fetchone()[0]

    def sweep_queue_expirations(self):
        """Finalize due tasks and return the next deadline that can expire."""
        with self._read() as db:
            deadline = self._next_queue_expiration(db)
        if deadline is None or deadline > self.clock():
            return 0, deadline
        with self._write() as db:
            expired = self._expire_queued(db, self.clock())
            return expired, self._next_queue_expiration(db)

    def pending_dispatch(self, *, include_waiting=False, evidence_task=None):
        return self._pending("SELECT t.id,t.owner,t.lease_until,p.trace_parent FROM task_queue q JOIN tasks t ON t.id=q.task "
                             "LEFT JOIN task_queue_traces p ON p.task=q.task "
                             "LEFT JOIN task_model_retries r ON r.task=q.task "
                             "WHERE q.task IS NOT ? AND (? OR r.not_before IS NULL OR r.not_before<=?) "
                             "ORDER BY q.seq LIMIT 1", (evidence_task, include_waiting, self.clock()))

    def pending_session_dispatch(self, evidence_task):
        # Use the same event sequence for first admission and subsequent model turns.
        return self._pending(
            "SELECT t.id,t.owner,t.lease_until,p.trace_parent FROM task_queue q JOIN tasks t ON t.id=q.task "
            "LEFT JOIN task_queue_traces p ON p.task=q.task "
            "LEFT JOIN session_model_turns m ON m.owner=t.owner LEFT JOIN task_model_retries r ON r.task=q.task "
            "WHERE q.task IS NOT ? AND (r.not_before IS NULL OR r.not_before<=?) "
            "ORDER BY COALESCE(m.last_started_seq, "
            "(SELECT MAX(e.seq) FROM task_events e WHERE e.task=q.task AND e.kind='dispatch_requested')), "
            "q.seq LIMIT 1", (evidence_task, self.clock()))

    def pending_evidence(self, model_task):
        return self._pending(
            "SELECT t.id,t.owner,t.lease_until,p.trace_parent FROM task_queue q JOIN task_evidence_queue e ON e.task=q.task "
            "LEFT JOIN task_queue_traces p ON p.task=q.task "
            "JOIN tasks t ON t.id=q.task WHERE q.task IS NOT ? AND (t.lease_until IS NULL OR t.lease_until<=?) "
            "ORDER BY q.seq LIMIT 1", (model_task, self.clock()))

    def _pending(self, query, parameters=()):
        with self._read() as db:
            row = db.execute(query, parameters).fetchone()
        if row is None:
            return None
        return StoredOwner(row["owner"], trace_parent=row["trace_parent"]), row["id"], row["lease_until"]

    def worker_error(self, bearer, task_id, code):
        if code in {"already_running", "lease_lost", "model_retry_wait", "store_unavailable"}:
            return
        with self._write() as db:
            row = self._task(db, self._owner(db, bearer), task_id)
            if row["lease"] and row["lease_until"] > self.clock():
                return
            self._event(db, row["id"], "worker_error", {"code": code})
            db.execute("DELETE FROM task_queue WHERE task=?", (task_id,))

    def _stop(self, db, row, reason, status):
        result = dump({"stop_reason": reason, "answer": None})
        db.execute("UPDATE tasks SET status=?,result=?,lease=NULL,lease_until=NULL WHERE id=?",
                   (status, result, row["id"]))
        db.execute("DELETE FROM task_queue WHERE task=?", (row["id"],))
        self._event(db, row["id"], reason)
        return self._view(self._task(db, row["owner"], row["id"]))

    def cancel(self, bearer, task_id):
        with self._write() as db:
            row = self._task(db, self._owner(db, bearer), task_id)
            if row["status"] in TERMINAL:
                return self._view(row)
            if not row["cancelled"]:
                db.execute("UPDATE tasks SET cancelled=1 WHERE id=?", (task_id,))
                self._event(db, task_id, "cancel_requested")
            if not row["lease"] or row["lease_until"] <= self.clock():
                if json.loads(row["result"] or "{}").get("automatic_retry"):
                    return self._end_model_retry(db, row, "cancelled", status="cancelled")
                return self._stop(db, row, "cancelled", "cancelled")
            return self._view(self._task(db, row["owner"], task_id))

    def acquire(self, bearer, task_id, snapshot, *, record_reuse=True, evidence_only=False):
        with self._write() as db:
            row = self._task(db, self._owner(db, bearer), task_id)
            if row["status"] in TERMINAL:
                if row["status"] in REUSABLE_RESULTS and row["snapshot"] != snapshot:
                    raise TaskError("source_changed", "Saved result is historical; submit a new task for the new sources")
                if record_reuse:
                    self._event(db, task_id, "terminal_result_reused")
                return self._view(row)
            now = self.clock()
            if row["lease"] and row["lease_until"] > now:
                raise TaskError("already_running", "A worker already holds the task lease")
            if row["cancelled"]:
                return self._stop(db, row, "cancelled", "cancelled")
            self._require_admission_open(db, queued_task=task_id)
            retry = db.execute("SELECT not_before,deadline FROM task_model_retries WHERE task=?", (task_id,)).fetchone()
            if retry is not None and retry["not_before"] is not None:
                if retry["deadline"] <= now:
                    return self._end_model_retry(db, row, "time_budget_exhausted")
                if retry["not_before"] > now:
                    raise TaskError("model_retry_wait", "The scheduled model retry is waiting for its backoff")
            waiting = db.execute("SELECT deadline FROM task_queue_deadlines WHERE task=?", (task_id,)).fetchone()
            if waiting is not None:
                if waiting["deadline"] <= now:
                    return self._stop(db, row, QUEUE_WAIT_TIMEOUT, "failed")
                db.execute("DELETE FROM task_queue_deadlines WHERE task=?", (task_id,))
            if row["snapshot"] and row["snapshot"] != snapshot:
                return self._stop(db, row, "source_changed", "failed")
            state = decode_state(row["checkpoint"])
            key = secrets.token_hex(16)
            started = row["started"] if row["started"] is not None else now
            db.execute("UPDATE tasks SET started=?,snapshot=?,lease=?,lease_until=?,status='running',result=NULL WHERE id=?",
                       (started, snapshot, key, now + self.lease_seconds, task_id))
            started_seq = self._event(db, task_id, "resumed" if row["started"] is not None else "started",
                                      {"cached_tool_attempts": state["tool_calls"] if state else 0,
                                       "next_node": state.get("next_node") if state else "model"})
            if not evidence_only:
                db.execute("INSERT INTO session_model_turns VALUES (?,?) ON CONFLICT(owner) "
                           "DO UPDATE SET last_started_seq=excluded.last_started_seq", (row["owner"], started_seq))
            return Lease(self, task_id, row["owner"], key, TaskSpec.model_validate_json(row["request"]),
                         state, max(row["elapsed"], now-started), datetime.fromtimestamp(started, timezone.utc).isoformat())

    def _leased(self, db, lease):
        row = self._task(db, lease.owner, lease.task_id)
        if row["lease"] != lease.key or row["lease_until"] <= self.clock():
            raise TaskError("lease_lost", "This worker no longer holds the task lease")
        return row

    def lease_cancelled(self, lease):
        with self._read() as db:
            return bool(self._leased(db, lease)["cancelled"])

    def renew(self, lease):
        with self._write() as db:
            self._leased(db, lease)
            db.execute("UPDATE tasks SET lease_until=? WHERE id=?", (self.clock() + self.lease_seconds, lease.task_id))

    @contextmanager
    def keep_lease(self, lease):
        if self.heartbeat_seconds is None:
            yield
            return
        done = Event()

        def heartbeat():
            while not done.wait(self.heartbeat_seconds):
                try:
                    self.renew(lease)
                except TaskError as exc:
                    if exc.code not in STORE_RETRYABLE:
                        return
                except sqlite3.Error as exc:
                    LOG.error("Task lease heartbeat stopped after %s", type(exc).__name__)
                    return

        thread = Thread(target=heartbeat, name="profiler-task-lease", daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()

    def model_identity(self, bearer, task_id):
        with self._read() as db:
            row = self._task(db, self._owner(db, bearer), task_id)
            binding = db.execute("SELECT fingerprint FROM task_models WHERE task=?", (row["id"],)).fetchone()
            return binding["fingerprint"] if binding else None

    def pin_model(self, lease, fingerprint):
        with self._write() as db:
            row = self._leased(db, lease)
            db.execute("INSERT OR IGNORE INTO task_models(task,fingerprint) VALUES (?,?)", (row["id"], fingerprint))
            bound = db.execute("SELECT fingerprint FROM task_models WHERE task=?", (row["id"],)).fetchone()
            if bound["fingerprint"] != fingerprint:
                raise ModelFailure("model_version_conflict", "The resumed checkpoint requires its original model environment")

    def checkpoint(self, lease, state, elapsed):
        with self._write() as db:
            row = self._leased(db, lease)
            db.execute("UPDATE tasks SET checkpoint=?,elapsed=?,lease_until=? WHERE id=?",
                       (encode_state(state), max(row["elapsed"], elapsed), self.clock() + self.lease_seconds, lease.task_id))
            detail = {"next_node": state["next_node"], "tool_attempts": state["tool_calls"]}
            previous = json.loads(row["checkpoint"])["tool_calls"] if row["checkpoint"] else 0
            if state["tool_calls"] > previous:
                tool = next(event for event in reversed(state["trace"]) if event["event"] == "tool")
                name = tool["name"] if tool["name"] in TOOLS else "unknown_tool"
                result = tool["result"]
                self._event(db, lease.task_id, "tool", {"name": name, "status": result["status"],
                                                       "error_code": (result.get("error") or {}).get("code"),
                                                       "attempt": state["tool_calls"]})
            self._event(db, lease.task_id, "checkpoint", detail)

    def release_after_error(self, lease):
        with self._write() as db:
            row = self._task(db, lease.owner, lease.task_id)
            if row["lease"] != lease.key:
                return
            if row["cancelled"]:
                self._stop(db, row, "cancelled", "cancelled")
            else:
                db.execute("UPDATE tasks SET status='queued',lease=NULL,lease_until=NULL WHERE id=?", (lease.task_id,))

    def defer_model(self, lease, code):
        with self._write() as db:
            row = self._leased(db, lease)
            if row["cancelled"]:
                return self._stop(db, row, "cancelled", "cancelled")
            checkpoint = decode_state(row["checkpoint"])
            result = {"stop_reason": code, "answer": None, "retryable": True,
                      "tool_calls": checkpoint["tool_calls"] if checkpoint else 0,
                      "trace": checkpoint["trace"] if checkpoint else []}
            retry = db.execute("SELECT attempts FROM task_model_retries WHERE task=?", (row["id"],)).fetchone()
            if retry is not None and code in MODEL_RETRY_ERRORS:
                now = self.clock()
                elapsed = max(row["elapsed"], now - row["started"])
                remaining = lease.spec.budget.total_seconds - elapsed
                attempts = retry["attempts"]
                self._event(db, row["id"], "worker_error", {"code": code})
                if remaining <= 0 or attempts >= len(MODEL_RETRY_DELAYS):
                    reason = "time_budget_exhausted" if remaining <= 0 else MODEL_RETRY_EXHAUSTED
                    return self._end_model_retry(db, row, reason, result)
                deadline = now + remaining
                not_before = min(now + MODEL_RETRY_DELAYS[attempts], deadline)
                scheduled = {"attempt": attempts + 1, "not_before": not_before, "deadline": deadline}
                db.execute("UPDATE task_model_retries SET attempts=?,not_before=?,deadline=? WHERE task=?",
                           (scheduled["attempt"], not_before, deadline, row["id"]))
                db.execute("DELETE FROM task_evidence_queue WHERE task=?", (row["id"],))
                self._event(db, row["id"], "model_retry_scheduled", {"code": code, **scheduled})
                result["automatic_retry"] = scheduled
            else:
                db.execute("DELETE FROM task_queue WHERE task=?", (row["id"],))
                self._event(db, row["id"], "worker_error", {"code": code})
            db.execute("UPDATE tasks SET status='queued',result=?,lease=NULL,lease_until=NULL WHERE id=?",
                       (dump(result), row["id"]))
            return self._view(self._task(db, row["owner"], row["id"]))

    def _end_model_retry(self, db, row, reason, result=None, *, status="failed"):
        previous = result if result is not None else json.loads(row["result"] or "{}")
        checkpoint = decode_state(row["checkpoint"])
        terminal = {"stop_reason": reason, "answer": None, "retryable": False,
                    "tool_calls": checkpoint["tool_calls"] if checkpoint else 0,
                    "trace": checkpoint["trace"] if checkpoint else []}
        if previous.get("stop_reason") in MODEL_RETRY_ERRORS:
            terminal["last_model_error"] = previous["stop_reason"]
        db.execute("UPDATE tasks SET status=?,result=?,lease=NULL,lease_until=NULL WHERE id=?",
                   (status, dump(terminal), row["id"]))
        db.execute("DELETE FROM task_queue WHERE task=?", (row["id"],))
        self._event(db, row["id"], "finished", {"reason": reason, "status": status})
        return self._view(self._task(db, row["owner"], row["id"]))

    def wait_for_model(self, lease):
        with self._write() as db:
            row = self._leased(db, lease)
            if row["cancelled"]:
                return self._stop(db, row, "cancelled", "cancelled")
            db.execute("UPDATE tasks SET status='queued',lease=NULL,lease_until=NULL WHERE id=?", (row["id"],))
            db.execute("DELETE FROM task_evidence_queue WHERE task=?", (row["id"],))
            self._event(db, row["id"], "waiting_for_model_slot")
            return self._view(self._task(db, row["owner"], row["id"]))

    def finish(self, lease, result, snapshot):
        with self._write() as db:
            row = self._leased(db, lease)
            if row["snapshot"] != snapshot:
                return self._stop(db, row, "source_changed", "failed")
            if row["cancelled"] or result["stop_reason"] == "cancelled":
                result = {**result, "stop_reason": "cancelled", "answer": None}
                status = "cancelled"
            else:
                reason = result["stop_reason"]
                status = ("failed" if reason == "time_budget_exhausted" or reason.startswith("model_")
                          or reason in TOOL_OPERATIONAL_ERRORS or reason in BUDGET_RECEIPT_REASONS
                          else result["answer"]["status"])
            db.execute("UPDATE tasks SET status=?,result=?,lease=NULL,lease_until=NULL WHERE id=?",
                       (status, dump(result), lease.task_id))
            db.execute("DELETE FROM task_queue WHERE task=?", (lease.task_id,))
            self._event(db, lease.task_id, "finished", {"reason": result["stop_reason"], "status": status})
            return self._view(self._task(db, lease.owner, lease.task_id))


def execute(store, bearer, task_id, adapter, transport, snapshot, *, bind_model=False, evidence_only=False):
    def reuse(status):
        reusable = status in REUSABLE_RESULTS
        if reusable and bind_model:
            fingerprint = store.model_identity(bearer, task_id)
            if fingerprint and evidence_only:
                return store.acquire(bearer, task_id, snapshot(), record_reuse=False)
            if fingerprint and fingerprint != model_fingerprint(adapter, 8):
                raise TaskError("source_changed", "Saved result is historical; its model environment has changed")
        return store.acquire(bearer, task_id, snapshot() if reusable else None)

    # Reject cross-session requests before reading any shared evidence.
    current = store.status(bearer, task_id)
    if current["status"] in TERMINAL:
        return reuse(current["status"])
    acquired = store.acquire(bearer, task_id, snapshot(), record_reuse=not bind_model, evidence_only=evidence_only)
    if not isinstance(acquired, Lease):
        # A different worker may have finished between the status read and the lease transaction.
        if bind_model and acquired["status"] in REUSABLE_RESULTS:
            return reuse(acquired["status"])
        return acquired
    spec = acquired.spec
    with store.keep_lease(acquired):
        try:
            if bind_model or evidence_only:
                adapter = LeaseModel(adapter, acquired, evidence_only=evidence_only)
            result = run(spec.question, adapter, transport, budget=spec.budget, required_sources=spec.required_sources,
                         cohort=spec.cohort, verify_claims=spec.verify_claims, docs_version=spec.docs_version,
                         durability=acquired, complete_sources=True, scoped_experiments=True, grounded_diagnostics=True,
                         recover_docs=True, bind_explicit_runs=True, bind_trace_docs=True)
            return store.finish(acquired, result, snapshot())
        except DeferredModel as exc:
            return store.defer_model(acquired, exc.code)
        except ModelSlotRequired:
            return store.wait_for_model(acquired)
        except Exception:
            store.release_after_error(acquired)
            raise
