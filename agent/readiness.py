"""Bounded, read-only readiness checks for the evidence and model endpoints."""

import asyncio
from contextlib import closing
from functools import partial
import sqlite3
import time

import anyio

from .ollama_local import DEFAULT_PORT, ModelFailure, Ollama
from .task_store import contention


CACHE_SECONDS = 1
SQLITE_WAIT_SECONDS = .15
MODEL_CHECK_SECONDS = 1

EVIDENCE_QUERIES = ("SELECT payload FROM runs LIMIT 1", "SELECT payload FROM artifacts LIMIT 1")
CORPUS_QUERIES = ("SELECT metadata, active FROM documents LIMIT 1", "SELECT document, body FROM chunks LIMIT 1")
STORE_QUERIES = ("SELECT token_hash FROM sessions LIMIT 1", "SELECT owner, status FROM tasks LIMIT 1",
                 "SELECT task, seq FROM task_events LIMIT 1", "SELECT task, seq FROM task_queue LIMIT 1")


def sqlite_status(path, queries):
    try:
        if not path.is_file():
            return {"status": "unavailable", "code": "file_missing"}
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=SQLITE_WAIT_SECONDS)) as db:
            for query in queries:
                db.execute(query).fetchone()
    except sqlite3.Error as exc:
        return {"status": "unavailable", "code": "sqlite_busy" if contention(exc) else "sqlite_unreadable"}
    except OSError:
        return {"status": "unavailable", "code": "sqlite_unreadable"}
    return {"status": "ready"}


def evidence_status(root, db, corpus, store):
    return {
        "evidence_index": (sqlite_status(db, EVIDENCE_QUERIES) if root.is_dir()
                           else {"status": "unavailable", "code": "root_missing"}),
        "corpus_index": sqlite_status(corpus, CORPUS_QUERIES),
        "task_store": sqlite_status(store, STORE_QUERIES),
    }


def model_status(model_port):
    try:
        Ollama(output_tokens=850, port=model_port).admit(timeout=MODEL_CHECK_SECONDS)
    except ModelFailure as exc:
        return {"model": {"status": "unavailable", "code": exc.code}}
    return {"model": {"status": "ready"}}


class CachedCheck:
    def __init__(self, check):
        self.check = check
        self.lock = asyncio.Lock()
        self.result = None
        self.until = 0

    async def read(self):
        async with self.lock:
            if time.monotonic() >= self.until:
                self.result = await anyio.to_thread.run_sync(self.check)
                self.until = time.monotonic() + CACHE_SECONDS
            return self.result


class Readiness:
    def __init__(self, root, db, corpus, store, *, model_port=DEFAULT_PORT):
        self.evidence = CachedCheck(partial(evidence_status, root.resolve(), db.resolve(),
                                            corpus.resolve(), store.resolve()))
        self.model = CachedCheck(partial(model_status, model_port))

    async def check(self, *, include_model=False):
        if include_model:
            evidence, model = await asyncio.gather(self.evidence.read(), self.model.read())
            return {**evidence, **model}
        return await self.evidence.read()
