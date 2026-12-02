"""Operator CLI for a persistent local task registry."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3

from pydantic import ValidationError

from .evidence import inside
from .ollama_local import ModelFailure, Ollama
from .runtime import ToolTransport
from .task_store import TaskError, TaskSpec, TaskStore, execute


def source_snapshot(root, catalog, corpus):
    """Hash registered artifacts and the search indexes, including WAL data."""
    root = root.resolve()
    digest = sha256()
    with closing(sqlite3.connect(catalog.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        artifacts = [inside(root, json.loads(row[0])["file"])
                     for row in db.execute("SELECT payload FROM artifacts ORDER BY id")]
    code = Path(__file__).parent
    implementation = [code / name for name in (
        "tasks.py", "runtime.py", "task_store.py", "runtime_tools.py", "claim_verification.py",
        "evidence.py", "code_index.py", "retrieval.py", "corpus.py", "ranking.py",
        "ollama_local.py", "corpus-observed.json", "corpus-article-pins.json", "official-claim-proofs.json",
        "official-profiler-facts.json",
        "joint_evidence.py", "scoped_evidence.py", "telemetry.py")]
    for path in [catalog, corpus, *artifacts, *implementation]:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            if path in (catalog, corpus):
                raise
            data = None
        digest.update(b"\x01" + sha256(data).digest() if data is not None else b"\x00")
    for path in (catalog, corpus):
        wal = path.with_name(path.name + "-wal")
        if wal.exists() and wal.stat().st_size:
            digest.update(sha256(wal.read_bytes()).digest())
    return digest.hexdigest()


def run_local(store, bearer, task_id, *, root, db, corpus):
    row = store.status(bearer, task_id)
    if row["status"] in {"failed", "cancelled"}:
        return store.acquire(bearer, task_id, None)
    model = Ollama(output_tokens=850)
    resident = model.resident()
    if any(name != model.model for name in resident):
        raise TaskError("model_busy", "Another local model is resident")
    details = json.dumps(model.describe(), sort_keys=True).encode()
    transport = ToolTransport(root, db, corpus)
    # This shared task entry point leaves Ollama's bounded idle lease in place.
    # An explicit unload here could interfere with another authenticated task.
    return execute(store, bearer, task_id, model, transport, lambda: sha256(
        source_snapshot(root, db, corpus).encode() + details).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("new-session")
    create = commands.add_parser("create")
    create.add_argument("--request-id", required=True)
    create.add_argument("--spec", type=Path, required=True)
    for action in ("inspect", "cancel", "run"):
        command = commands.add_parser(action)
        command.add_argument("task_id")
        if action == "run":
            command.add_argument("--root", required=True, type=Path)
            command.add_argument("--db", required=True, type=Path)
            command.add_argument("--corpus", required=True, type=Path)
    args = parser.parse_args()
    store = TaskStore(args.store)
    bearer = os.environ.get("PROFILER_SESSION_TOKEN")
    try:
        if args.action == "new-session":
            output = {"token": store.new_session()}
        elif args.action == "create":
            output = store.create(bearer, TaskSpec.model_validate_json(args.spec.read_bytes()), args.request_id)
        elif args.action == "run":
            output = run_local(store, bearer, args.task_id, root=args.root, db=args.db, corpus=args.corpus)
        else:
            operation = store.inspect if args.action == "inspect" else store.cancel
            output = operation(bearer, args.task_id)
    except (TaskError, ModelFailure) as exc:
        print(json.dumps({"error": {"code": exc.code, "message": str(exc)}}))
        return 2
    except ValidationError:
        print(json.dumps({"error": {"code": "invalid_task", "message": "Task does not match the task configuration schema"}}))
        return 2
    print(json.dumps(output, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
