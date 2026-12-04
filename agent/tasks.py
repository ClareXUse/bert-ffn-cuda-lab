"""Operator CLI for a persistent local task registry."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3

from pydantic import ValidationError

from .evidence import Artifact, EvidenceError, artifact_relative_path
from .evaluation_snapshot import PORTABLE_INDEX_SCHEME, portable_indexes
from .ollama_local import DEFAULT_PORT, ModelFailure, Ollama, add_model_port
from .runtime import ToolTransport
from .snapshot_artifacts import SnapshotArtifactReader
from .task_store import TaskError, TaskSpec, TaskStore, execute


def artifact_fingerprint(path, *, opener=None):
    digest, size = sha256(), 0
    with open(path, "rb", opener=opener) as artifact:
        for chunk in iter(lambda: artifact.read(256 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.digest()


def source_snapshot(root, catalog, corpus, *, portable=False):
    """Identify rebuilt evidence or retain a byte-exact guard for one workspace."""
    root = root.resolve()
    digest = sha256()
    with closing(sqlite3.connect(catalog.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        artifacts = [row[0] for row in db.execute("SELECT payload FROM artifacts ORDER BY id")]

    def update(data):
        digest.update(b"\x01" + sha256(data).digest())

    if portable:
        digest.update(f"profiler-{PORTABLE_INDEX_SCHEME}\0".encode())
        for data in portable_indexes(catalog, corpus):
            update(data)
    else:
        for index in (catalog, corpus):
            update(index.read_bytes())

    # Multiple registered timing slices can reference the same physical CSV.
    # Keep the logical row order and re-read every unique file on each invocation.
    fingerprints = {}
    with closing(SnapshotArtifactReader(root)) as reader:
        for row in artifacts:
            ref = Artifact.model_validate_json(row) if portable else None
            file = ref.file if ref is not None else json.loads(row)["file"]
            if file not in fingerprints:
                path = artifact_relative_path(file)
                try:
                    fingerprints[file] = artifact_fingerprint(path, opener=reader.open)
                except OSError as exc:
                    if ref is not None:
                        raise EvidenceError("file_missing", f"Evidence unavailable: {ref.id}") from exc
                    if not isinstance(exc, FileNotFoundError):
                        raise
                    fingerprints[file] = None
            fingerprint = fingerprints[file]
            if fingerprint is None:
                digest.update(b"\x00")
                continue
            size, content = fingerprint
            if ref is not None and (ref.bytes != size or ref.sha256 != content.hex()):
                raise EvidenceError("integrity_error", f"Evidence hash or size differs: {ref.id}")
            digest.update(b"\x01" + content)
        reader.finish()

    code = Path(__file__).parent
    implementation = [code / name for name in (
        "tasks.py", "snapshot_artifacts.py", "runtime.py", "task_store.py", "runtime_tools.py", "claim_verification.py",
        "evidence.py", "code_index.py", "retrieval.py", "corpus.py", "ranking.py",
        "ollama_local.py", "model_deadline.py", "corpus-observed.json", "corpus-article-pins.json", "official-claim-proofs.json",
        "official-profiler-facts.json", "official-diagnostic-facts.json", "official-document-sections.json",
        "profiler-docs-26.json", "profiler-docs-251.json", "profiler-docs-111.json",
        "profile_capture_diagnosis.py", "profile_schedule_diagnosis.py", "profile_window_diagnosis.py",
        "trace_window_evidence.py", "trace-window-pins.json",
        "joint_evidence.py", "scoped_evidence.py", "comparison_refusals.py", "comparison_attribution.py", "trace_documents.py", "trace_requests.py",
        "trace_timing.py", "within_protocol_comparison.py",
        "native_baseline.py", "laptop-native-pins.json", "telemetry.py")]
    if portable:
        implementation.append(code / "evaluation_snapshot.py")
    for path in implementation:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            if portable:
                raise
            digest.update(b"\x00")
        else:
            update(data.replace(b"\r\n", b"\n") if portable else data)
    if not portable:
        for path in (catalog, corpus):
            wal = path.with_name(path.name + "-wal")
            if wal.exists() and wal.stat().st_size:
                digest.update(sha256(wal.read_bytes()).digest())
    return digest.hexdigest()


def run_local(store, bearer, task_id, *, root, db, corpus, evidence_only=False, model_port=DEFAULT_PORT):
    model = Ollama(output_tokens=850, port=model_port)
    transport = ToolTransport(root, db, corpus)
    # This shared task entry point leaves Ollama's bounded idle lease in place.
    # An explicit unload here could interfere with another authenticated task.
    return execute(store, bearer, task_id, model, transport,
                   lambda: source_snapshot(root, db, corpus), bind_model=True, evidence_only=evidence_only)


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
            add_model_port(command)
    args = parser.parse_args()
    store = TaskStore(args.store)
    bearer = os.environ.get("PROFILER_SESSION_TOKEN")
    try:
        if args.action == "new-session":
            output = {"token": store.new_session()}
        elif args.action == "create":
            output = store.create(bearer, TaskSpec.model_validate_json(args.spec.read_bytes()), args.request_id)
        elif args.action == "run":
            output = run_local(store, bearer, args.task_id, root=args.root, db=args.db, corpus=args.corpus,
                               model_port=args.model_port)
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
