"""Read-only compatibility check for tasks retained across a service rollout."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .assemble_development import write_json
from .evidence import EvidenceError
from .ollama_local import ModelFailure, Ollama, add_model_port
from .task_backup import readonly
from .task_store import dump, hash_value
from .tasks import source_snapshot


def pending_groups(path, *, queued_only):
    with closing(readonly(path.resolve(strict=True))) as db:
        db.execute("BEGIN")
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        if not tables:
            return []
        queue = "q.task IS NOT NULL" if "task_queue" in tables else "0"
        model = "m.fingerprint" if "task_models" in tables else "NULL"
        joins = "LEFT JOIN task_queue q ON q.task=t.id" if "task_queue" in tables else ""
        if "task_models" in tables:
            joins += " LEFT JOIN task_models m ON m.task=t.id"
        return db.execute(f"""
            SELECT t.snapshot, {queue}, {model}, COUNT(*)
            FROM tasks t {joins}
            WHERE t.status IN ('queued', 'running') AND (NOT ? OR ({queue}))
            GROUP BY 1, 2, 3
        """, (queued_only,)).fetchall()


def assess(path, fingerprint, *, model_identity=None, queued_only=False):
    groups = pending_groups(path, queued_only=queued_only)
    current = fingerprint() if any(snapshot is not None for snapshot, _, _, _ in groups) else None
    counts = {scope: Counter(unbound=0, matching=0, source_mismatch=0) for scope in ("queued", "manual")}
    models = {scope: Counter() for scope in counts}
    for saved, enqueued, model, count in groups:
        scope = "queued" if enqueued else "manual"
        if saved is None:
            counts[scope]["unbound"] += count
        elif saved == current:
            counts[scope]["matching"] += count
            if model is not None:
                models[scope][model] += count
        else:
            counts[scope]["source_mismatch"] += count

    blockers = ["queued_source_mismatch"] if counts["queued"]["source_mismatch"] else []
    model = {"status": "not_checked", "queued_bound": sum(models["queued"].values()),
             "manual_bound": sum(models["manual"].values())}
    if model_identity is not None:
        if not any(models.values()):
            model["status"] = "not_applicable"
        else:
            try:
                target = model_identity()
            except ModelFailure as exc:
                model.update(status="unavailable", code=exc.code)
                if models["queued"]:
                    blockers.append("queued_model_check_unavailable")
            else:
                model.update(status="checked", **{
                    scope + "_mismatches": sum(count for saved, count in group.items() if saved != target)
                    for scope, group in models.items()
                })
                if model["queued_mismatches"]:
                    blockers.append("queued_model_mismatch")
    return {"queued": dict(counts["queued"]), "manual": dict(counts["manual"]),
            "model": model, "blockers": blockers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("store", "root", "db", "corpus"):
        parser.add_argument("--" + name, type=Path, required=True)
    add_model_port(parser)
    parser.add_argument("--check-model", action="store_true", help="Check pinned model metadata without generating")
    parser.add_argument("--output", type=Path, help="Write the report to a new file")
    args = parser.parse_args()
    check_model = None
    if args.check_model:
        check_model = lambda: hash_value(dump(Ollama(output_tokens=850, port=args.model_port).describe(timeout=2)))
    try:
        result = assess(args.store, lambda: source_snapshot(args.root, args.db, args.corpus), model_identity=check_model)
        if args.output is not None:
            write_json(args.output, result)
        else:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (OSError, ValueError, sqlite3.Error, EvidenceError):
        parser.exit(2, "Queue preflight failed. Check the existing task store and candidate evidence paths.\n")
    return 3 if result["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
