"""Compact a private backup and replay preserved tasks through the released HTTP service."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.evidence import EvidenceCatalog
from agent.release_preflight import REPO
from agent.runtime_tools import dispatch
from agent.service_smoke import read_events
from agent.task_backup import DATABASE, backup, compact, readonly, restore, verify
from agent.task_store import TaskSpec, TaskStore, execute
from agent.tasks import source_snapshot


COMPLETED_TASKS = 64


class Interrupted(Exception):
    pass


class EvidenceTransport:
    def __init__(self, root):
        self.catalog = EvidenceCatalog(root, root / "evidence.sqlite")
        self.corpus = root / "corpus.sqlite"

    def invoke(self, name, arguments, timeout):
        return dispatch(self.catalog, self.corpus, name, arguments)


def run(root, folder):
    previous = runpy.run_path(str(REPO / "agent/p56-evidence/restore_http.py"))
    application, auth, request, finish = (previous[name] for name in ("application", "auth", "request", "finish"))
    store = TaskStore(folder / "source.sqlite")
    owner, foreign = store.new_session(), store.new_session()
    transport = EvidenceTransport(root)
    signature = source_snapshot(root, root / "evidence.sqlite", root / "corpus.sqlite")
    original = request("initial-task", "GPU Event P99")
    spec = TaskSpec.model_validate(original["spec"])
    first = store.create(owner, spec, original["request_id"])["task_id"]
    for ordinal in range(COMPLETED_TASKS):
        task = first if not ordinal else store.create(owner, spec, f"completed-{ordinal}")["task_id"]
        result = execute(store, owner, task, None, transport, lambda: signature)
        assert result["status"] == "insufficient_evidence" and result["result"]["tool_calls"] == 2
    frozen_result = store.status(owner, first)
    _, history = store.event_page(owner, first, 0)
    cursor = history[-1]["id"]

    interrupted = store.create(owner, spec, "interrupted-after-first-tool")["task_id"]
    save = store.checkpoint

    def interrupt(lease, state, elapsed):
        save(lease, state, elapsed)
        if state["tool_calls"] == 1 and state["next_node"] == "tools":
            raise Interrupted

    with patch.object(store, "checkpoint", side_effect=interrupt):
        try:
            execute(store, owner, interrupted, None, transport, lambda: signature)
        except Interrupted:
            pass
        else:
            raise ValueError("The checkpoint interruption did not happen")
    assert store.status(owner, interrupted)["status"] == "queued"

    package, compressed = folder / "private-snapshot", folder / "private-compacted"
    before = backup(store.path, package)
    outcome = compact(package, compressed)
    assert before == verify(package) and outcome["snapshot"] == verify(compressed)
    assert outcome["cleared_terminal_checkpoints"] == COMPLETED_TASKS and not outcome["retained_mismatched_checkpoints"]
    assert outcome["compacted_bytes"] < outcome["source_bytes"]
    with closing(readonly(package / DATABASE, immutable=True)) as old, closing(readonly(compressed / DATABASE, immutable=True)) as new:
        for table, order in (("task_events", "seq"), ("task_queue", "seq"), ("sessions", "id"),
                             ("task_models", "task"), ("session_model_turns", "owner")):
            assert list(old.execute(f"SELECT * FROM {table} ORDER BY {order}")) == list(new.execute(f"SELECT * FROM {table} ORDER BY {order}"))
        columns = [row[1] for row in old.execute("PRAGMA table_info(tasks)") if row[1] != "checkpoint"]
        fields = ",".join(columns)
        assert list(old.execute(f"SELECT {fields} FROM tasks ORDER BY id")) == list(new.execute(f"SELECT {fields} FROM tasks ORDER BY id"))
        retained = list(new.execute("SELECT id,checkpoint FROM tasks WHERE checkpoint IS NOT NULL"))
        assert retained == list(old.execute("SELECT id,checkpoint FROM tasks WHERE id=?", (interrupted,)))
        assert len(retained) == 1 and retained[0][0] == interrupted

    restored = folder / "restored.sqlite"
    assert restore(compressed, restored) == outcome["snapshot"]
    with application(root, restored, folder / "service.log") as http:
        auth(http, foreign)
        assert http.get(f"/v1/tasks/{first}").status_code == 404
        auth(http, owner)
        assert http.get(f"/v1/tasks/{first}").raise_for_status().json() == frozen_result
        assert http.post("/v1/tasks", json=original).raise_for_status().json()["task_id"] == first
        events = read_events(http, first, cursor, wait_seconds=.6)
        assert len(events) == 1 and events[0]["id"] > cursor and events[0]["kind"] == "duplicate_request"
        resumed, _ = finish(http, interrupted)
        assert resumed["result"]["tool_calls"] == 2
        resumed_history = read_events(http, interrupted, wait_seconds=.6)
        assert [row["detail"]["cached_tool_attempts"] for row in resumed_history if row["kind"] == "resumed"] == [1]
        assert [row["detail"]["name"] for row in resumed_history if row["kind"] == "tool"] == ["list_runs", "compare_runs"]

    return {"completed_fixture_tasks":COMPLETED_TASKS, "source_bytes":outcome["source_bytes"],
            "compacted_bytes":outcome["compacted_bytes"], "cleared_terminal_checkpoints":outcome["cleared_terminal_checkpoints"],
            "checkpoint_payload_bytes_removed":outcome["checkpoint_payload_bytes_removed"], "retained_active_checkpoint":True,
            "input_snapshot_verified":True, "task_event_and_owner_rows_equal":True,
            "idempotent_request_and_sse_cursor_preserved":True, "foreign_session_404":True,
            "resumed_cached_tool_attempts":1,"model_generations":0,"new_gpu_samples":0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-compact-") as tmp:
        result = run(args.root.resolve(strict=True), Path(tmp))
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
