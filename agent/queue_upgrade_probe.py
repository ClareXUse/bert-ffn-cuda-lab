"""Compare guarded and unguarded startup against a real predecessor checkpoint."""

import argparse
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from zipfile import ZipFile

import httpx

from .assemble_development import write_json
from .model_outage_probe import observe, service
from .model_retry_probe import model_fixture, submit, wait_for
from .observability import replay
from .service_smoke import read_events
from .task_backup import readonly


PREDECESSOR = "be0c423494223441a4709fa923039c000b4b3eb9"


def predecessor(workdir, output, git_dir):
    git = ["git"] if git_dir is None else ["git", "--git-dir", str(git_dir.resolve(strict=True))]
    archive = subprocess.check_output([*git, "archive", "--format=zip", PREDECESSOR, "agent", "scripts"],
                                      cwd=workdir, timeout=35)
    with ZipFile(BytesIO(archive)) as files:
        files.extractall(output)


def inspect_store(path, task_id):
    with closing(readonly(path)) as db:
        db.execute("BEGIN")
        task = db.execute("SELECT status,snapshot,checkpoint,result FROM tasks WHERE id=?", (task_id,)).fetchone()
        queue = db.execute("SELECT seq FROM task_queue WHERE task=?", (task_id,)).fetchone()
        model = db.execute("SELECT fingerprint FROM task_models WHERE task=?", (task_id,)).fetchone()
        events = db.execute("SELECT seq,kind,detail FROM task_events WHERE task=? ORDER BY seq", (task_id,)).fetchall()
    return task, queue, model, events


def candidate_command(module, workdir, root, store, *, options=()):
    return subprocess.run([sys.executable, "-m", module, "--root", str(root),
                           "--db", str(root / "evidence.sqlite"), "--corpus", str(root / "corpus.sqlite"),
                           "--store", str(store), *options], cwd=workdir, capture_output=True,
                          encoding="utf-8", timeout=20, check=False)


def exercise(client, old, target, scratch, root, http_port, model, entered, release):
    port, fixture = model
    keep, discard = scratch / "guarded", scratch / "unguarded"
    keep.mkdir()
    discard.mkdir()
    store = keep / "tasks.sqlite"
    common = (client, http_port, None, None, root, root / "evidence.sqlite", root / "corpus.sqlite")
    model_args = ("--model-port", str(port))
    with service(old, keep, *common, options=model_args) as process:
        token = client.post("/v1/sessions").raise_for_status().json()["token"]
        client.headers["Authorization"] = "Bearer " + token
        task_id = submit(client, "upgrade-checkpoint", budget=60, opt_in=False)
        assert entered.wait(10), "The predecessor did not reach model generation"
        initial = read_events(client, task_id, wait_seconds=.15)
        assert initial[-1]["kind"] == "checkpoint"
        assert initial[-1]["detail"] == {"next_node": "model", "tool_attempts": 1}
        process.kill()
        assert process.wait(timeout=10) != 0
    release.set()
    saved = inspect_store(store, task_id)
    assert saved[0][0] == "running" and saved[0][2] is not None and all(saved)
    with closing(readonly(store)) as source, closing(sqlite3.connect(discard / store.name)) as copy:
        source.backup(copy)

    earlier = candidate_command("agent.queue_preflight", target, root, store,
                                options=(*model_args, "--check-model"))
    assert earlier.returncode == 3, earlier.stderr
    assessment = json.loads(earlier.stdout)
    assert assessment["queued"] == {"unbound": 0, "matching": 0, "source_mismatch": 1}
    assert assessment["blockers"] == ["queued_source_mismatch"]
    protected = candidate_command("agent.service", target, root, store,
                                   options=(*model_args, "--port", str(http_port)))
    assert protected.returncode == 3 and "Queue preflight blocked startup" in protected.stderr, protected.stderr
    assert inspect_store(store, task_id) == saved
    assert fixture["calls"].count("/api/chat") == 1

    task_path = "/v1/tasks/" + task_id
    with service(target, discard, *common, options=(*model_args, "--allow-incompatible-queue")):
        failed = observe(client, task_path, "source_changed", after=initial[-1]["id"])
    assert failed["status"] == "failed" and failed["result"]["stop_reason"] == "source_changed"
    assert inspect_store(discard / store.name, task_id)[1] is None
    assert fixture["calls"].count("/api/chat") == 1
    assert inspect_store(store, task_id) == saved

    with service(old, keep, *common, options=model_args):
        completed = wait_for(client, task_id, "finished", cursor=initial[-1]["id"])
        all_events = read_events(client, task_id, wait_seconds=.2)
    assert completed["status"] == "answered" and all_events[:len(initial)] == initial
    assert len([event for event in all_events if event["kind"] == "tool"]) == 1
    reused = [event["detail"]["cached_tool_attempts"] for event in all_events if event["kind"] == "resumed"]
    assert reused == [1] and fixture["calls"].count("/api/chat") == 2
    replay(completed["result"], require_references=True)
    metric = completed["result"]["answer"]["claims"][0]["trace_metrics"]
    assert metric == [{"field": "kernel_events", "value": 639, "unit": "count"}]
    return {"predecessor": PREDECESSOR, "model_fixture": True, "preflight": assessment,
            "guarded_exit_code": protected.returncode, "queue_and_checkpoint_preserved": True,
            "unguarded": {"status": failed["status"], "stop_reason": failed["result"]["stop_reason"],
                          "dispatch_entry_retained": False},
            "restarted_predecessor": {"status": completed["status"], "cached_tool_attempts": reused[0],
                                      "new_tool_attempts": 0, "trace_metric": metric[0]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--git-dir", type=Path, help="Git object store when running from a mounted worktree")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    target = Path.cwd()
    entered, release = Event(), Event()

    def pause():
        entered.set()
        release.wait(24)

    with TemporaryDirectory(prefix="profiler-queue-upgrade-") as directory, model_fixture(before_chat=pause) as model:
        scratch = Path(directory)
        old = scratch / "previous"
        predecessor(target, old, args.git_dir)
        model[1]["mode"] = "ready"
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            http_port = reserved.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{http_port}", timeout=8, trust_env=False,
                          headers={"Connection": "close"}) as client:
            try:
                report = exercise(client, old, target, scratch, root, http_port, model, entered, release)
            finally:
                release.set()
    write_json(args.output, report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
