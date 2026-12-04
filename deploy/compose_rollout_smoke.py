"""Check a disposable Compose image upgrade and a failed-start rollback."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from .compose_evidence_dispatch_smoke import history, resume, wait_result
from .compose_recovery_smoke import API, DEPLOY, MODEL, RUN, command, create, http, protocol_fixture, require_down, selection_response
from .compose_rollout import Compose, IMAGE_ID, configured_image, pinned_reference


INTERRUPT = """
import os, sys
from deploy import compose_rollout as rollout

cut = sys.argv.pop(1)
if cut == 'before_commit':
    original = rollout.checkpoint
    def checkpoint(journal, record, phase):
        original(journal, record, phase)
        if phase == 'candidate_verified':
            os._exit(79)
    rollout.checkpoint = checkpoint
elif cut == 'after_commit':
    def reopen(*args):
        os._exit(79)
    rollout.reopen = reopen
raise SystemExit(rollout.main())
"""


def candidate(container, name, *, broken=False):
    options = ["--pause=false", "--change", f"LABEL profiler.rollout.fixture={name}"]
    if broken:
        options.extend(("--change", 'ENTRYPOINT ["python","-c","raise SystemExit(42)"]'))
    reference = f'{os.environ["COMPOSE_PROJECT_NAME"]}-rollout:{name}'
    command("docker", "commit", *options, container["id"], reference)
    image = command("docker", "image", "inspect", "--format", "{{.Id}}", reference).stdout.strip()
    assert IMAGE_ID.fullmatch(image), image
    return reference, image


def invoke(image_file, reference=None, *, expected, check_model=False, interrupt=None):
    flags = ("--check-model",) if check_model else ()
    mode = ("--candidate-image", reference) if reference else ("--recover",)
    entry = ("-c", INTERRUPT, interrupt) if interrupt else ("-m", "deploy.compose_rollout")
    run = subprocess.run([
        sys.executable, *entry, "--image-file", str(image_file), *mode,
        "--drain-seconds", "18", "--startup-seconds", "18", *flags,
    ], capture_output=True, encoding="utf-8", timeout=135, check=False)
    assert run.returncode == expected, (run.returncode, run.stdout, run.stderr)
    return json.loads(run.stdout) if run.stdout else run.stderr


def check_interruptions(live, image_file, previous, task, token, answer, events):
    journal = image_file.with_name(image_file.name + ".lock")
    reference, replacement_id = candidate(previous, "interrupted")
    observations = {}
    for stage, committed in (("before_commit", False), ("after_commit", True)):
        invoke(image_file, reference, expected=79, interrupt=stage)
        assert json.loads(journal.read_bytes())["phase"] == "candidate_verified"
        interrupted = live.current()
        assert interrupted["image"] == replacement_id and interrupted["healthy"]
        assert interrupted["state"] == previous["state"]
        assert live.admission(interrupted, "status")["drained"]
        expected_image = replacement_id if committed else previous["image"]
        assert configured_image(image_file) == pinned_reference(expected_image)
        denied = http(API + "/v1/tasks", token,
                      {"request_id": stage + "-paused", "spec": {"question": "Check interruption admission"}}, expected=503)
        assert denied["error"]["code"] == "task_admission_paused"
        report = invoke(image_file, expected=0)
        assert report["status"] == ("recovered_candidate" if committed else "recovered_previous")
        assert report["active_image"] == expected_image and report["admission_open"]
        healed = live.current()
        assert healed["state"] == previous["state"] and healed["image"] == expected_image and healed["healthy"]
        assert (healed["id"] == interrupted["id"]) == committed
        assert not journal.exists()
        assert http(task, token)["result"] == answer and history(task, token) == events
        observations[stage] = {"interrupted_exit": 79, "admission_http_before_recovery": 503,
                               "outcome": report["status"], "image_verified": True,
                               "reused_candidate_container": committed, "same_result_and_event_history": True}
    return observations


def run(workdir):
    os.environ["PROFILER_SESSION_QUEUE_LIMIT"] = "1"
    base = ("-f", "deploy/compose.yaml")
    image_file = workdir / "active-profiler.json"
    current = Compose(base, image_file)
    original = current.current()
    good, good_id = candidate(original, "healthy")
    bad, bad_id = candidate(original, "failed-startup", broken=True)
    assert len({good_id, bad_id, original["image"]}) == 3
    require_down(MODEL + "/api/version")
    reached, release = threading.Event(), threading.Event()

    def prepare_answer(_):
        reached.set()
        assert release.wait(18), "Rollout did not close task admission"
        return selection_response(), 200

    token = http(API + "/v1/sessions", post=True, expected=201)["token"]
    task = create(token, "rollout-drain-current-task", f"For profiler trace {RUN}, give the recorded kernel event count.",
                  required_sources=["experiment"], budget={"total_seconds": 35, "model_timeout": 24, "model_retries": 0})
    with protocol_fixture(prepare_answer) as routes, ThreadPoolExecutor(max_workers=1) as pool:
        resume(task, token)
        try:
            assert reached.wait(8), "Task did not reach the model before rollout started"
            pending = pool.submit(invoke, image_file, good, expected=0, check_model=True)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and not pending.done():
                gate = current.admission(original, "status")
                if gate["paused"]:
                    assert gate["queue_depth"] == gate["active_leases"] == 1 and not gate["drained"]
                    denied = http(API + "/v1/tasks", token,
                                  {"request_id": "during-rollout", "spec": {"question": "Check upgrade admission"}},
                                  expected=503)
                    assert denied["error"]["code"] == "task_admission_paused"
                    concurrent = invoke(image_file, expected=2)
                    assert "already holds this image overlay" in concurrent
                    break
                time.sleep(.15)
            else:
                if pending.done():
                    pending.result()
                raise AssertionError("Rollout did not close admission with work in progress")
        finally:
            release.set()
        succeeded = pending.result(timeout=95)
        assert routes.count("/api/chat") == 1

    live = Compose(base, image_file)
    candidate_container = live.current()
    assert candidate_container["image"] == good_id and candidate_container["id"] != original["id"]
    assert candidate_container["state"] == original["state"]
    assert succeeded["status"] == "deployed" and succeeded["admission_open"] is True
    answer = wait_result(task, token, "answered")
    events = history(task, token)
    assert sum(item["kind"] == "finished" for item in events) == 1
    failed = invoke(image_file, bad, expected=3)
    assert failed["status"] == "rolled_back" and failed["failed_stage"] == "candidate_startup"
    assert failed["active_image"] == good_id and failed["admission_open"] is True
    recovered = live.current()
    assert recovered["id"] != candidate_container["id"] and recovered["image"] == good_id and recovered["healthy"]
    assert recovered["state"] == original["state"]
    assert http(task, token)["result"] == answer and history(task, token) == events
    interruptions = check_interruptions(live, image_file, recovered, task, token, answer, events)
    new_task = create(token, "after-rollout-rollback", "Read the registered profiler evidence.")
    assert http(new_task, token)["status"] == "queued"
    return {"drain_admission_http": 503, "completed_before_replacement": 1,
            "deployed_candidate_verified": True, "failed_candidate_restored_previous_image": True,
            "rollback_report": failed["status"], "existing_result_and_events_preserved": True,
            "reopened_registration_http": 201, "shared_volume_retained": True, "model_fixture": True,
            "concurrent_recovery_refused": True, "process_interruption_recovery": interruptions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args()
    assert os.environ["COMPOSE_PROJECT_NAME"].startswith("profiler-ci-")
    assert (args.workdir / "task-drain.json").is_file()
    report = run(args.workdir.resolve(strict=True))
    (args.workdir / "compose-rollout.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n",
                                                     encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
