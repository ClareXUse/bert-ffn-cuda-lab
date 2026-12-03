"""Drain and replace the local Compose profiler, with image rollback before reopening."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory


SERVICE = "profiler"
TASKS = "/state/tasks.sqlite"
IMAGE_ID = re.compile(r"sha256:[a-f0-9]{64}")
JOURNAL_VERSION = 1


class RolloutError(RuntimeError):
    """A rollout prerequisite or step failed."""


class ManualRecovery(RolloutError):
    """A state transition needs operator reconciliation before another rollout."""


def docker(*args, timeout=20):
    try:
        reply = subprocess.run(["docker", *map(str, args)], capture_output=True, encoding="utf-8",
                               check=False, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RolloutError("Docker could not complete the operation within its budget") from exc
    if reply.returncode:
        raise RolloutError(f"Docker returned exit code {reply.returncode}")
    return reply.stdout.strip()


@contextmanager
def rollout_guard(path):
    with path.open("a+b") as mutex:
        try:
            if os.name == "nt":
                import msvcrt

                mutex.seek(0)
                msvcrt.locking(mutex.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(mutex.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RolloutError("A rollout or recovery already holds this image overlay") from exc
        yield


def write_atomic(file, value):
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=file.parent, delete=False) as output:
            pending = Path(output.name)
            json.dump(value, output, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        pending.replace(file)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def image_override(file, image):
    write_atomic(file, {"services": {SERVICE: {"image": image}}})


def configured_image(file):
    if not file.exists():
        return None
    saved = json.loads(file.read_bytes())
    services = saved.get("services") if isinstance(saved, dict) else None
    profile = services.get(SERVICE) if isinstance(services, dict) else None
    if (not isinstance(profile, dict) or not isinstance(profile.get("image"), str)
        or set(saved) != {"services"} or set(services) != {SERVICE} or set(profile) != {"image"}):
        raise RolloutError("The managed image overlay must only configure the profiler image")
    return profile["image"]


class Compose:
    def __init__(self, options, image_file):
        self.base_options = tuple(options)
        self.image_file = image_file

    def command(self, *args, overlay=None, timeout=20, base=False):
        options = self.base_options
        if not base and self.image_file.exists():
            options = (*options, "-f", self.image_file)
        if overlay is not None:
            options = (*options, "-f", overlay)
        return docker("compose", *options, *args, timeout=timeout)

    def current(self, *, overlay=None):
        ids = self.command("ps", "--all", "--quiet", SERVICE, overlay=overlay).splitlines()
        if len(ids) != 1 or not ids[0]:
            raise RolloutError("Expected a single profiler container in this Compose project")
        row, = json.loads(docker("inspect", "--type", "container", ids[0]))
        mounts = {mount["Destination"]: mount for mount in row["Mounts"]}
        state = mounts.get("/state", {})
        evidence = mounts.get("/evidence", {})
        if (state.get("Type") != "volume" or not state.get("Name") or state.get("RW") is not True
            or evidence.get("Type") != "bind" or not evidence.get("Source") or evidence.get("RW") is not False
            or not IMAGE_ID.fullmatch(row["Image"])):
            raise RolloutError("Profiler must use its named task volume and read-only evidence bind")
        return {"id": row["Id"], "image": row["Image"], "project": row["Config"]["Labels"]["com.docker.compose.project"],
                "config_hash": row["Config"]["Labels"]["com.docker.compose.config-hash"],
                "state": state["Name"], "evidence": evidence["Source"], "running": row["State"]["Running"],
                "healthy": row["State"].get("Health", {}).get("Status") == "healthy"}

    def config_hash(self, *, overlay=None, base=False):
        line = self.command("config", "--hash", SERVICE, overlay=overlay, base=base).split()
        if len(line) != 2 or line[0] != SERVICE or not re.fullmatch(r"[a-f0-9]{64}", line[1]):
            raise RolloutError("Compose did not return a profiler configuration hash")
        return line[1]

    def deployment(self, container):
        volume, = json.loads(docker("volume", "inspect", container["state"]))
        engine = docker("info", "--format", "{{.ID}}")
        if not engine or not volume.get("CreatedAt"):
            raise RolloutError("Could not identify the Docker engine or task volume")
        return {**{key: container[key] for key in ("project", "state", "evidence")}, "engine": engine,
                "volume_created_at": volume["CreatedAt"], "base_config_hash": self.config_hash(base=True)}

    def admission(self, container, action, *, wait=0):
        extra = ("--wait-seconds", str(wait)) if wait else ()
        return json.loads(docker("exec", container["id"], "python", "-m", "agent.task_admission",
                                 "--store", TASKS, action, *extra, timeout=max(20, wait + 5)))

    def preflight(self, overlay, *, check_model):
        extra = ("--check-model",) if check_model else ()
        report = json.loads(self.command(
            "run", "--rm", "--no-deps", "--pull", "never", "-T", "--interactive=false", "--entrypoint", "python",
            SERVICE, "-m", "agent.queue_preflight", "--store", TASKS, "--root", "/evidence",
            "--db", "/evidence/evidence.sqlite", "--corpus", "/evidence/corpus.sqlite", *extra,
            overlay=overlay, timeout=60,
        ))
        if report["blockers"]:
            raise RolloutError("The candidate queue preflight reported blockers")
        return report

    def model_ready(self, container):
        source = (
            "import os, json; from agent.readiness import model_status; "
            "print(json.dumps(model_status(int(os.environ.get('PROFILER_MODEL_PORT', '11434')))))"
        )
        checks = json.loads(docker("exec", container["id"], "python", "-c", source))
        if checks["model"]["status"] != "ready":
            raise RolloutError("Candidate model readiness failed: " + checks["model"]["code"])

    def activate(self, overlay, *, wait):
        self.command("up", "--no-build", "--pull", "never", "--no-deps", "--force-recreate",
                     "--wait", "--wait-timeout", wait, SERVICE, overlay=overlay, timeout=wait + 25)
        return self.current(overlay=overlay)


def image_id(image):
    captured = docker("image", "inspect", "--format", "{{.Id}}", "--", image)
    if not IMAGE_ID.fullmatch(captured):
        raise RolloutError("Expected one fully available local image")
    return captured


def pinned_reference(image):
    if not isinstance(image, str) or not IMAGE_ID.fullmatch(image):
        raise RolloutError("Invalid recorded immutable image identifier")
    return "profiler-rollout:" + image.removeprefix("sha256:")


def pin(image):
    captured = image_id(image)
    reference = pinned_reference(captured)
    docker("image", "tag", captured, reference)
    return captured, reference


def validate(container, original, image):
    if (not container["running"] or not container["healthy"] or container["image"] != image
        or (container["state"], container["evidence"]) != (original["state"], original["evidence"])):
        raise RolloutError("Runtime health, image or mounts differ from the expected profiler")


def verify_active(compose, active, deployment, image, overlay):
    validate(active, deployment, image)
    if compose.deployment(active) != deployment or active["config_hash"] != compose.config_hash(overlay=overlay):
        raise RolloutError("Active task volume or Compose configuration differs from the verified deployment")


def reopen(compose, container, was_open):
    if was_open:
        try:
            state = compose.admission(container, "open")
            if state["paused"] is not False:
                raise RolloutError("Profiler did not confirm open task admission")
        except (RolloutError, OSError, ValueError, KeyError) as exc:
            raise ManualRecovery("Verify admission on the running image before attempting another rollout") from exc


def checkpoint(journal, record, phase):
    write_atomic(journal, record | {"phase": phase})


def rollout(compose, image_file, image, journal, *, drain_wait, startup_wait, check_model=False):
    old = compose.current()
    validate(old, old, old["image"])
    if compose.config_hash() != old["config_hash"]:
        raise RolloutError("The supplied Compose configuration differs from the running profiler")
    was_open = compose.admission(old, "status")["paused"] is False
    previous, old_pin = pin(old["image"])
    candidate, candidate_pin = pin(image)
    if candidate == previous:
        raise RolloutError("The requested image is already running")
    record = {"previous_image": previous, "previous_pin": old_pin, "candidate_image": candidate,
              "candidate_pin": candidate_pin, "admission_was_open": was_open}
    recovery_record = record | {"version": JOURNAL_VERSION, "deployment": compose.deployment(old),
                                "initial_overlay": configured_image(image_file), "original_container": old["id"],
                                "check_model": check_model}
    checkpoint(journal, recovery_record, "closing")

    with TemporaryDirectory(prefix=".rollout-", dir=image_file.parent) as scratch:
        replacement, recovery = Path(scratch) / "candidate.json", Path(scratch) / "previous.json"
        image_override(replacement, candidate_pin)
        image_override(recovery, old_pin)
        stage = "drain"
        switching = False
        try:
            drained = compose.admission(old, "close", wait=drain_wait)
            if not drained["drained"]:
                raise RolloutError("Task admission did not finish draining")
            checkpoint(journal, recovery_record, "closed")
            stage = "preflight"
            compose.preflight(replacement, check_model=check_model)
            stage = "candidate_startup"
            checkpoint(journal, recovery_record, "switching")
            switching = True
            active = compose.activate(replacement, wait=startup_wait)
            verify_active(compose, active, recovery_record["deployment"], candidate, replacement)
            closed = compose.admission(active, "status")
            if not closed["drained"]:
                raise RolloutError("Candidate task admission was not closed and drained")
            if check_model:
                stage = "candidate_model"
                compose.model_ready(active)
            stage = "persist_candidate"
            checkpoint(journal, recovery_record, "candidate_verified")
            image_override(image_file, candidate_pin)
        except (RolloutError, OSError, ValueError, KeyError) as failure:
            try:
                if switching:
                    checkpoint(journal, recovery_record, "rolling_back")
                    active = compose.activate(recovery, wait=startup_wait)
                    verify_active(compose, active, recovery_record["deployment"], previous, recovery)
                    if not compose.admission(active, "status")["drained"]:
                        raise RolloutError("Previous profiler did not retain closed admission")
                    checkpoint(journal, recovery_record, "previous_verified")
                    image_override(image_file, old_pin)
                else:
                    active = compose.current()
                    validate(active, old, previous)
                    if active["id"] != old["id"]:
                        raise RolloutError("The previous profiler changed during preflight")
            except (RolloutError, OSError, ValueError, KeyError) as exc:
                raise ManualRecovery("Could not confirm the previous image and its admission state") from exc
            reopen(compose, active, was_open)
            return record | {"status": "rolled_back" if switching else "previous_unchanged", "failed_stage": stage,
                             "failure": str(failure),
                             "active_image": previous, "admission_open": was_open}
        reopen(compose, active, was_open)
    return record | {"status": "deployed", "active_image": candidate, "admission_open": was_open}


def recover(compose, image_file, journal, *, startup_wait):
    record = json.loads(journal.read_bytes())
    if not isinstance(record, dict) or record.get("version") != JOURNAL_VERSION:
        raise RolloutError("This journal does not support automated recovery")
    phase = record["phase"]
    if phase not in {"closing", "closed", "candidate_verified", "previous_verified"}:
        raise RolloutError("A Compose image change was in progress. Reconcile the Docker operation before recovery")
    previous, candidate = record["previous_image"], record["candidate_image"]
    old_pin, candidate_pin = pinned_reference(previous), pinned_reference(candidate)
    was_open = record["admission_was_open"]
    check_model = record["check_model"]
    if (old_pin != record["previous_pin"] or candidate_pin != record["candidate_pin"] or previous == candidate
            or type(was_open) is not bool or type(check_model) is not bool):
        raise RolloutError("Invalid rollout recovery journal")
    overlay = configured_image(image_file)
    if overlay not in {record["initial_overlay"], old_pin, candidate_pin}:
        raise RolloutError("The managed image overlay changed outside this rollout")
    current = compose.current()
    if compose.deployment(current) != record["deployment"]:
        raise RolloutError("Docker engine, Compose configuration or mounted evidence and tasks differ from the journal")
    expected = candidate if phase == "candidate_verified" else previous
    validate(current, record["deployment"], expected)
    resume_old = phase in {"closing", "closed"}
    if resume_old and (current["id"] != record["original_container"] or overlay != record["initial_overlay"]):
        raise RolloutError("The original container or image overlay changed before replacement")
    committed = phase == "candidate_verified" and overlay == candidate_pin
    paused = compose.admission(current, "status")
    if (phase == "closing" or (phase == "candidate_verified" and not committed)) and paused["paused"] is not True:
        raise RolloutError("Cannot confirm that the interrupted rollout closed admission")
    if not was_open and paused["paused"] is not True:
        raise RolloutError("Operator-paused admission changed outside this rollout")
    with TemporaryDirectory(prefix=".rollout-recovery-", dir=image_file.parent) as scratch:
        selected = Path(scratch) / "selected.json"
        image_override(selected, candidate_pin if phase == "candidate_verified" else old_pin)
        expected_hash = compose.config_hash(overlay=None if resume_old else selected)
        if current["config_hash"] != expected_hash:
            raise RolloutError("Running container configuration differs from the recovery image")
        if phase == "candidate_verified" and not committed:
            if not paused["drained"] or image_id(old_pin) != previous:
                raise RolloutError("Cannot verify a drained task volume and previous image for rollback")
            image_override(selected, old_pin)
            checkpoint(journal, record, "rolling_back")
            current = compose.activate(selected, wait=startup_wait)
            verify_active(compose, current, record["deployment"], previous, selected)
            if not compose.admission(current, "status")["drained"]:
                raise RolloutError("Restored profiler did not retain drained admission")
            checkpoint(journal, record, "previous_verified")
        if committed and check_model:
            compose.model_ready(current)
        if not resume_old and not committed:
            image_override(image_file, old_pin)
        reopen(compose, current, was_open)
    return {"status": "recovered_candidate" if committed else "recovered_previous", "recovered_phase": phase,
            "active_image": current["image"], "admission_open": was_open}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compose-file", action="append", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--project-name")
    parser.add_argument("--image-file", required=True, type=Path, help="Managed Compose image overlay")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--candidate-image")
    mode.add_argument("--recover", action="store_true", help="Reconcile a prior rollout from its durable journal")
    parser.add_argument("--drain-seconds", type=int, default=30)
    parser.add_argument("--startup-seconds", type=int, default=40)
    parser.add_argument("--check-model", action="store_true")
    args = parser.parse_args()
    if args.drain_seconds < 1 or args.startup_seconds < 1:
        parser.error("Use positive timeout values")
    options = []
    if args.env_file:
        options.extend(("--env-file", args.env_file.resolve()))
    if args.project_name:
        options.extend(("--project-name", args.project_name))
    for file in args.compose_file or [Path("deploy/compose.yaml")]:
        options.extend(("-f", file.resolve()))
    image_file = args.image_file.resolve()
    journal = image_file.with_name(image_file.name + ".lock")
    mutex = image_file.with_name(image_file.name + ".mutex")
    try:
        with rollout_guard(mutex):
            compose = Compose(options, image_file)
            if args.recover:
                if not journal.is_file():
                    raise RolloutError("No interrupted rollout journal was found")
                result = recover(compose, image_file, journal, startup_wait=args.startup_seconds)
            elif journal.exists():
                raise RolloutError("An interrupted rollout journal exists. Use --recover to inspect it")
            else:
                result = rollout(compose, image_file, args.candidate_image, journal, drain_wait=args.drain_seconds,
                                 startup_wait=args.startup_seconds, check_model=args.check_model)
            journal.unlink(missing_ok=True)
    except ManualRecovery as exc:
        parser.exit(2, f"{exc}. Recovery image and prior admission are recorded in {journal}.\n")
    except (RolloutError, ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"Compose rollout failed: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 3 if result["status"] in {"rolled_back", "previous_unchanged"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
