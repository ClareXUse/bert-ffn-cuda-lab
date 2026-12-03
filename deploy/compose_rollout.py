"""Drain and replace the local Compose profiler, with image rollback before reopening."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory


SERVICE = "profiler"
TASKS = "/state/tasks.sqlite"
IMAGE_ID = re.compile(r"sha256:[a-f0-9]{64}")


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


def image_override(file, image):
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=file.parent, delete=False) as output:
            pending = Path(output.name)
            json.dump({"services": {SERVICE: {"image": image}}}, output, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        pending.replace(file)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


class Compose:
    def __init__(self, options, image_file):
        self.options = (*options, "-f", image_file) if image_file.exists() else tuple(options)

    def command(self, *args, overlay=None, timeout=20):
        options = (*self.options, "-f", overlay) if overlay is not None else self.options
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
        return {"id": row["Id"], "image": row["Image"],
                "config_hash": row["Config"]["Labels"]["com.docker.compose.config-hash"],
                "state": state["Name"], "evidence": evidence["Source"], "running": row["State"]["Running"],
                "healthy": row["State"].get("Health", {}).get("Status") == "healthy"}

    def config_hash(self):
        line = self.command("config", "--hash", SERVICE).split()
        if len(line) != 2 or line[0] != SERVICE or not re.fullmatch(r"[a-f0-9]{64}", line[1]):
            raise RolloutError("Compose did not return a profiler configuration hash")
        return line[1]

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


def pin(image):
    captured = docker("image", "inspect", "--format", "{{.Id}}", "--", image)
    if not IMAGE_ID.fullmatch(captured):
        raise RolloutError("Expected one fully available local image")
    reference = "profiler-rollout:" + captured.removeprefix("sha256:")
    docker("image", "tag", captured, reference)
    return captured, reference


def validate(container, original, image):
    if (not container["running"] or not container["healthy"] or container["image"] != image
        or (container["state"], container["evidence"]) != (original["state"], original["evidence"])):
        raise RolloutError("Runtime health, image or mounts differ from the expected profiler")


def reopen(compose, container, was_open):
    if was_open:
        try:
            state = compose.admission(container, "open")
            if state["paused"] is not False:
                raise RolloutError("Profiler did not confirm open task admission")
        except (RolloutError, OSError, ValueError, KeyError) as exc:
            raise ManualRecovery("Verify admission on the running image before attempting another rollout") from exc


def rollout(compose, image_file, image, lock, *, drain_wait, startup_wait, check_model=False):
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
    json.dump(record, lock, indent=2)
    lock.write("\n")
    lock.flush()
    os.fsync(lock.fileno())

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
            stage = "preflight"
            compose.preflight(replacement, check_model=check_model)
            stage = "candidate_startup"
            switching = True
            active = compose.activate(replacement, wait=startup_wait)
            validate(active, old, candidate)
            closed = compose.admission(active, "status")
            if not closed["drained"]:
                raise RolloutError("Candidate task admission was not closed and drained")
            if check_model:
                stage = "candidate_model"
                compose.model_ready(active)
            stage = "persist_candidate"
            image_override(image_file, candidate_pin)
        except (RolloutError, OSError, ValueError, KeyError) as failure:
            try:
                if switching:
                    active = compose.activate(recovery, wait=startup_wait)
                    validate(active, old, previous)
                    if not compose.admission(active, "status")["drained"]:
                        raise RolloutError("Previous profiler did not retain closed admission")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compose-file", action="append", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--project-name")
    parser.add_argument("--image-file", required=True, type=Path, help="Managed Compose image overlay")
    parser.add_argument("--candidate-image", required=True)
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
    lock_path = image_file.with_name(image_file.name + ".lock")
    try:
        lock = lock_path.open("x", encoding="utf-8")
    except OSError:
        parser.exit(2, f"Cannot acquire rollout state at {lock_path}. Inspect any prior rollout before retrying.\n")
    resolved = False
    try:
        with lock:
            if image_file.exists():
                saved = json.loads(image_file.read_bytes())
                services = saved.get("services") if isinstance(saved, dict) else None
                profile = services.get(SERVICE) if isinstance(services, dict) else None
                if (not isinstance(profile, dict) or not isinstance(profile.get("image"), str)
                    or set(saved) != {"services"} or set(services) != {SERVICE} or set(profile) != {"image"}):
                    raise RolloutError("The managed image overlay must only configure the profiler image")
            result = rollout(Compose(options, image_file), image_file, args.candidate_image, lock,
                             drain_wait=args.drain_seconds, startup_wait=args.startup_seconds,
                             check_model=args.check_model)
        resolved = True
    except ManualRecovery as exc:
        parser.exit(2, f"{exc}. Recovery image and prior admission are recorded in {lock_path}.\n")
    except (RolloutError, ValueError, KeyError, OSError) as exc:
        resolved = True
        parser.exit(2, f"Compose rollout failed: {exc}\n")
    finally:
        if resolved:
            lock_path.unlink(missing_ok=True)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "deployed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
