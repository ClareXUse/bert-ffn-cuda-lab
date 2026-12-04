import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from deploy.compose_rollout import (ManualRecovery, RolloutError, checkpoint, image_override, pinned_reference,
                                    recover, rollout, rollout_guard)


OLD, NEW = "sha256:" + "a" * 64, "sha256:" + "b" * 64


class Fixture:
    def __init__(self, *, paused=False, failure=None):
        self.paused = paused
        self.failure = failure
        self.commands = []
        self.active = OLD

    def current(self):
        return {"id": self.active, "image": self.active, "config_hash": "config", "state": "tasks",
                "evidence": "/evidence-local", "running": True, "healthy": True, "project": "fixture"}

    def config_hash(self, *, overlay=None, base=False):
        return "config"

    def deployment(self, container):
        return {"state": container["state"], "evidence": container["evidence"], "engine": "fixture"}

    def admission(self, container, action, *, wait=0):
        self.commands.append((container["image"], action))
        if action == "close":
            self.paused = True
        elif action == "open":
            if self.failure == "reopen":
                raise RolloutError("ambiguous status")
            self.paused = False
        return {"paused": self.paused, "drained": self.paused}

    def preflight(self, overlay, *, check_model):
        self.commands.append("preflight")
        if self.failure == "preflight":
            raise RolloutError("new config invalid")

    def activate(self, overlay, *, wait):
        profile = json.loads(overlay.read_bytes())["services"]["profiler"]["image"]
        image = "old" if profile in {"old", pinned_reference(OLD)} else "new"
        self.commands.append("activate-" + image)
        if not self.paused:
            raise AssertionError("Activated a container while admission was open")
        if image == "new" and self.failure in {"candidate", "rollback"}:
            raise RolloutError("candidate unhealthy")
        if image == "old" and self.failure == "rollback":
            raise RolloutError("previous unavailable")
        self.active = NEW if image == "new" else OLD
        return self.current()

    def model_ready(self, container):
        self.commands.append((container["image"], "model"))
        if self.failure == "model":
            raise RolloutError("model not ready")


class ComposeRolloutTests(unittest.TestCase):
    def exercise(self, fixture, path, *, check_model=False):
        with patch("deploy.compose_rollout.pin", side_effect=[(OLD, "old"), (NEW, "new")]):
            return rollout(fixture, path, "candidate", path.with_suffix(".lock"), drain_wait=3, startup_wait=3,
                           check_model=check_model)

    def test_failed_candidate_restores_the_prior_pin_before_opening(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "active.json"
            fixture = Fixture(failure="candidate")
            result = self.exercise(fixture, file)
            self.assertEqual(result["status"], "rolled_back")
            self.assertEqual(result["failed_stage"], "candidate_startup")
            self.assertEqual(fixture.commands, [(OLD, "status"), (OLD, "close"), "preflight", "activate-new",
                                                "activate-old", (OLD, "status"), (OLD, "open")])
            self.assertEqual(json.loads(file.read_bytes()), {"services": {"profiler": {"image": "old"}}})

    def test_preflight_failure_does_not_replace_the_running_container(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "active.json"
            fixture = Fixture(failure="preflight")
            result = self.exercise(fixture, file)
            self.assertEqual(result["status"], "previous_unchanged")
            self.assertEqual(fixture.commands, [(OLD, "status"), (OLD, "close"), "preflight", (OLD, "open")])
            self.assertFalse(file.exists())

    def test_success_preserves_an_existing_operator_pause(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "active.json"
            fixture = Fixture(paused=True)
            result = self.exercise(fixture, file)
            self.assertEqual(result["status"], "deployed")
            self.assertFalse(result["admission_open"])
            self.assertTrue(fixture.paused)
            self.assertEqual(json.loads(file.read_bytes()), {"services": {"profiler": {"image": "new"}}})

    def test_failed_reopen_keeps_the_healthy_candidate(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "active.json"
            fixture = Fixture(failure="reopen")
            with self.assertRaises(ManualRecovery):
                self.exercise(fixture, file)
            self.assertEqual(fixture.active, NEW)
            self.assertNotIn("activate-old", fixture.commands)

    def test_failed_rollback_keeps_admission_closed(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "active.json"
            fixture = Fixture(failure="rollback")
            with self.assertRaises(ManualRecovery):
                self.exercise(fixture, file)
            self.assertTrue(fixture.paused)
            self.assertNotIn((OLD, "open"), fixture.commands)

    def test_requested_model_check_happens_while_candidate_admission_is_closed(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "active.json"
            fixture = Fixture(failure="model")
            result = self.exercise(fixture, file, check_model=True)
            self.assertEqual(result["status"], "rolled_back")
            self.assertEqual(result["failed_stage"], "candidate_model")
            self.assertNotIn((NEW, "open"), fixture.commands)
            self.assertEqual(fixture.commands[-4:], [(NEW, "model"), "activate-old", (OLD, "status"), (OLD, "open")])

    def recovery_journal(self, file, fixture, phase, *, was_open=True):
        journal = file.with_suffix(".lock")
        checkpoint(journal, {"version": 1, "deployment": fixture.deployment(fixture.current()),
                             "previous_image": OLD, "previous_pin": pinned_reference(OLD), "candidate_image": NEW,
                             "candidate_pin": pinned_reference(NEW), "initial_overlay": None, "original_container": OLD,
                             "check_model": True, "admission_was_open": was_open}, phase)
        return journal

    def test_recovery_uses_persisted_overlay_as_commit_point(self):
        for committed in (False, True):
            with self.subTest(committed=committed), TemporaryDirectory() as directory:
                file = Path(directory) / "active.json"
                fixture = Fixture(paused=True)
                fixture.active = NEW
                journal = self.recovery_journal(file, fixture, "candidate_verified")
                if committed:
                    image_override(file, pinned_reference(NEW))
                with patch("deploy.compose_rollout.image_id", return_value=OLD):
                    result = recover(fixture, file, journal, startup_wait=3)
                self.assertEqual(result["status"], "recovered_candidate" if committed else "recovered_previous")
                self.assertEqual(result["active_image"], NEW if committed else OLD)
                self.assertTrue(result["admission_open"])
                self.assertEqual(fixture.commands[-1], (result["active_image"], "open"))
                self.assertEqual("activate-old" in fixture.commands, not committed)

    def test_recovery_respects_operator_pause_and_refuses_inflight_image_change(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "active.json"
            fixture = Fixture(paused=True)
            journal = self.recovery_journal(file, fixture, "switching", was_open=False)
            with self.assertRaisesRegex(RolloutError, "image change was in progress"):
                recover(fixture, file, journal, startup_wait=3)
            self.assertFalse(fixture.commands)
            journal = self.recovery_journal(file, fixture, "closed", was_open=False)
            result = recover(fixture, file, journal, startup_wait=3)
            self.assertFalse(result["admission_open"])
            self.assertEqual(fixture.commands, [(OLD, "status")])

    def test_recovery_refuses_a_replaced_volume_before_reopening(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "active.json"
            fixture = Fixture(paused=True)
            journal = self.recovery_journal(file, fixture, "closed")
            recorded = json.loads(journal.read_bytes())
            checkpoint(journal, recorded | {"deployment": recorded["deployment"] | {"state": "replaced"}}, "closed")
            with self.assertRaisesRegex(RolloutError, "mounted evidence and tasks differ"):
                recover(fixture, file, journal, startup_wait=3)
            self.assertFalse(fixture.commands)

    def test_rollout_mutex_rejects_another_writer_and_releases_after_exit(self):
        with TemporaryDirectory() as directory:
            mutex = Path(directory) / "active.json.mutex"
            with rollout_guard(mutex), self.assertRaisesRegex(RolloutError, "already holds"):
                with rollout_guard(mutex):
                    self.fail("An active rollout mutex was acquired twice")
            with rollout_guard(mutex):
                self.assertTrue(mutex.exists())
