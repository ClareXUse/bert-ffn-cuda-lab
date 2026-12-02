from argparse import ArgumentTypeError
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent.assemble_development import assemble
from agent.eval_freeze import FreezeError
from agent.release_preflight import MANIFEST, REPO, checked_file, loopback_url, verify_snapshot


class ReleasePreflightTests(unittest.TestCase):
    def test_release_manifest_regenerates_the_published_public_bundle(self):
        recipe = json.loads(MANIFEST.read_bytes())
        checked_file(recipe["evaluation_config"])
        checked_file(recipe["rubric"])
        members = [tuple(REPO / file for file in pair) for pair in recipe["development_members"]]
        with TemporaryDirectory() as tmp:
            rebuilt = assemble(members, Path(tmp) / "development")
            self.assertEqual(rebuilt, recipe["development_bundle"])

    def test_frozen_snapshot_gate_runs_before_optional_model_check(self):
        config = {"implementation": {}, "arms": ["rag"], "source_snapshot": "candidate"}
        with patch("agent.release_preflight.source_snapshot", return_value="candidate") as snapshot, patch(
            "agent.release_preflight.model_and_config", return_value=(None, config)
        ) as model:
            verify_snapshot(Path("prepared"), config)
            model.assert_not_called()
            verify_snapshot(Path("prepared"), config, check_model=True)
            model.assert_called_once()
            snapshot.return_value = "other"
            with self.assertRaisesRegex(FreezeError, "Rebuilt evidence differs"):
                verify_snapshot(Path("prepared"), config, check_model=True)
            model.assert_called_once()

    def test_optional_service_url_uses_the_loopback_origin(self):
        self.assertEqual(loopback_url("http://127.0.0.1:8765/"), "http://127.0.0.1:8765")
        for url in ("https://127.0.0.1:8765", "http://example.org", "http://localhost/v1"):
            with self.subTest(url=url), self.assertRaises(ArgumentTypeError):
                loopback_url(url)
