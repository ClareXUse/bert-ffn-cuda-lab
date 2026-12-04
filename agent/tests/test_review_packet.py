from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from agent.eval_freeze import hash_bytes
from agent.evaluation_snapshot import encode
from agent.review_packet import (
    FILES, IDENTITY, LEGACY_FILES, LEGACY_FORMAT, TRANSPORT_FILES, TRANSPORT_FORMAT,
    PORTABLE_PACKET_FILES, PORTABLE_TASK_FORMAT, RECOVERY_FORMAT, RECOVERY_PACKET_FILES, TIMING_FORMAT, TIMING_PACKET_FILES,
    identity, read_packet, tool_receipt, verify_dispatch,
)
from agent.review_operations import verify_readiness, verify_recovery


class ReviewPacketTests(TestCase):
    def test_checks_the_external_digest_file_list_and_hashes_before_replay(self):
        files = {name: b"fixture" for name in FILES}
        commit = "1" * 40
        manifest = identity(files, commit)
        with TemporaryDirectory() as folder:
            incoming = Path(folder) / "incoming"
            incoming.mkdir()
            packet = incoming / "packet.zip"

            def pack(members, index=manifest):
                with ZipFile(packet, "w") as archive:
                    for name, data in members.items():
                        archive.writestr(name, data)
                    archive.writestr(IDENTITY, encode(index))

            pack(files)
            digest = hash_bytes(packet.read_bytes())
            self.assertEqual(read_packet(packet, digest.upper()), (files, manifest, digest))
            with self.assertRaisesRegex(ValueError, "supplied SHA-256"):
                read_packet(packet, "0" * 64)
            pack(files | {"PREVIEW.html": b"changed"})
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                read_packet(packet)
            pack(files | {"../private.json": b"unexpected"})
            with self.assertRaisesRegex(ValueError, "ZIP members"):
                read_packet(packet)
            self.assertFalse((Path(folder) / "private.json").exists())
            for names, format in ((LEGACY_FILES, LEGACY_FORMAT), (TRANSPORT_FILES, TRANSPORT_FORMAT),
                                  (TIMING_PACKET_FILES, TIMING_FORMAT), (RECOVERY_PACKET_FILES, RECOVERY_FORMAT),
                                  (PORTABLE_PACKET_FILES, PORTABLE_TASK_FORMAT)):
                old_files = {name: files[name] for name in names}
                legacy = identity(old_files, commit, format=format)
                pack(old_files, legacy)
                self.assertEqual(read_packet(packet)[:2], (old_files, legacy))
            pack(old_files)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                read_packet(packet)

    def test_replays_dispatch_order_even_if_a_changed_summary_is_resealed(self):
        source = Path(__file__).resolve().parents[2] / "deploy/p62-evidence/windows-receipts.zip"
        with ZipFile(source) as archive:
            report = json.loads(archive.read("session-dispatch.json"))
        result = report["fifo"]["receipts"]["A0"]["result"]
        receipt_digest = tool_receipt(result, "summarize_trace")
        self.assertEqual(verify_dispatch(report, receipt_digest), 24)
        report["session-round-robin"]["first_dispatch_positions"]["B"] = 2
        with self.assertRaisesRegex(ValueError, "cannot be replayed"):
            verify_dispatch(report, receipt_digest)

    def test_rechecks_readiness_and_recovery_after_a_manifest_could_be_resealed(self):
        root = Path(__file__).resolve().parents[1]
        with ZipFile(root / "p71-evidence/windows-operations.zip") as archive:
            checks = json.loads(archive.read("readiness.json"))
            recovery = json.loads(archive.read("model-retry.json"))
        preview = root / "p59-evidence/examples"
        comparison = json.loads((preview / "receipts/registered-comparison.json").read_bytes())
        preflight = json.loads((preview / "preflight/preflight.json").read_bytes())
        trace = next(row["sha256"] for row in preflight["tool_receipts"]
                     if row["tool"] == "summarize_trace" and row["status"] == "ok")
        self.assertEqual(verify_readiness(checks, comparison), 19)
        self.assertEqual(verify_recovery(recovery, trace), 7)
        checks["readiness"]["burst"]["response_statuses"][0] = 503
        with self.assertRaisesRegex(ValueError, "burst"):
            verify_readiness(checks, comparison)
        for changed in ("backoff", "duplicate dispatch", "missing evidence receipt"):
            tampered = deepcopy(recovery)
            if changed == "backoff":
                start = next(row for row in tampered["recovered"]["events"] if row["kind"] == "resumed")
                start["at"] = 0
            elif changed == "duplicate dispatch":
                tampered["recovered"]["events"][0]["kind"] = "dispatch_requested"
            else:
                tampered["controls"]["evidence"]["result"]["trace"].clear()
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                verify_recovery(tampered, trace)
