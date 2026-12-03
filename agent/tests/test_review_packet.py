import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from agent.eval_freeze import hash_bytes
from agent.evaluation_snapshot import encode
from agent.review_packet import FILES, IDENTITY, identity, read_packet, tool_receipt, verify_dispatch


class ReviewPacketTests(TestCase):
    def test_checks_the_external_digest_file_list_and_hashes_before_replay(self):
        files = {name: b"fixture" for name in FILES}
        commit = "1" * 40
        manifest = identity(files, commit)
        with TemporaryDirectory() as folder:
            incoming = Path(folder) / "incoming"
            incoming.mkdir()
            packet = incoming / "packet.zip"

            def pack(members):
                with ZipFile(packet, "w") as archive:
                    for name, data in members.items():
                        archive.writestr(name, data)
                    archive.writestr(IDENTITY, encode(manifest))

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
