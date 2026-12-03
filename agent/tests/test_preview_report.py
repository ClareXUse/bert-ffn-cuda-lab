import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest import TestCase

from agent.preview_report import references, write_report


EXAMPLE = Path(__file__).resolve().parents[1] / "p59-evidence/examples"


class PreviewReportTests(TestCase):
    def test_builds_a_standalone_report_from_real_receipts(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "preview.html"
            write_report(EXAMPLE, output)
            page = output.read_text(encoding="utf-8")
            self.assertIn("<style>", page)
            self.assertNotIn("<script", page)
            for text in ("joint-p00", "partial-trace", "unregistered-p99", "639", "2.7197 ms",
                         "完整回执", "工具与 SSE 记录", "独立留出题"):
                self.assertIn(text, page)

    def test_holds_output_if_a_receipt_or_its_path_changed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            preview = copytree(EXAMPLE, root / "input")
            output = root / "preview.html"
            raw = preview / "receipts/partial-trace.json"
            with raw.open("ab") as file:
                file.write(b"\n")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                write_report(preview, output)
            self.assertFalse(output.exists())
            summary = preview / "preview.json"
            payload = json.loads(summary.read_bytes())
            payload["cases"]["partial-trace"]["receipt"] = "../private.json"
            summary.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unexpected receipt path"):
                write_report(preview, output)
            self.assertFalse(output.exists())

    def test_source_text_is_escaped_and_untrusted_urls_are_not_linked(self):
        source = {"title": "<script>alert(1)</script>", "kind": "experiment", "source_id": "<metadata>",
                  "url": "javascript:alert(1)"}
        markup = references([source])
        self.assertNotIn("<script", markup)
        self.assertNotIn("href=", markup)
        self.assertIn("&lt;metadata&gt;", markup)
