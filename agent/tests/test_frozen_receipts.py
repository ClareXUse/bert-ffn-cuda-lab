"""Check identity and argument binding for sealed tool replay."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.eval_freeze import hash_bytes
from agent.evaluation_results import FILE, result_manifest
from agent.frozen_receipts import REFERENCE_ARM, FrozenTransport, load_receipts, tool_rows
from agent.runtime_tools import failure


class FrozenReceiptTests(unittest.TestCase):
    def setUp(self):
        receipt = failure("unknown_run", "No matching run").model_dump(mode="json")
        self.result = {"trace": [{"event": "tool", "name": "get_run_config", "arguments": {"run_id": "example"},
                                  "effective_arguments": {"run_id": "registered"}, "result": receipt}]}
        self.rows = tool_rows(self.result)

    def test_binds_effective_arguments_and_the_complete_receipt_sequence(self):
        args = {"run_id": "registered"}
        transport = FrozenTransport(self.rows)
        with self.assertRaisesRegex(ValueError, "differ from the frozen sequence"):
            transport.invoke("get_run_config", {"run_id": "example"}, 1)
        with self.assertRaisesRegex(ValueError, "did not reproduce"):
            transport.verify(self.result)
        replayed = transport.invoke("get_run_config", args, 1)
        self.assertEqual(replayed.error.code, "unknown_run")
        transport.verify(self.result)
        with self.assertRaisesRegex(ValueError, "beyond the frozen sequence"):
            transport.invoke("get_run_config", args, 1)
        with self.assertRaisesRegex(ValueError, "did not reproduce"):
            transport.verify({"trace": []})

    def test_only_accepts_the_sealed_cells_and_matching_model(self):
        bundle = {"count": 1}
        cfg = {"model": {"name": "pinned"}, "budget": {"max_tools": 1}, "source_snapshot": "original"}
        identity = {"split": "development", "bundle": bundle, "arms": [REFERENCE_ARM], "configuration": cfg}
        cell = {"case_id": "sample", "arm": REFERENCE_ARM, "result": self.result}
        with TemporaryDirectory() as workspace:
            root = Path(workspace)
            index = json.dumps(identity).encode()
            raw = json.dumps(cell).encode()
            summary = b"{}"
            (root / "run.json").write_bytes(index)
            (root / "summary.json").write_bytes(summary)
            cell_path = root / f"sample.{REFERENCE_ARM}.json"
            cell_path.write_bytes(raw)
            seal = result_manifest(index, summary, {("sample", REFERENCE_ARM): hash_bytes(raw)})
            (root / FILE).write_bytes(json.dumps(seal).encode())
            info, frozen = load_receipts(root, bundle, cfg)
            self.assertEqual(info["source_snapshot"], "original")
            self.assertEqual(frozen["sample"], self.rows)
            with self.assertRaisesRegex(ValueError, "Changed field: model"):
                load_receipts(root, bundle, {**cfg, "model": "different"})
            cell_path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "differs from the published result manifest"):
                load_receipts(root, bundle, cfg)
