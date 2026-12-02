"""Replay the original tool outputs from a sealed development comparison."""

import json

from .eval_freeze import hash_bytes
from .evaluation_results import FILE, verify_results
from .runtime_tools import ToolResult

REFERENCE_ARM = "workflow_registered"


def tool_rows(result):
    return [(event["name"], event.get("effective_arguments", event["arguments"]), event["result"])
            for event in result["trace"] if event["event"] == "tool"]


class FrozenTransport:
    def __init__(self, rows):
        self.rows = rows
        self.position = 0

    def invoke(self, name, arguments, timeout):
        if self.position >= len(self.rows):
            raise ValueError("The workflow requested a tool beyond the frozen sequence")
        expected_name, expected_args, result = self.rows[self.position]
        if (name, arguments) != (expected_name, expected_args):
            raise ValueError("The workflow requested a tool or arguments that differ from the frozen sequence")
        self.position += 1
        return ToolResult.model_validate(result)

    def verify(self, result):
        if self.position != len(self.rows) or tool_rows(result) != self.rows:
            raise ValueError("The workflow did not reproduce the frozen sequence")


def load_receipts(directory, bundle, config):
    index = (directory / "run.json").read_bytes()
    info = json.loads(index)
    if info["split"] != "development" or info["bundle"] != bundle or REFERENCE_ARM not in info["arms"]:
        raise ValueError("Replay requires the same public development bundle and a fixed-workflow reference arm")
    for key in ("model", "budget"):
        if info["configuration"][key] != config[key]:
            raise ValueError(f"Replay requires the original model and budget. Changed field: {key}")
    manifest = (directory / FILE).read_bytes()
    cells = verify_results(directory, index)
    if (directory / FILE).read_bytes() != manifest:
        raise ValueError("The frozen receipt manifest changed during verification")
    frozen = {}
    for (case, arm), digest in cells.items():
        if arm == REFERENCE_ARM:
            raw = (directory / f"{case}.{arm}.json").read_bytes()
            if hash_bytes(raw) != digest:
                raise ValueError("A frozen receipt cell changed during verification")
            frozen[case] = tool_rows(json.loads(raw)["result"])
    return {"arm": REFERENCE_ARM, "result_manifest_sha256": hash_bytes(manifest),
            "source_snapshot": info["configuration"]["source_snapshot"]}, frozen
