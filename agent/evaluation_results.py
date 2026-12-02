"""Bind a completed evaluation to its run, summary and original cells."""

import json

from pydantic import BaseModel, ConfigDict, Field

from .eval_freeze import CaseId, hash_bytes

FILE = "result-manifest.json"


class Entry(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    case_id: CaseId
    arm: CaseId
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def result_manifest(run, summary, cells):
    return {"format": "profiler-agent-evaluation-result/1", "run_sha256": hash_bytes(run),
            "summary_sha256": hash_bytes(summary),
            "cells": [{"case_id": case, "arm": arm, "sha256": digest}
                      for (case, arm), digest in sorted(cells.items())]}


def verify_results(directory, run):
    identity = json.loads(run)
    summary = (directory / "summary.json").read_bytes()
    manifest = json.loads((directory / FILE).read_bytes())
    entries = [Entry.model_validate(row) for row in manifest["cells"]]
    cells = {(entry.case_id, entry.arm): entry.sha256 for entry in entries}
    arms = identity["arms"]
    if (len(cells) != len(entries) or not arms or {arm for _, arm in cells} != set(arms)
        or len(cells) != identity["bundle"]["count"] * len(arms)
        or len({case for case, _ in cells}) != identity["bundle"]["count"]
        or manifest != result_manifest(run, summary, cells)):
        raise ValueError("Evaluation result manifest does not match the run, summary or planned cells")
    for (case, arm), expected in cells.items():
        raw = (directory / f"{case}.{arm}.json").read_bytes()
        if hash_bytes(raw) != expected:
            raise ValueError("An evaluation cell differs from the published result manifest")
        cell = json.loads(raw)
        if (cell["case_id"], cell["arm"]) != (case, arm):
            raise ValueError("An evaluation cell does not match its manifested identity")
    return cells
