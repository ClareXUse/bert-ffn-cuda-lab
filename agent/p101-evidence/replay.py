"""Replay published numeric failure categories from the P64 and P67 archives."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from runpy import run_path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from pydantic import TypeAdapter

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.eval_freeze import Case, Label, hash_bytes
from agent.numeric_evidence_audit import NumericEvidenceAudit
from agent.observability import replay
from agent.release_evaluation import audit_answer, audit_scored_cells


def archived(number, path):
    index = json.loads((REPO / f"agent/p{number}-evidence/artifact-manifest.json").read_bytes())
    entry = next(row for row in index["files"] if row["path"] == path)
    data = (REPO / path).read_bytes()
    if path.endswith(".json"):
        data = data.replace(b"\r\n", b"\n")
    if len(data) != entry["bytes"] or hash_bytes(data) != entry["sha256"]:
        raise ValueError(f"Published input differs from P{number} archive: {path}")
    return data


def labels(number, name):
    return {row.id: row for row in TypeAdapter(list[Label]).validate_json(archived(number, f"agent/eval/{name}-labels.json"))}


def native_cells(archive, gold):
    for arm, name in (("native_baseline", "baseline.json"), ("native_candidate", "candidate-online.json")):
        payload = json.loads(archive.read(name))
        for name, row in payload["cases"].items():
            case = f"native-round-clock-{name}"
            yield case, arm, gold[case], row["result"]
    for case, result in json.loads(archive.read("formal-scores.json"))["prior_profile_playbacks"].items():
        yield case, "trace_playback", gold[case], result


def mixed_cells(archive, gold):
    for entry in archive.namelist():
        if entry.startswith("mixed-comparison-"):
            cell = json.loads(archive.read(entry))
            yield cell["case_id"], cell["arm"], gold[cell["case_id"]], cell["result"]


def ablation(audit):
    archive = REPO / "agent/p79-evidence/study"
    historical_audit = run_path(str(archive.parent / "replay.py"))["audit"]
    with TemporaryDirectory(prefix="profiler-numeric-audit-") as temporary:
        path = Path(temporary)
        historical_audit(archive, path)
        path /= "study"
        run = (path / "run.json").read_bytes()
        cases = TypeAdapter(list[Case]).validate_json((archive / "questions.json").read_bytes())
        gold = {row.id: row for row in TypeAdapter(list[Label]).validate_json((archive / "labels.json").read_bytes())}
        _, count, _ = audit_scored_cells(path, json.loads(run), run, (path / "summary.json").read_bytes(),
                                         cases, gold, numeric=audit)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    counts = {}
    receipts = NumericEvidenceAudit()
    for number, family, build in ((64, "native-baseline", native_cells), (67, "mixed-comparison", mixed_cells)):
        payload = archived(number, f"agent/p{number}-evidence/windows-receipts.zip")
        gold = labels(number, family)
        with ZipFile(BytesIO(payload)) as archive:
            cells = list(build(archive, gold))
        if not cells or len(cells) != len({(case, arm) for case, arm, _, _ in cells}):
            raise ValueError("The replay contains missing or duplicate case cells")
        for case, arm, label, result in cells:
            replay(result, require_references=True)
            audit_answer(result)
            receipts.record(case, arm, label, result)
        counts[f"p{number}"] = len(cells)
    study = NumericEvidenceAudit()
    counts["p79"] = ablation(study)
    write_json(args.output, {"origin": "public_development_receipts", "independent_questions": 0,
                            "replayed_cells": counts,
                            "numeric_targets": {"p64_p67_receipts": receipts.summary(), "p79_ablation": study.summary()}})


if __name__ == "__main__":
    main()
