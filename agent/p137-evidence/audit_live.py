"""Recompute published paired development scores and the question-only repairs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from pydantic import TypeAdapter

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import assemble, write_json
from agent.eval_freeze import Case, Label, parse_bundle
from agent.evaluation_results import FILE, Entry
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_scored_cells
from agent.release_preflight import MANIFEST


SECTIONS = ("paired-before", "paired-candidate", "question-before", "question-intermediate", "question-candidate")
IDENTITY_FILES = {"run.json", "summary.json", FILE, "questions.json", "labels.json"}


def exercise(root, packet):
    reports = {}
    verifier = RegisteredReceiptReplay(root)
    with TemporaryDirectory(prefix="profiler-public-paired-") as temp, ZipFile(packet) as archive:
        work = Path(temp)
        public = work / "development"
        release = json.loads(MANIFEST.read_bytes())
        assert assemble([(REPO / q, REPO / labels) for q, labels in release["development_members"]],
                        public) == release["development_bundle"]
        questions, labels = (
            {row["id"]: row for row in json.loads((public / f"{name}.json").read_bytes())}
            for name in ("questions", "labels")
        )
        names = archive.namelist()
        assert len(names) == len(set(names)) and {name.partition("/")[0] for name in names} == set(SECTIONS)
        for section in SECTIONS:
            run_dir = work / section
            run_dir.mkdir()
            prefix = section + "/"
            entries = TypeAdapter(list[Entry]).validate_python(json.loads(archive.read(prefix + FILE))["cells"])
            cells = {f"{entry.case_id}.{entry.arm}.json" for entry in entries}
            assert {name.removeprefix(prefix) for name in names if name.startswith(prefix)} == IDENTITY_FILES | cells
            for name in IDENTITY_FILES | cells:
                (run_dir / name).write_bytes(archive.read(prefix + name))
            raw = {name: (run_dir / f"{name}.json").read_bytes() for name in ("run", "summary", "questions", "labels")}
            identity = json.loads(raw["run"])
            assert identity["split"] == "development"
            assert parse_bundle(raw["questions"], raw["labels"], "development")[0] == identity["bundle"]
            for row in json.loads(raw["questions"]):
                expected = questions[row["id"]]
                if section.startswith("question-"):
                    expected = {key: expected[key] for key in ("id", "question", "leakage_groups")}
                assert row == expected
            assert all(row == labels[row["id"]] for row in json.loads(raw["labels"]))
            cases = TypeAdapter(list[Case]).validate_json(raw["questions"])
            gold = {row.id: row for row in TypeAdapter(list[Label]).validate_json(raw["labels"])}
            scores, count, quality = audit_scored_cells(run_dir, identity, raw["run"], raw["summary"], cases, gold,
                                                       registered_receipts=verifier)
            observations = {}
            outcomes = Counter(expected.outcome for expected in gold.values())
            for entry in entries:
                cell = json.loads((run_dir / f"{entry.case_id}.{entry.arm}.json").read_bytes())
                summary, result = cell["score"], cell["result"]
                answer = result["answer"]
                observations.setdefault(entry.case_id, {})[entry.arm] = {
                    "expected": gold[entry.case_id].outcome, "passed": summary["deterministic_gate"],
                    "reason": result["stop_reason"], "model_calls": summary["model_calls"], "tool_calls": summary["tool_calls"],
                    "refusal_code": (answer.get("refusal_evidence") or {}).get("code"),
                }
            reports[section] = {"count": count, "outcomes": outcomes, "scores": scores, "quality": quality,
                                "observations": observations, "configuration": identity["configuration"]}
    pair_before, pair_after = (reports[key] for key in SECTIONS[:2])
    assert pair_before["outcomes"] == pair_after["outcomes"]
    assert pair_before["configuration"] == reports["question-before"]["configuration"] | {
        "arms": pair_before["configuration"]["arms"]}
    assert pair_after["configuration"] == reports["question-candidate"]["configuration"] | {
        "arms": pair_after["configuration"]["arms"]}
    comparable = [(row["configuration"]["model"], row["configuration"]["budget"]) for row in reports.values()]
    assert all(entry == comparable[0] for entry in comparable)
    for study, pin in ((pair_before, REPO / "agent/p136-evidence/evaluation-config.json"),
                       (pair_after, Path(__file__).with_name("evaluation-config.json"))):
        config = json.loads(pin.read_bytes())
        assert study["configuration"] == config | {"arms": study["configuration"]["arms"]}
    return {"runs": reports, "independent_cases": 0, "new_gpu_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--packet", type=Path, default=Path(__file__).with_name("live.zip"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, exercise(args.root.resolve(strict=True), args.packet))


if __name__ == "__main__":
    main()
