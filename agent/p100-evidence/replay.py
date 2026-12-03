"""Apply the candidate evidence audit to the published P79 development comparison."""

import argparse
import json
from pathlib import Path
from runpy import run_path
import sys
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT.parent))

from agent.assemble_development import write_json
from agent.eval_freeze import Case, Label
from agent.release_evaluation import audit_scored_cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    archive = AGENT / "p79-evidence" / "study"
    historical_audit = run_path(str(archive.parent / "replay.py"))["audit"]
    with TemporaryDirectory(prefix="profiler-release-quality-") as temporary:
        root = Path(temporary)
        prior = historical_audit(archive, root)
        run_dir = root / "study"
        identity = (run_dir / "run.json").read_bytes()
        cases = TypeAdapter(list[Case]).validate_json((archive / "questions.json").read_bytes())
        labels = {label.id: label for label in TypeAdapter(list[Label]).validate_json((archive / "labels.json").read_bytes())}
        _, count, quality = audit_scored_cells(run_dir, json.loads(identity), identity,
                                               (run_dir / "summary.json").read_bytes(), cases, labels)
    write_json(args.output, {"split": prior["split"], "independent_questions": prior["independent_cases"],
                            "public_questions": len(cases), "replayed_cells": count, **quality})


if __name__ == "__main__":
    main()
