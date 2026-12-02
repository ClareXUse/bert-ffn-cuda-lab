"""Rehearse intake, freeze, evaluation and publication with synthetic results."""

import argparse
import json
from pathlib import Path
from runpy import run_path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.claim_verification import render
from agent.evaluate_answers import evaluate
from agent.evidence import EvidenceCatalog
from agent.release_evaluation import release_summary
from agent.release_preflight import REPO
from agent.reviewer_preflight import preflight
from agent.scoped_evidence import named_timing_cohort


def rehearse(root, prepared, work):
    config = json.loads((prepared / "evaluation-config.json").read_bytes())
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    generated = run_path(str(REPO / "agent/p51-evidence/rehearse.py"))["fixture"]
    cases, labels, _ = generated(EvidenceCatalog(root, db))
    work.mkdir()
    questions, gold, freeze = (work / name for name in ("questions.json", "labels.json", "freeze.json"))
    write_json(questions, cases)
    write_json(gold, labels)
    if not preflight(root, prepared, questions, gold, work / "intake.json", freeze=freeze)["ready"]:
        raise ValueError("Synthetic intake failed")

    def result(case, arm, model, transport, library):
        answer = render("insufficient_evidence", [])
        answer["references"] = []
        return {"question": case.question, "cohort": case.cohort or named_timing_cohort(case.question),
                "document_version": case.docs_version, "required_sources": sorted(set(case.required_sources)),
                "budget": config["budget"], "claim_verification": True, "elapsed_seconds": 0,
                "trace": [], "tool_calls": 0, "tokens": {"input": 0, "output": 0},
                "answer": answer, "stop_reason": "insufficient_evidence"}

    run = work / "run"
    args = SimpleNamespace(root=root, db=db, corpus=corpus, questions=questions, labels=gold, manifest=freeze, output=run,
                           split="holdout", arms=config["arms"], rubric=prepared / "rubric.md",
                           dev_questions=prepared / "development/questions.json",
                           dev_labels=prepared / "development/labels.json")
    with patch("agent.evaluate_answers.run_case", side_effect=result) as synthetic:
        evaluate(args, SimpleNamespace(describe=lambda: config["model"]), config, None)
    outcome = release_summary(run, prepared, questions, gold, freeze, [])
    if (outcome["release_ready"] or outcome["blockers"] != ["independent_consensus_pending"]
        or outcome["review"]["holdout_pairwise_comparison"] is not None
        or synthetic.call_count != 120 or outcome["replayed_cells"] != 120):
        raise ValueError("Unexpected release outcome for an unreviewed rehearsal")
    return {"synthetic_cases": outcome["holdout_cases"], "synthetic_cells": synthetic.call_count,
            "replayed_cells": outcome["replayed_cells"], "release_ready": outcome["release_ready"],
            "blockers": outcome["blockers"], "independent_cases": 0, "independent_ratings": 0,
            "model_generations": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prepared", "workdir", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    result = rehearse(args.root, args.prepared, args.workdir)
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
