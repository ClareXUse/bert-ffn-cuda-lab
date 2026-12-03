"""Recompute the same 12 public cases before and after fixed-workflow routing."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from pydantic import TypeAdapter

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.audit_citation_replay import open_archive
from agent.eval_freeze import Case, Label, parse_bundle
from agent.evaluate_answers import RELEASE_AGENT
from agent.frozen_receipts import tool_rows
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_scored_cells


FIXED = "workflow_registered_candidates"
PRIOR = REPO / "agent/p137-evidence"
NEW = Path(__file__).parent


def exercise(root, evidence):
    prior_report = json.loads((PRIOR / "live-audit.json").read_bytes())["runs"]["paired-candidate"]
    root_audit = RegisteredReceiptReplay(root)
    with ZipFile(PRIOR / "live.zip") as prior, TemporaryDirectory(prefix="profiler-fixed-public-") as temporary:
        run = Path(temporary) / "candidate"
        cells = open_archive(evidence, run)
        raw = (run / "run.json").read_bytes()
        identity = json.loads(raw)
        config = identity["configuration"]
        baseline_config = prior_report["configuration"]
        published = json.loads((NEW / "evaluation-config.json").read_bytes())
        assert identity["arms"] == [FIXED, RELEASE_AGENT] and identity["split"] == "development"
        assert config == published | {"arms": identity["arms"]}
        assert all(config[key] == baseline_config[key] for key in ("model", "budget", "evaluator_version"))
        questions, labels = (prior.read("paired-candidate/" + name + ".json") for name in ("questions", "labels"))
        assert identity["bundle"] == parse_bundle(questions, labels, "development")[0]
        cases = TypeAdapter(list[Case]).validate_json(questions)
        labels_by_id = {row.id: row for row in TypeAdapter(list[Label]).validate_json(labels)}
        summary, count, quality = audit_scored_cells(run, identity, raw, (run / "summary.json").read_bytes(),
                                                     cases, labels_by_id, registered_receipts=root_audit)
        observations, fixed_gains, fixed_losses, paired = {}, [], [], []
        for case in cases:
            rows = {
                arm: json.loads((run / f"{case.id}.{arm}.json").read_bytes())
                for arm in (FIXED, RELEASE_AGENT)
            }
            for arm, cell in rows.items():
                assert (case.id, arm) in cells and cell["case_id"] == case.id
                result, metric = cell["result"], cell["score"]
                observations.setdefault(case.id, {})[arm] = {
                    "passed": metric["deterministic_gate"], "reason": result["stop_reason"],
                    "model_calls": metric["model_calls"], "tool_calls": metric["tool_calls"],
                }
            before = prior_report["observations"][case.id]
            old_pass = before[FIXED]["passed"]
            new_pass = observations[case.id][FIXED]["passed"]
            if old_pass and not new_pass:
                fixed_losses.append(case.id)
            if new_pass and not old_pass:
                fixed_gains.append(case.id)
                old = json.loads(prior.read(f"paired-candidate/{case.id}.{FIXED}.json"))["result"]
                fixed, agent = (rows[arm]["result"] for arm in (FIXED, RELEASE_AGENT))
                receipts = tool_rows(fixed)
                assert not tool_rows(old) and len(receipts) == 4
                assert receipts == tool_rows(agent) and fixed["answer"] == agent["answer"]
                assert observations[case.id][FIXED]["model_calls"] == observations[case.id][RELEASE_AGENT]["model_calls"] == 0
                for tool, arguments, _ in receipts[2:]:
                    assert tool == "compare_runs" and arguments["baseline_id"].split("/")[0] == arguments["treatment_id"].split("/")[0]
                paired.append({"case": case.id, "same_receipts": len(receipts), "same_verified_answer": True})
            assert before[RELEASE_AGENT]["passed"] == observations[case.id][RELEASE_AGENT]["passed"]
        assert not fixed_losses and fixed_gains == ["available-gpu-p50", "available-wall-p95-zh"]
        return {"split": "development", "public_cases": len(cases), "verified_cells": count,
                "before": prior_report["scores"], "candidate": summary, "quality": quality,
                "fixed_gains": fixed_gains, "fixed_losses": fixed_losses, "recovered_pairs": paired,
                "cases": observations, "new_gpu_samples": 0, "independent_cases": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=NEW / "live")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, exercise(args.root.resolve(strict=True), args.evidence))


if __name__ == "__main__":
    main()
