"""Check identical plans, results and refusal receipts for separate protocol comparisons."""

import argparse
from copy import deepcopy
from importlib import import_module
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.claim_verification import CONTROLLED, LEGACY
from agent.eval_freeze import Case
from agent.evaluate_answers import EVAL_VERSION, RELEASE_AGENT, run_case, score
from agent.evidence import EvidenceCatalog
from agent.frozen_receipts import FrozenTransport, tool_rows
from agent.observability import ReplayError, replay
from agent.registered_receipts import RegisteredReceiptReplay
from agent.runtime import ToolTransport
from agent.runtime_tools import failure


FIXED = "workflow_registered_candidates"
complete = import_module("agent.p128-evidence.probe")
partial = import_module("agent.p129-evidence.probe")


def build_cases(catalog):
    def request(name, question):
        return Case(id=name, question=question, required_sources=["experiment"],
                    leakage_groups=["template:partial-protocol-comparisons", "experiment:3090-legacy-p00-comparison"])

    for name, question, shape, percentile in complete.CASES[:2]:
        yield request(name, question), complete.label_for(catalog, name, shape, percentile)
    for name, question, *details in partial.CASES:
        yield request(name, question), partial.label_for(catalog, name, *details)


def faults(transport, case):
    class Fault:
        def __init__(self, tool, error):
            self.tool, self.error = tool, error

        def invoke(self, name, args, timeout):
            receipt = transport.invoke(name, args, timeout)
            if name != self.tool:
                return receipt
            target = (args.get("cohort") == CONTROLLED if name == "list_runs"
                      else args["baseline_id"].startswith(CONTROLLED + "/"))
            if not target:
                return receipt
            if self.error == "truncated":
                return receipt.model_copy(update={"data": receipt.data | {"matches": receipt.data["matches"] + 1}})
            return failure(self.error, "Injected tool failure")

    checks = {}
    for tool, error in (("list_runs", "tool_timeout"), ("list_runs", "truncated"), ("compare_runs", "tool_timeout")):
        result = run_case(case, FIXED, partial.NoGeneration(), Fault(tool, error), None)
        assert result["stop_reason"] == ("insufficient_evidence" if error == "truncated" else error)
        assert not result["answer"]["claims"] and not result["answer"].get("refusal_evidence")
        observed = replay(result, require_references=True)
        checks[f"{tool}:{error}"] = {"stop": observed["outcome"]["stop_reason"],
                                     "tools": observed["metrics"]["tool_calls"]}
    return checks


def exercise(root):
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    catalog, transport = EvidenceCatalog(root, db), ToolTransport(root, db, corpus)
    registry = RegisteredReceiptReplay(root)
    results, reports = {}, {}
    for case, label in build_cases(catalog):
        stages = {arm: run_case(case, arm, partial.NoGeneration(), transport, None) for arm in (RELEASE_AGENT, FIXED)}
        agent, fixed = stages[RELEASE_AGENT], stages[FIXED]
        receipts = tool_rows(agent)
        assert receipts == tool_rows(fixed) and agent["answer"] == fixed["answer"], case.id
        assert agent["stop_reason"] == fixed["stop_reason"] == label.outcome
        for result in stages.values():
            verified = score(label, result, evaluator_version=EVAL_VERSION)
            assert verified["deterministic_gate"] and verified["model_calls"] == 0
            assert registry.audit(row for row in result["trace"] if row["event"] == "tool") == {
                "matched_tool_receipts": len(receipts), "skipped_non_catalog_failures": 0}
        frozen = FrozenTransport(receipts)
        sealed = run_case(case, FIXED, partial.NoGeneration(), frozen, None)
        frozen.verify(sealed)
        assert sealed["answer"] == fixed["answer"]

        assert [(tool, args["cohort"]) for tool, args, _ in receipts[:2]] == [
            ("list_runs", LEGACY), ("list_runs", CONTROLLED)]
        pairs = [(args["baseline_id"], args["treatment_id"]) for tool, args, _ in receipts[2:]]
        assert all(left.split("/", 1)[0] == right.split("/", 1)[0] for left, right in pairs)
        reports[case.id] = {"answer": fixed["stop_reason"], "tool_calls": len(receipts), "pairs": pairs,
                            "claims": len(fixed["answer"]["claims"]),
                            "gaps": (fixed["answer"].get("refusal_evidence") or {}).get("unavailable", [])}
        results[case.id] = (case, fixed)
    for name, change in (
        ("separate-protocol-p50", lambda answer: answer["claims"][0]["measurements"][-1].update(denominator_ms="1.0000")),
        ("available-wall-p95-zh", lambda answer: answer["refusal_evidence"]["unavailable"][0]["missing_metrics"][0].update(
            basis="synchronized_wall")),
        ("complete-required", lambda answer: answer["refusal_evidence"]["unavailable"][0].update(trace_index=0)),
    ):
        result = deepcopy(results[name][1])
        change(result["answer"])
        try:
            replay(result, require_references=True)
        except ReplayError:
            continue
        raise AssertionError(f"Changed evidence passed replay: {name}")
    return {"cases": reports, "faults": faults(transport, results["available-gpu-p50"][0]),
            "matched_cases": len(reports), "frozen_replays": len(reports), "alterations_rejected": 3,
            "new_gpu_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, exercise(args.root.resolve(strict=True)))


if __name__ == "__main__":
    main()
