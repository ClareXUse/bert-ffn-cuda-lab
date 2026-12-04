"""Re-evaluate sealed public Trace answers with the typed refusal requirement."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

from .assemble_development import write_json
from .audit_citation_replay import open_archive
from .eval_freeze import Label, hash_bytes
from .evaluate_answers import score
from .release_preflight import REPO


def label_index(path):
    return {row.id: row for row in TypeAdapter(list[Label]).validate_json(path.read_bytes())}


def audit(path):
    old = REPO / "agent/eval/trace-coverage-labels.json"
    before, after = label_index(old), label_index(old.with_name("trace-coverage-labels-v2.json"))
    cases = {key for key, label in after.items() if label.trace_refusal is not None}
    if before.keys() != after.keys() or len(cases) != 12:
        raise ValueError("The public Trace bundle must keep its cases and bind the 12 refusals")
    comparisons = {}
    for stage in ("baseline", "candidate"):
        directory = path / stage
        cells = open_archive(REPO / f"agent/p26-evidence/{stage}", directory)
        identity = json.loads((directory / "run.json").read_bytes())
        if identity["bundle"]["labels_sha256"] != hash_bytes(old.read_bytes()):
            raise ValueError("Historical labels differ from the sealed run")
        old_passed = new_passed = positives = refusals = 0
        for case, arm in cells:
            cell = json.loads((directory / f"{case}.{arm}.json").read_bytes())
            old_score = score(before[case], cell["result"])
            new_score = score(after[case], cell["result"])
            if old_score != cell["score"]:
                raise ValueError("Legacy labels no longer reproduce their saved score")
            if case not in cases:
                if new_score != old_score:
                    raise ValueError("An answered Trace case changed score")
                positives += 1
                continue
            old_passed += old_score["deterministic_gate"]
            new_passed += new_score["deterministic_gate"]
            refusals += 1
        comparisons[stage] = {"refusals": refusals, "legacy_passed": old_passed, "typed_passed": new_passed,
                              "answered_cases_unchanged": positives}
    if [(row["legacy_passed"], row["typed_passed"]) for row in comparisons.values()] != [(15, 0), (24, 24)]:
        raise ValueError("The refusal gate differs from the expected archive comparison")

    case = "trace-coverage-13-sm"
    sample = json.loads((path / "candidate" / f"{case}.agent_trace_documents.json").read_bytes())["result"]
    proof = sample["answer"]["refusal_evidence"]
    mutations = {"missing_proof": None, "wrong_run": {**proof, "run_id": "unrelated/run"},
                 "wrong_measurement": {**proof, "missing_metrics": ["memory_bandwidth"]},
                 "wrong_digest": {**proof, "original_trace_sha256": "0" * 64},
                 "joint_digest_replacement": {**proof, "original_trace_sha256": "0" * 64},
                 "wrong_index": {**proof, "trace_index": len(sample["trace"])}}
    rejected = {}
    for name, replacement in mutations.items():
        changed = deepcopy(sample)
        if replacement is None:
            del changed["answer"]["refusal_evidence"]
        else:
            changed["answer"]["refusal_evidence"] = replacement
        if name == "joint_digest_replacement":
            changed["trace"][proof["trace_index"]]["result"]["data"]["original_trace_sha256"] = "0" * 64
        if not score(before[case], changed)["deterministic_gate"] or score(after[case], changed)["deterministic_gate"]:
            raise ValueError(f"Unexpected deterministic result for {name}")
        rejected[name] = True
    return {"historical_answers": comparisons, "missing_proof_controls_rejected": rejected,
            "new_model_generations": 0, "independent_holdout_cases": 0, "independent_reviews": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-refusal-gate-") as folder:
        result = audit(Path(folder))
    write_json(args.output, result)


if __name__ == "__main__":
    main()
