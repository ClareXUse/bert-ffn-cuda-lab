"""Recompute and replay the public GPU Event percentile cases on registered CSVs."""

import argparse
import json
from pathlib import Path

from pydantic import TypeAdapter

from .audit_eval_numbers import audit
from .cohort_scope_probe import ProbeModel
from .eval_freeze import Case, Label
from .evaluate_answers import run_case, score
from .evidence import EvidenceCatalog
from .runtime import run, ToolTransport


def verify(root):
    catalog = EvidenceCatalog(root, root / "evidence.sqlite")
    transport = ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")
    directory = Path(__file__).parent / "eval"
    questions = TypeAdapter(list[Case]).validate_json((directory / "timing-percentile-questions.json").read_bytes())
    labels = TypeAdapter(list[Label]).validate_json((directory / "timing-percentile-labels.json").read_bytes())
    discrepancies, recomputed = audit(catalog, labels)
    assert not discrepancies
    controls = {"timing-p99-unsupported", "timing-request-p95-unsupported"}
    outcomes = []
    for case, label in zip(questions, labels, strict=True):
        assert case.id == label.id
        cohort = label.numbers[0].cohort if label.numbers else "3090-p00-20261202-02"
        runs = {row["mode"]: row["id"] for row in catalog.list_runs() if row["cohort"] == cohort
                and (row["case"], row["warmup"], row["repetition"]) == ("encoder-b1-s128-fp16", 100, 0)}
        pair = {"baseline_id": runs["eager"], "treatment_id": runs["graph"]}
        result = run(case.question, ProbeModel(pair), transport, verify_claims=True, scoped_experiments=True,
                     required_sources=case.required_sources)
        evaluation = score(label, result)
        assert evaluation["deterministic_gate"]
        if case.id in controls:
            assert result["trace"][-1]["code"] == "timing_percentiles_unverified"
        fields = [item["field"] for row in result["answer"]["claims"] for item in row.get("measurements", ())]
        assert fields == [target.field for target in label.numbers]
        outcomes.append({"case": case.id, "outcome": result["stop_reason"], "verified_fields": fields,
                         "references": len(result["answer"]["references"]), "deterministic_gate": True})

    first, label = questions[0], labels[0]
    fixed = run_case(first, "workflow_registered_candidates", ProbeModel({}), transport, None)
    assert score(label, fixed)["deterministic_gate"]

    class MissingTail:
        def invoke(self, name, arguments, timeout):
            result = transport.invoke(name, arguments, timeout)
            if name == "compare_runs" and result.status == "ok":
                result.data["baseline"]["processes"][1].pop("gpu_p95_ms")
            return result

    missing = run(first.question, None, MissingTail(), verify_claims=True, scoped_experiments=True,
                  required_sources=first.required_sources)
    assert missing["stop_reason"] == "insufficient_evidence" and missing["tool_calls"] == 2
    assert all(event["event"] != "model" for event in missing["trace"])
    assert missing["trace"][-1]["code"] == "scoped_evidence_unavailable"
    assert missing["answer"]["references"] == []
    return {"mode": "real_registered_csv_scripted_model", "recomputed": recomputed, "cases": outcomes,
            "registered_candidate_p95_passed": True,
            "missing_process_p95": {"result": missing["stop_reason"], "data_calls": 2, "model_calls": 0}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = verify(args.root)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
