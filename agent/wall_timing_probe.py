"""Audit synchronized wall timing on registered CSVs and replay answer boundaries."""

import argparse
import json
from pathlib import Path

from pydantic import TypeAdapter

from .audit_eval_numbers import audit
from .claim_verification import timing_basis
from .cohort_scope_probe import ProbeModel
from .eval_freeze import Case, Label
from .evaluate_answers import dump, score
from .evidence import EvidenceCatalog
from .runtime import run, ToolTransport


class SelectAll(ProbeModel):
    def chat(self, messages, tools, timeout):
        response = super().chat(messages, tools, timeout)
        prompt = messages[-1]["content"]
        if prompt.startswith("Verified candidate claims."):
            menu = json.loads(prompt.split("Candidate data: ", 1)[1])
            response["message"]["content"] = json.dumps({"status": "answered", "selected": list(menu)})
        return response


def verify(root):
    catalog = EvidenceCatalog(root, root / "evidence.sqlite")
    transport = ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")
    directory = Path(__file__).parent / "eval"
    questions = TypeAdapter(list[Case]).validate_json((directory / "wall-timing-questions.json").read_bytes())
    labels = TypeAdapter(list[Label]).validate_json((directory / "wall-timing-labels.json").read_bytes())
    differences, audited = audit(catalog, labels)
    assert not differences

    def execute(case, adapter, *, tools=transport, scoped=True):
        return run(case.question, adapter, tools, verify_claims=True, scoped_experiments=scoped,
                   required_sources=case.required_sources)

    outcomes = []
    for case, label in zip(questions, labels, strict=True):
        result = execute(case, SelectAll({}))
        assert case.id == label.id and score(label, result)["deterministic_gate"]
        rows = [item for claim in result["answer"]["claims"] for item in claim["measurements"]]
        assert {(timing_basis(row.get("basis")), row["field"]) for row in rows} == {
            (timing_basis(target.basis), target.field) for target in label.numbers}
        assert len({row["receipt"] for row in rows}) == 1
        outcomes.append({"case": case.id, "measurements": rows, "citations": len(result["answer"]["references"])})

    first = questions[0]
    cohort = labels[0].numbers[0].cohort
    ids = {row["mode"]: row["id"] for row in catalog.list_runs() if row["cohort"] == cohort
           and (row["case"], row["warmup"], row["repetition"]) == ("encoder-b1-s128-fp16", 100, 0)}
    pair = {"baseline_id": ids["eager"], "treatment_id": ids["graph"]}
    substituted = execute(first, ProbeModel(pair), scoped=False)
    partial = execute(questions[1], ProbeModel({}))
    endpoint = first.model_copy(update={"question": first.question.replace("synchronized wall", "end-to-end request")})
    wrong_boundary = execute(endpoint, ProbeModel(pair))
    for result in (substituted, partial, wrong_boundary):
        assert result["stop_reason"] == "insufficient_evidence"
        assert result["trace"][-1]["code"] == "timing_percentiles_unverified"

    class MissingWall:
        def invoke(self, name, arguments, timeout):
            result = transport.invoke(name, arguments, timeout)
            if name == "compare_runs" and result.status == "ok":
                result.data["baseline"]["processes"][0].pop("wall_p95_ms")
            return result

    missing = execute(first, None, tools=MissingWall())
    assert missing["stop_reason"] == "insufficient_evidence" and missing["tool_calls"] == 2
    assert not any(event["event"] == "model" for event in missing["trace"])
    assert missing["trace"][-1]["code"] == "scoped_evidence_unavailable"
    return {"mode": "registered_csv_scripted_model", "audited": audited, "cases": outcomes,
            "controls": {"gpu_event_substitution": substituted["stop_reason"],
                         "partial_mixed_answer": partial["stop_reason"], "end_to_end": wrong_boundary["stop_reason"],
                         "missing_process_wall": {"outcome": missing["stop_reason"], "model_calls": 0}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dump(args.output, verify(args.root))


if __name__ == "__main__":
    main()
