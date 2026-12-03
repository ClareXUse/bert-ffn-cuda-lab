"""Replay role-relevant benchmark wording against frozen public evidence labels."""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONTROLLED = "3090-p00-20261202-02"
LEGACY = "3090-round02-20261201-01"
ARM = "agent_trace_documents"


def load_cases(prepared):
    from agent.eval_freeze import Case, Label

    questions, labels = ({r["id"]: r for r in json.loads((prepared / "development" / f"{name}.json").read_bytes())}
                         for name in ("questions", "labels"))
    for v in json.loads((HERE / "variants.json").read_bytes()):
        yield (Case.model_validate({**questions[v["source"]], "id": v["id"], "question": v["question"]}),
               Label.model_validate({**labels[v["source"]], "id": v["id"]}))


def check(label, result, registry):
    from agent.evaluate_answers import EVAL_VERSION, score

    scorecard = score(label, result, evaluator_version=EVAL_VERSION)
    answer = result["answer"]
    claims = answer["claims"]
    numbers = {(a["cohort"], a.get("basis") or "gpu_event", a["field"])
               for item in claims for a in item.get("measurements", ())}
    expected = {(a.cohort, a.basis or "gpu_event", a.field) for a in label.numbers}
    trace = {(item["claim"]["run_id"], v["field"]) for item in claims for v in item.get("trace_metrics", ())}
    trace_expected = {(v.run_id, v.field) for v in label.trace_numbers}
    native = {(item["claim"]["run_id"], v["round"], v["basis"], v["percentile"])
              for item in claims for v in item.get("native_metrics", ())}
    native_expected = {(v.run_id, v.round, v.basis, v.percentile) for v in label.native_timings}
    catalogue = registry.audit(row for row in result["trace"] if row["event"] == "tool")
    exact = numbers == expected and trace == trace_expected and native == native_expected
    return {"passed": scorecard["deterministic_gate"] and exact, "original_rubric_passed": scorecard["deterministic_gate"],
            "stop": result["stop_reason"], "matched_tool_receipts": catalogue["matched_tool_receipts"],
            "models": scorecard["model_calls"], "timing_extra": sorted(numbers - expected), "timing_missing": sorted(expected - numbers),
            "trace_extra": sorted(trace - trace_expected), "trace_missing": sorted(trace_expected - trace),
            "native_extra": sorted(native - native_expected), "native_missing": sorted(native_expected - native)}


def exercise(args):
    from agent.evaluate_answers import model_and_config, run_case
    from agent.registered_receipts import RegisteredReceiptReplay
    from agent.release_evaluation import audit_answer
    from agent.release_preflight import verify_implementation, verify_snapshot
    from agent.runtime import ToolTransport

    root = args.root.resolve(strict=True)
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    registry, tools = RegisteredReceiptReplay(root), ToolTransport(root, db, corpus)
    cases = list(load_cases(args.prepared))
    if args.replay:
        with ZipFile(args.replay) as archive:
            assert archive.namelist() == ["run.json"]
            sealed = json.loads(archive.read("run.json"))
        assert {case.id for case, _ in cases} == set(sealed["results"])
        config, results = sealed["configuration"], sealed["results"]
        expected = json.loads(args.configuration.read_bytes())
        assert config == expected | {"arms": [ARM]}
        verify_implementation(expected)
        verify_snapshot(root, expected)
    else:
        model, config = model_and_config(root, db, corpus, [ARM])
        results = {}
        for case, label in cases:
            result = run_case(case, ARM, model, tools, None)
            print(case.id, check(label, result, registry)["passed"], result["stop_reason"], flush=True)
            results[case.id] = result
        assert model.describe() == config["model"]
    reports = {}
    for case, label in cases:
        result = results[case.id]
        assert result["question"] == case.question
        reports[case.id] = check(label, result, registry)
        if reports[case.id]["passed"]:
            audit_answer(result)
    report = {"cases": reports, "passed": sum(row["passed"] for row in reports.values()),
              "total": len(reports), "new_gpu_samples": 0, "independent_cases": 0}
    if args.replay:
        assert sealed["report"] == json.loads(json.dumps(report))
        return report
    return {"configuration": config, "results": results, "report": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, default=REPO)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--configuration", type=Path, default=HERE / "evaluation-config.json")
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout.resolve(strict=True)))
    from agent.assemble_development import write_json
    write_json(args.output, exercise(args))


if __name__ == "__main__":
    main()
