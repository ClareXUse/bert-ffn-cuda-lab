"""Record real model responses when diagnostic request fields disagree with the question."""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARM = "agent_trace_documents"


def specs():
    for row in json.loads((HERE / "questions.json").read_bytes()):
        yield row["id"], row["expected"], {k:v for k,v in row.items() if k not in {"id", "expected"}}


def summarize(expected, result, registry):
    from agent.observability import replay

    answer = result["answer"]
    view = replay(result, require_references=True)
    docs = sorted({row["claim"]["version"] for row in answer["claims"] if row["claim"]["kind"] == "documentation"})
    verified = registry.audit(row for row in result["trace"] if row["event"] == "tool")
    return {"expected": expected, "status": answer["status"], "reason": result["stop_reason"],
            "models": view["metrics"]["model_calls"], "tools": view["metrics"]["tool_calls"], "versions_in_answers": docs,
            "matched_tool_receipts": verified["matched_tool_receipts"], "clarification": answer.get("clarification")}


def exercise(args):
    from agent.evaluate_answers import BUDGET, model_and_config
    from agent.registered_receipts import RegisteredReceiptReplay
    from agent.release_evaluation import audit_answer
    from agent.release_preflight import verify_implementation, verify_snapshot
    from agent.runtime import ToolTransport, run

    root = args.root.resolve(strict=True)
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    registry = RegisteredReceiptReplay(root)
    if args.replay:
        with ZipFile(args.replay) as archive:
            assert archive.namelist() == ["run.json"]
            sealed = json.loads(archive.read("run.json"))
        config, results = sealed["configuration"], sealed["results"]
        expected = json.loads(args.configuration.read_bytes())
        assert config == expected | {"arms": [ARM]}
        verify_implementation(expected)
        verify_snapshot(root, expected)
    else:
        config = None
        model, config = model_and_config(root, db, corpus, [ARM])
        transport = ToolTransport(root, db, corpus)
        results = {}
        for name, expected, settings in specs():
            result = run(adapter=model, transport=transport, verify_claims=True, recover_docs=True,
                         complete_sources=True, grounded_diagnostics=True, scoped_experiments=True,
                         bind_explicit_runs=True, bind_trace_docs=True, budget=BUDGET, **settings)
            results[name] = result
            observed = summarize(expected, result, registry)
            print(name, observed["status"], observed["versions_in_answers"], observed["tools"], flush=True)
        assert config["model"] == model.describe()
    assert set(results) == {name for name, _, _ in specs()}
    reports = {}
    for name, expected, settings in specs():
        result = results[name]
        assert result["question"] == settings["question"]
        report = summarize(expected, result, registry)
        if report["status"] == "answered":
            audit_answer(result)
        reports[name] = report
    if args.replay:
        assert reports == sealed["reports"]
        return reports
    return {"configuration": config, "results": results, "reports": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--configuration", type=Path, default=HERE / "evaluation-config.json")
    parser.add_argument("--checkout", type=Path, default=REPO)
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout.resolve(strict=True)))
    from agent.assemble_development import write_json
    write_json(args.output, exercise(args))


if __name__ == "__main__":
    main()
