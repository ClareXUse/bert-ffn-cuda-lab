"""Recheck a known document miss with live tools and model continuation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from pydantic import TypeAdapter

from .assemble_development import write_json
from .eval_freeze import Case, Label, read_bundle
from .evaluate_answers import BUDGET, score
from .ollama_local import Ollama
from .runtime import ToolTransport, run


class ModelWithSavedPrefix:
    def __init__(self, model, prefix):
        self.model = model
        self.prefix = iter(prefix)

    def chat(self, messages, tools, timeout):
        saved = next(self.prefix, None)
        if saved is not None:
            return {**saved, "replayed_model_reply": True}
        return self.model.chat(messages, tools, timeout)


def read_prefix(path, case):
    result = json.loads(path.read_bytes())["result"]
    if result["question"] != case.question or result["stop_reason"] != "claim_verification_failed":
        raise ValueError("The saved result must be this case's verification failure")
    prefix = []
    for event in result["trace"]:
        if event["event"] == "answer_check":
            break
        if event["event"] == "model":
            prefix.append({key: value for key, value in event.items()
                           if key in {"message", "prompt_eval_count", "eval_count"}})
    if len(prefix) != 2 or not prefix[0]["message"].get("tool_calls") or prefix[1]["message"].get("tool_calls"):
        raise ValueError("Expected one saved query choice and one rejected answer")
    return prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "db", "corpus", "questions", "labels", "failed-result", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--pairs", type=int, default=3, choices=range(1, 7))
    args = parser.parse_args()
    bundle, *_ = read_bundle(args.questions, args.labels, "development")
    case = next(row for row in TypeAdapter(list[Case]).validate_json(args.questions.read_bytes()) if row.id == args.case)
    label = next(row for row in TypeAdapter(list[Label]).validate_json(args.labels.read_bytes()) if row.id == args.case)
    prefix = read_prefix(args.failed_result, case)
    args.output.mkdir(parents=True, exist_ok=False)
    model = Ollama(output_tokens=850)
    details = model.describe()
    transport = ToolTransport(args.root, args.db, args.corpus)
    rows = []
    for pair in range(args.pairs):
        for enabled in (False, True) if pair % 2 == 0 else (True, False):
            adapter = ModelWithSavedPrefix(model, prefix)
            result = run(case.question, adapter, transport, budget=BUDGET, required_sources=case.required_sources,
                         docs_version=case.docs_version, cohort=case.cohort, verify_claims=True,
                         complete_sources=True, scoped_experiments=True, grounded_diagnostics=True, recover_docs=enabled)
            metric = score(label, result)
            out = args.output / f"{pair + 1:02d}-{'widen' if enabled else 'baseline'}.json"
            write_json(out, result)
            expansions = sum(event.get("origin") == "documentation_recovery" for event in result["trace"])
            actual_calls = sum(event["event"] in {"model", "model_error"} and not event.get("replayed_model_reply")
                               for event in result["trace"])
            row = {"pair": pair + 1, "widen": enabled, "passes": metric["deterministic_gate"],
                   "stop_reason": result["stop_reason"], "extra_document_searches": expansions,
                   "live_model_attempts": actual_calls, "file": out.name,
                   "sha256": sha256(out.read_bytes()).hexdigest()}
            rows.append(row)
            print(pair + 1, enabled, metric["deterministic_gate"], result["stop_reason"], flush=True)
    if model.describe() != details:
        raise ValueError("The model changed during replay")
    write_json(args.output / "summary.json", {"case": case.id, "bundle": bundle, "model": details,
               "replayed_model_replies_per_run": len(prefix),
               "failed_result_sha256": sha256(args.failed_result.read_bytes()).hexdigest(), "cells": rows})


if __name__ == "__main__":
    main()
