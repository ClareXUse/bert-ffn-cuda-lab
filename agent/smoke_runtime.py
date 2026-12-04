"""Run the P06 development smoke suite against the real loopback model."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from .ollama_local import ModelFailure, Ollama
from .review_cases import CaseLibrary
from .runtime import Budget, ToolTransport, run


class DelayFirstDocument(ToolTransport):
    """Inject a real subprocess timeout at the transport boundary once."""

    def __init__(self, root, db, corpus):
        super().__init__(root, db, corpus)
        self.delayed = False

    def invoke(self, name, arguments, timeout):
        if name == "search_docs" and not self.delayed:
            self.delayed = True
            # The actual document worker is available for the distinct retry.
            return self._execute([sys.executable, "-c", "import time; time.sleep(15)"],
                                 {"name": name, "arguments": arguments}, min(timeout, .4))
        return super().invoke(name, arguments, timeout)


def write(path, data):
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--suite", choices=["p06", "p07"], default="p06")
    args = parser.parse_args()
    verified = args.suite == "p07"
    case_data = Path(__file__).with_name("claim_smokes.json" if verified else "runtime_smokes.json").read_bytes()
    cases_memory = CaseLibrary.read() if verified else None
    cases = json.loads(case_data)
    if args.case:
        cases = [case for case in cases if case["id"] in args.case]
        if set(args.case) != {case["id"] for case in cases}:
            parser.error("Unknown smoke case")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    model = Ollama(output_tokens=850 if verified else 640)
    details = model.describe()
    before = model.resident()
    if any(name != model.model for name in before):
        parser.error("Another local model is resident; choose a separate run window")
    args.out.mkdir(parents=True, exist_ok=False)
    session = []
    released = None
    try:
        for case in cases:
            budget = Budget()
            transport = ToolTransport(args.root, args.db, args.corpus)
            if case.get("fault") == "first_doc_timeout":
                transport = DelayFirstDocument(args.root, args.db, args.corpus)
            elif case.get("fault") == "model_deadline":
                budget = replace(budget, model_timeout=.001, model_retries=0)
            resident = model.resident()
            hints = cases_memory.hints(case.get("cohort"), case.get("protocol")) if cases_memory else []
            result = run(case["question"], model, transport, budget=budget,
                         required_sources=case.get("required_sources", []), cohort=case.get("cohort"),
                         verify_claims=verified, docs_version=case.get("docs_version"), case_hints=hints)
            result.update(case=case["id"], injected_fault=case.get("fault"), model=details,
                          resident_before=resident, source_commit=commit, source_dirty=dirty)
            write(args.out / (case["id"] + ".json"), result)
            entry = {k: result[k] for k in ("case", "elapsed_seconds", "stop_reason", "tool_calls", "tokens")}
            entry["calls"] = [e["name"] for e in result["trace"] if e["event"] == "tool"]
            session.append(entry)
            print(json.dumps(entry), flush=True)
    finally:
        if not before:
            try:
                released = model.release_and_confirm()
            except ModelFailure as exc:
                released = {"error": exc.code, "confirmed_unloaded": False}
        write(args.out / "session.json", {"model": details, "resident_before": before,
                                          "release_result": released, "resident_after": model.resident(),
                                          "source_commit": commit, "source_dirty": dirty,
                                          "suite": args.suite,
                                          "case_file_sha256": hashlib.sha256(case_data).hexdigest(),
                                          "cases": session})


if __name__ == "__main__":
    main()
