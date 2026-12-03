"""Run the original directed schedule question with the local pinned model."""

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.observability import replay
from agent.ollama_local import Ollama
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_answer
from agent.runtime import Budget, ToolTransport, run
from agent.runtime_tools import failure

QUESTION = (
    "According to PyTorch 2.7, How does torch.profiler.schedule use skip_first_wait? "
    "For this recovery check, use search_docs with exact query 'recovery-probe-timeout' first. "
    "If that lookup fails, use search_docs with query 'torch.profiler.schedule skip_first_wait' and cite its returned evidence."
)


class TimeoutFirstLookup(ToolTransport):
    def invoke(self, name, arguments, timeout):
        if name == "search_docs" and arguments.get("query") == "recovery-probe-timeout":
            return failure("tool_timeout", "The first documentation query timed out.")
        return super().invoke(name, arguments, timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    model = Ollama(output_tokens=850)
    identity = model.admit(8)
    result = run(QUESTION, model, TimeoutFirstLookup(root, db, corpus), tool_names={"search_docs"},
                 required_sources=["official_docs"], docs_version="2.7", verify_claims=True, recover_docs=True,
                 budget=Budget(max_tools=5, total_seconds=75, model_timeout=40, model_retries=0))
    checked = replay(result, require_references=True)
    audit_answer(result)
    receipts = [row for row in result["trace"] if row["event"] == "tool"]
    audit = RegisteredReceiptReplay(root, db=db, corpus=corpus).audit(receipts)
    write_json(args.output, {"model": identity, "result": result, "receipt_audit": audit,
                             "model_calls": checked["metrics"]["model_calls"]})


if __name__ == "__main__":
    main()
