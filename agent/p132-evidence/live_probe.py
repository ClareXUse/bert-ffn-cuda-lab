"""Run one directed Qwen recovery question and audit citations on its actual receipts."""

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.claim_verification import ProposedAnswer, VerifyClaims
from agent.observability import replay
from agent.ollama_local import Ollama
from agent.registered_receipts import RegisteredReceiptReplay
from agent.runtime import Budget, ToolTransport, run
from agent.runtime_tools import failure


class TimeoutFirstLookup(ToolTransport):
    def invoke(self, name, arguments, timeout):
        if name == "search_docs" and arguments.get("query") == "recovery-probe-timeout":
            return failure("tool_timeout", "The first documentation query timed out.")
        return super().invoke(name, arguments, timeout)


QUESTION = (
    "According to PyTorch 2.7, which profiler activity values request CPU and CUDA activity? "
    "For this recovery check, use search_docs with exact query 'recovery-probe-timeout' first. "
    "If that lookup fails, use search_docs with query 'profiler activity groups' and cite its returned evidence."
)


def audit_citations(result):
    trace = result["trace"]
    sources = {}
    for record in trace:
        if record["event"] == "tool":
            for eid, item in zip(record.get("reference_ids", []), record["result"]["sources"], strict=True):
                sources.setdefault(eid, item)
    verifier = VerifyClaims(sources, trace, docs_version="2.7")
    checks = {}
    for eid, reference in sources.items():
        proposal = ProposedAnswer.model_validate({"status": "answered", "claims": [{
            "kind": "documentation", "fact": "profiler_activity_selection", "version": "2.7", "citations": [eid],
        }]})
        checked, errors = verifier.review(proposal)
        checks[eid] = {"passes": bool(checked) and not errors, "issues": errors,
                       "source_id": reference["source_id"], "url": reference["url"]}
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expand", action="store_true")
    parser.add_argument("--citation-audit", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    model = Ollama(output_tokens=850)
    identity = model.admit(8)
    result = run(QUESTION, model, TimeoutFirstLookup(root, db, corpus), tool_names={"search_docs"},
                 required_sources=["official_docs"], docs_version="2.7", verify_claims=True,
                 recover_docs=args.expand,
                 budget=Budget(max_tools=4, total_seconds=120, model_timeout=55, model_retries=0))
    receipts = [row for row in result["trace"] if row["event"] == "tool"]
    audit = RegisteredReceiptReplay(root, db=db, corpus=corpus).audit(receipts)
    replay(result, require_references=True)
    write_json(args.output, {"model": identity, "result": result, "receipt_audit": audit})
    if args.citation_audit:
        write_json(args.citation_audit, {"source_trace": args.output.name, "citation_checks": audit_citations(result)})
    assert receipts and (receipts[0]["result"].get("error") or {}).get("code") == "tool_timeout"


if __name__ == "__main__":
    main()
