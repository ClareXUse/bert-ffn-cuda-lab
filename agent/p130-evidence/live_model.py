import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.ollama_local import Ollama
from agent.observability import replay
from agent.registered_receipts import RegisteredReceiptReplay
from agent.runtime import Budget, ToolTransport, run

parser = argparse.ArgumentParser(description="Check the native HTTP path against the pinned real model")
parser.add_argument("--root", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
options = parser.parse_args()
root = options.root.resolve(strict=True)
catalog, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
model = Ollama(output_tokens=850)
identity = model.admit(8)
result = run(
    "Look up the official PyTorch torch.cuda.Event documentation with search_docs before answering. "
    "What does enable_timing control? Cite the documentation retrieved by the tool.",
    model, ToolTransport(root, catalog, corpus), tool_names={"search_docs"}, required_sources={"official_docs"},
    budget=Budget(max_tools=3, total_seconds=100, model_timeout=55, model_retries=0),
)
events = [row for row in result["trace"] if row["event"] == "tool"]
if result["stop_reason"] != "answered" or not any(row["name"] == "search_docs" and row["result"]["status"] == "ok"
                                                 for row in events):
    write_json(options.output, {"model": identity, "result": result})
    parser.exit(1, "Real model did not produce a cited answer from the registered tool\n")
audit = RegisteredReceiptReplay(root, db=catalog, corpus=corpus).audit(events)
assert audit["matched_tool_receipts"] == len(events)
replay(result, require_references=True)
write_json(options.output, {"model": identity, "result": result, "receipt_audit": audit})
