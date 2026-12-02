"""Pinned CPU document-retrieval worker for paired RRF and rerank evaluation."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from .evidence import EvidenceError
from .retrieval import LocalModels, SearchRequest, SQLiteVectors, search_docs
from .runtime_tools import ToolResult, failure, project_docs, validate_call


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--method", choices=("rrf", "rerank"), required=True)
    parser.add_argument("--fingerprints", required=True)
    args = parser.parse_args()
    payload = json.load(sys.stdin)
    request = validate_call(payload["name"], payload["arguments"])
    actual = ",".join(fingerprint(path) for path in (args.corpus, args.vectors, args.models / "manifest.json"))
    if actual != args.fingerprints:
        result = failure("source_changed", "Retrieval worker sources do not match the evaluation snapshot.")
    elif isinstance(request, ToolResult):
        result = request
    elif payload["name"] != "search_docs":
        result = failure("tool_disallowed", "This worker only handles document retrieval.")
    else:
        try:
            result = project_docs(search_docs(args.corpus, SQLiteVectors(args.vectors), LocalModels(args.models),
                                             SearchRequest(**request.model_dump(), method=args.method)))
        except EvidenceError as exc:
            result = failure(exc.code, str(exc)[:240])
    print(result.model_dump_json())


if __name__ == "__main__":
    main()
