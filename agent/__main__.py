"""Operator CLI for building the evidence index and calling registered tools."""

import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from .code_index import CodeRequest, build_code_index, search_code

from .evidence import CompareRequest, EvidenceCatalog, EvidenceError, EvidenceRequest
from .evidence import Publication, ROUND_TWO, RunRequest, index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--db", type=Path, required=True)
    commands = parser.add_subparsers(dest="tool", required=True)
    build = commands.add_parser("index")
    build.add_argument("--publication", action="append", default=[])
    build_code = commands.add_parser("index_code")
    build_code.add_argument("--git-root", type=Path, default=Path.cwd())
    commands.add_parser("list_runs")
    for name in ("get_run_config", "summarize_trace", "get_evidence", "compare_runs", "search_code"):
        tool = commands.add_parser(name)
        tool.add_argument("arguments", help="JSON object of registered tool parameters")
    args = parser.parse_args()
    catalog = EvidenceCatalog(args.root, args.db)
    tools = {"get_run_config": (RunRequest, catalog.get_run_config),
             "summarize_trace": (RunRequest, catalog.summarize_trace),
             "get_evidence": (EvidenceRequest, catalog.get_evidence),
             "compare_runs": (CompareRequest, catalog.compare_runs),
             "search_code": (CodeRequest, lambda request: search_code(args.db, catalog, request))}
    try:
        if args.tool == "index":
            publications = [ROUND_TWO, *(Publication.model_validate_json(p) for p in args.publication)]
            result = index(args.root, args.db, publications)
        elif args.tool == "index_code":
            result = build_code_index(args.db, args.git_root, catalog)
        elif args.tool == "list_runs":
            result = catalog.list_runs()
        else:
            request, run = tools[args.tool]
            result = run(request.model_validate_json(args.arguments))
    except ValidationError as exc:
        unit_conflict = any(error["loc"] == ("unit",) for error in exc.errors())
        return output_error("unit_conflict" if unit_conflict else "invalid_arguments",
                            "Request does not match the tool schema")
    except EvidenceError as exc:
        return output_error(exc.code, str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def output_error(code, message):
    print(json.dumps({"error": {"code": code, "message": message}}, ensure_ascii=False))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
