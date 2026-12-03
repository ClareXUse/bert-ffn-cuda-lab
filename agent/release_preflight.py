"""Rebuild the public evaluation bundle and verify a prepared release snapshot."""

import argparse
import json
from pathlib import Path
from sqlite3 import DatabaseError
from urllib.parse import urlsplit

from httpx import HTTPError
from pydantic import TypeAdapter

from .assemble_development import assemble, write_json
from .audit_eval_numbers import audit as audit_numbers, audit_native_timings, audit_trace_refusals, audit_traces
from .audit_evidence_rebuild import PROBES
from .audit_laptop_evidence import audit as audit_laptop
from .audit_native_evidence import audit as audit_native
from .claim_verification import official_facts
from .eval_freeze import Case, FreezeError, Label, hash_bytes, read_bundle
from .eval_overlap import registered_coverage
from .evaluate_answers import model_and_config
from .evaluation_snapshot import encode
from .evidence import EvidenceCatalog, has_synchronized_wall
from .reviewer_preflight import comparison_label_issues
from .runtime_tools import dispatch
from .service_smoke import DOCS, run as smoke_service
from .tasks import source_snapshot
from .trace_requests import PARTIAL_ANSWER


REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "deliveries/profiler-agent/preflight-manifest.json"


def checked_file(entry):
    path = REPO / entry["path"]
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hash_bytes(raw) != entry["sha256"]:
        raise FreezeError(f"Published {path.name} differs from the release manifest")
    return raw


def verify_implementation(configuration):
    for name, expected in configuration["implementation"].items():
        raw = (REPO / "agent" / name).read_bytes().replace(b"\r\n", b"\n")
        if hash_bytes(raw) != expected:
            raise FreezeError(f"Evaluation implementation differs from the pinned config: {name}")


def verify_snapshot(root, configuration, *, check_model=False):
    verify_implementation(configuration)
    paths = root, root / "evidence.sqlite", root / "corpus.sqlite"
    if source_snapshot(*paths, portable=True) != configuration["source_snapshot"]:
        raise FreezeError("Rebuilt evidence differs from the pinned release configuration")
    if check_model:
        _, actual = model_and_config(*paths, configuration["arms"])
        if actual != configuration:
            raise FreezeError("Live evaluation configuration differs from the pinned release configuration")
    return paths


def verify_tools(catalog, corpus):
    receipts = []
    comparison = None
    for tool, arguments, expected_error in PROBES:
        reply = dispatch(catalog, corpus, tool, arguments)
        error = reply.error.code if reply.error else None
        if (reply.status, error) != ("error" if expected_error else "ok", expected_error):
            raise FreezeError(f"Unexpected release tool outcome for {tool}: {error}")
        if tool == "compare_runs" and expected_error is None:
            groups = (reply.data[side]["processes"] for side in ("baseline", "treatment"))
            wall = all(group and all({"wall_p50_ms", "wall_p95_ms"} <= process.keys() for process in group)
                       for group in groups)
            if not has_synchronized_wall(reply.data["condition"]) or not wall:
                raise FreezeError("The registered wall timing fields are incomplete")
            if comparison is None:
                comparison = reply.data
        receipts.append({"tool": tool, "arguments": arguments, "status": reply.status, "error": error,
                         "sha256": hash_bytes(encode(reply.model_dump(mode="json")))})
    return receipts, comparison


def loopback_url(value):
    parsed = urlsplit(value)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
        or parsed.username is not None or parsed.password is not None or parsed.path not in ("", "/")
        or parsed.query or parsed.fragment):
        raise argparse.ArgumentTypeError("Use the local profiler HTTP origin")
    return value.rstrip("/")


def verify_release(root, output, *, check_model=False, service_url=None):
    manifest = json.loads(MANIFEST.read_bytes())
    config_raw = checked_file(manifest["evaluation_config"])
    config = json.loads(config_raw)
    rubric = checked_file(manifest["rubric"])
    workspace = verify_snapshot(root, config, check_model=check_model)
    catalog = EvidenceCatalog(*workspace[:2])
    receipts, comparison = verify_tools(catalog, workspace[2])
    members = [(REPO / questions, REPO / labels) for questions, labels in manifest["development_members"]]
    bundle = assemble(members, output / "development")
    if bundle != manifest["development_bundle"]:
        raise FreezeError("Assembled development cases differ from the release manifest")
    labels = TypeAdapter(list[Label]).validate_json((output / "development/labels.json").read_bytes())
    gold = {label.id: label for label in labels}
    cases = TypeAdapter(list[Case]).validate_json((output / "development/questions.json").read_bytes())
    invalid_comparisons = sum(bool(comparison_label_issues(catalog, case, gold[case.id], corpus=workspace[2])) for case in cases)
    if invalid_comparisons:
        raise FreezeError(f"{invalid_comparisons} public comparison labels differ from the scoped tool evidence")
    differences, _ = audit_numbers(catalog, labels)
    trace_targets = audit_traces(catalog, labels)
    native_targets = audit_native_timings(catalog, labels)
    trace_refusals = audit_trace_refusals(catalog, labels)
    *_, development_evidence = read_bundle(output / "development/questions.json", output / "development/labels.json", "development")
    held_source_coverage = registered_coverage(catalog.list_runs(), development_evidence, official_facts())
    if differences:
        raise FreezeError(f"{len(differences)} public timing targets differ from the rebuilt evidence")
    report = {"development_bundle": bundle, "timing_targets_verified": sum(len(label.numbers) for label in labels),
              "trace_targets_verified": len(trace_targets), "trace_refusal_targets_verified": len(trace_refusals),
              "exact_trace_answer_labels_verified": sum(label.exact_trace_fields for label in labels),
              "partial_trace_answers_verified": sum(label.outcome == PARTIAL_ANSWER and label.trace_refusal is not None
                                                    for label in labels),
              "partial_comparison_labels": sum(bool(label.comparison_metric_gaps or label.attribution_gap) for label in labels),
              "partial_protocol_labels": sum(bool(label.within_protocol_gaps) for label in labels),
              "holdout_evidence_coverage": held_source_coverage,
              "laptop_diagnostic": audit_laptop(catalog, workspace[2]),
              "native_baseline": audit_native(catalog, workspace[2]), "native_targets_verified": len(native_targets),
              "tool_receipts": receipts,
              "evaluation_config_sha256": hash_bytes(config_raw), "rubric_sha256": hash_bytes(rubric),
              "portable_source_snapshot": config["source_snapshot"], "evaluator_version": config["evaluator_version"],
              "live_model_config_verified": check_model, "service_verified": service_url is not None}
    if service_url is not None:
        service = smoke_service(service_url, use_model=False)
        if service["http"]["comparison"] != comparison:
            raise FreezeError("The running service uses a different timing snapshot")
        docs = dispatch(catalog, workspace[2], "search_docs", DOCS).model_dump(mode="json")
        if docs["status"] != "ok" or service["http"]["document_citations"] != docs["sources"]:
            raise FreezeError("The running service uses a different document snapshot")
        report["service"] = {"http_mcp_comparison_parity": service["mcp"]["comparison_parity"],
                             "http_mcp_document_parity": service["mcp"]["document_parity"],
                             "mcp_tools": service["mcp"]["tool_names"], "cross_session": service["http"]["cross_session"],
                             "sse_terminal_event": service["sse"]["after_reconnect"][-1]["kind"]}
    (output / "evaluation-config.json").write_bytes(config_raw)
    (output / "rubric.md").write_bytes(rubric)
    write_json(output / "preflight.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Prepared evidence and corpus indexes")
    parser.add_argument("--output", type=Path, required=True, help="A new directory for public output")
    parser.add_argument("--check-model", action="store_true", help="Compare live local model metadata without generation")
    parser.add_argument("--service-url", type=loopback_url, help="Also check an already running local HTTP/MCP service")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    try:
        report = verify_release(args.root, args.output, check_model=args.check_model, service_url=args.service_url)
    except (OSError, ValueError, RuntimeError, HTTPError, DatabaseError) as exc:
        parser.exit(2, f"Release preflight did not pass: {exc}\n")
    print(json.dumps({"public_cases": report["development_bundle"]["count"],
                      "tool_receipts": len(report["tool_receipts"]),
                      "report": str(args.output / "preflight.json")}))


if __name__ == "__main__":
    main()
