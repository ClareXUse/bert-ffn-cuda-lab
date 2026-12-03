"""Seal and independently replay the public profiler release evidence offline."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

from pydantic import TypeAdapter

from .assemble_development import write_json
from .attribution_probe import CASES as COMPARISON_CASES, MIXED, MODEL_CASES
from .audit_evidence_rebuild import EAGER, GRAPH, OLD_EAGER, OLD_GRAPH
from .claim_verification import CONTROLLED, LEGACY
from .eval_freeze import Label, hash_bytes, parse_bundle
from .evaluate_answers import score
from .evaluation_snapshot import encode
from .native_timing_probe import CASES as NATIVE_CASES
from .observability import replay
from .preview_report import load_preview, local_bytes, render_page
from .release_evaluation import audit_answer
from .release_preflight import MANIFEST, checked_file, verify_implementation
from .review_operations import verify_readiness, verify_recovery
from .session_fairness_probe import ARRIVALS, ROUND_ROBIN
from .trace_requests import checked_trace_gap
from .trace_wording_probe import CASES as TRACE_CASES, RUN


MAX_BYTES = 8 * 1024 * 1024
FORMAT = "profiler-review-packet/3"
IDENTITY = "packet.json"
PREVIEW_FILES = (
    "PREVIEW.html", "PREVIEW.md", "preview.json", "preflight/preflight.json",
    "preflight/evaluation-config.json", "receipts/registered-comparison.json",
    "receipts/partial-trace.json", "receipts/unregistered-p99.json",
)
PROBE_FILES = ("session-dispatch.json", "trace-wording.json", "native-timing.json", "attribution.json",
               "readiness.json", "model-retry.json")
EVALUATION_FILES = ("preflight/rubric.md", "preflight/development/questions.json", "preflight/development/labels.json")
FILES = frozenset(PREVIEW_FILES + PROBE_FILES + EVALUATION_FILES)


def identity(files, commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or set(files) != FILES:
        raise ValueError("A review packet requires the exact public file roster and full checkout commit")
    if sum(map(len, files.values())) > MAX_BYTES:
        raise ValueError("The public review packet exceeds its size limit")
    return {"format": FORMAT, "checkout_commit": commit,
            "files": {name: {"bytes": len(data), "sha256": hash_bytes(data)} for name, data in sorted(files.items())}}


def read_packet(path, expected_sha256=None):
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("The ZIP exceeds the review packet size limit")
    digest = hash_bytes(raw)
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError("The ZIP does not match the separately supplied SHA-256")
    with ZipFile(BytesIO(raw)) as archive:
        members = archive.infolist()
        names = {row.filename for row in members}
        if names != FILES | {IDENTITY} or len(names) != len(members) or sum(row.file_size for row in members) > MAX_BYTES:
            raise ValueError("Unexpected, duplicated or oversized ZIP members")
        files = {row.filename: archive.read(row) for row in members}
    saved = json.loads(files.pop(IDENTITY))
    if saved != identity(files, saved["checkout_commit"]):
        raise ValueError("A packet file differs from its recorded fingerprint")
    return files, saved, digest


def verify_task(row, expected_status):
    result, events = row["result"], row["events"]
    metrics = replay(result, require_references=True)["metrics"]
    audit_answer(result)
    ids = [entry["id"] for entry in events]
    if (not events or any(type(number) is not int or number <= 0 for number in ids) or ids != sorted(set(ids))
        or events[0]["kind"] != "created" or events[-1]["kind"] != "finished"
        or events[-1]["detail"]["status"] != expected_status or events[-1]["detail"]["reason"] != result["stop_reason"]
        or row["status"] != result["stop_reason"] or result["answer"]["status"] != expected_status
        or result["stop_reason"] != expected_status):
        raise ValueError("Task status or SSE events differ from the recorded outcome")
    return result, metrics


def tool_receipt(result, tool):
    rows = [step["result"] for step in result["trace"] if step["event"] == "tool" and step["name"] == tool]
    if len(rows) != 1 or rows[0]["status"] != "ok":
        raise ValueError(f"Missing a single successful {tool} receipt")
    return hash_bytes(encode(rows[0]))


def trace_metrics(result):
    return [row for claim in result["answer"]["claims"] for row in claim.get("trace_metrics", ())]


def verify_wording(report):
    cases = report["cases"]
    verified = 0
    for case, question, fields, missing in TRACE_CASES:
        target = "partial_answer" if fields and missing else "insufficient_evidence" if missing else "answered"
        row = cases[case]
        result, metrics = verify_task(row, target)
        displayed = sorted(item["field"] for item in trace_metrics(result))
        if (not row["passed"] or result["question"] != question + " Probe model-first."
            or displayed != sorted(fields) or row["reported_fields"] != displayed or tuple(row["expected_fields"]) != fields
            or tuple(row["expected_missing"]) != missing
            or metrics["model_calls"] != row["model_calls"] or metrics["model_calls"] != int(not missing)
            or (missing and not checked_trace_gap(result, RUN, missing)) or metrics["tool_calls"] != 1
            or tool_receipt(result, "summarize_trace") != report["trace_receipt_sha256"]):
            raise ValueError(f"Trace wording probe differs from its checked contract for {case}")
        verified += 1
    if report["model"] is not None or verified != report["passed"] or verified != report["total"] or verified != len(cases):
        raise ValueError("Trace wording probe counts or fixture mode do not reconcile")
    return verified


def verify_dispatch(report, receipt_hash):
    expected_order = {"fifo": ARRIVALS, "session-round-robin": ROUND_ROBIN}
    if set(report) != set(expected_order):
        raise ValueError("Expected both queue policy probes")
    answers = {}
    for policy, order in expected_order.items():
        row = report[policy]
        receipts = row["receipts"]
        if (row["policy"] != policy or tuple(row["arrival_order"]) != ARRIVALS
            or set(receipts) != set(ARRIVALS) or row["cross_session_status"] != 404):
            raise ValueError("Queue policy report does not contain the fixed workload")
        turns = {}
        admissions = {}
        markers = {}
        for case, receipt in receipts.items():
            result, metrics = verify_task(receipt, "answered")
            starts = [event["id"] for event in receipt["events"] if event["kind"] == "started"]
            queued = [event["id"] for event in receipt["events"] if event["kind"] == "dispatch_requested"]
            marker = "stalled" if case == "A0" else "model-first" if case.startswith("A") else "model-second"
            if (len(starts) != 1 or len(queued) != 1 or not result["question"].endswith(f"Probe {marker}.")
                or metrics["model_calls"] != 1 or metrics["tool_calls"] != 1
                or tool_receipt(result, "summarize_trace") != receipt_hash
                or [item["field"] for item in trace_metrics(result)] != ["kernel_events"]):
                raise ValueError(f"Missing the real queue and Trace receipt for {case}")
            if answers.setdefault(case, result["answer"]) != result["answer"]:
                raise ValueError("Queue policies returned different answers")
            turns[case] = (starts[0], receipt["events"][-1]["id"])
            admissions[case] = queued[0]
            markers[case] = marker
        if (tuple(sorted(turns, key=turns.get)) != order or tuple(row["dispatch_order"]) != order
            or len(set(admissions.values())) != len(admissions) or tuple(sorted(admissions, key=admissions.get)) != ARRIVALS
            or row["model_calls"] != [markers[case] for case in order]
            or row["first_dispatch_positions"] != {owner: next(i for i, case in enumerate(order, 1) if case.startswith(owner))
                                                   for owner in "ABC"}
            or any(turns[before][1] >= turns[after][0] for before, after in zip(order, order[1:]))):
            raise ValueError("Queue dispatch order cannot be replayed from SSE")
    return len(expected_order) * len(ARRIVALS)


def verify_native(report, preflight, labels):
    known = {row["arguments"]["run_id"]: row["sha256"] for row in preflight["native_baseline"]["representative_receipts"]
             if row["tool"] == "get_run_config" and row["arguments"]["run_id"] in report["receipt_hashes"]}
    if report["receipt_hashes"] != known or len(known) != 2:
        raise ValueError("Native timing receipts differ from release preflight")
    cases = report["cases"]
    for case, question, run_id, measurements in NATIVE_CASES:
        label = labels[f"native-round-clock-{case}"]
        row = cases[case]
        result, metrics = verify_task(row, label.outcome)
        checked = score(label, result, evaluator_version=preflight["evaluator_version"])
        if (not row["passed"] or not checked["deterministic_gate"] or row["expected_run"] != run_id
            or result["question"] != question or row["model_calls"] != metrics["model_calls"] or metrics["model_calls"]
            or tool_receipt(result, "get_run_config") != known[run_id]
            or row["expected_metrics"] != [list(item) for item in measurements]
            or (case.endswith("wrong-platform") and result["trace"][-1].get("code") != "native_timing_platform_conflict")
            or row["reported_metrics"] != [list(item) for item in sorted(measurements)]):
            raise ValueError(f"Native timing probe differs from its checked contract for {case}")
    size = len(NATIVE_CASES)
    if report["model"] is not None or size != len(cases) or size != report["passed"] or size != report["total"]:
        raise ValueError("Native timing probe counts or offline mode do not reconcile")
    return size


def verify_comparisons(report, preflight, labels):
    cases = set(COMPARISON_CASES) - MODEL_CASES
    if (set(report["cases"]) != cases or report["model"] is not None
        or report["total"] != len(cases) or report["passed"] != len(cases)):
        raise ValueError("Comparison probe counts or offline mode do not reconcile")
    pairs = {(EAGER, GRAPH): CONTROLLED, (OLD_EAGER, OLD_GRAPH): LEGACY, (OLD_EAGER, GRAPH): "config_conflict"}
    known = {pairs[pair]: row["sha256"] for row in preflight["tool_receipts"] if row["tool"] == "compare_runs"
             and (pair := (row["arguments"]["baseline_id"], row["arguments"]["treatment_id"])) in pairs}
    if set(known) != set(pairs.values()) or report["registered_comparisons"] != {
        cohort: known[cohort] for cohort in (CONTROLLED, LEGACY)
    }:
        raise ValueError("Comparison probe receipts differ from release preflight")
    for case in sorted(cases):
        question, topics, target = COMPARISON_CASES[case]
        row = report["cases"][case]
        status = "partial_answer" if topics or case in MIXED else "insufficient_evidence"
        result, metrics = verify_task(row, status)
        cohort = LEGACY if case in {"warmup-zh", "legacy-wall-partial"} else CONTROLLED
        comparison = [event["result"] for event in result["trace"] if event.get("name") == "compare_runs"]
        proof = result["answer"]["refusal_evidence"]
        conflict = target == "config_conflict"
        prefix = "mixed-comparison" if case in MIXED else "attribution"
        label = labels[f"{prefix}-{case}"] if status == "partial_answer" else None
        if (not row["passed"] or result["question"] != question or metrics["model_calls"] or row["model_calls"]
            or len(comparison) != 1 or hash_bytes(encode(comparison[0])) != known[target if conflict else cohort]
            or row["comparison_sha256"] != (None if conflict else known[cohort])
            or (label is None and proof["code"] != target)
            or (label is not None and not score(label, result)["deterministic_gate"])):
            raise ValueError(f"Comparison probe differs from its checked contract for {case}")
    return len(cases)


def verify_contents(files):
    manifest = json.loads(MANIFEST.read_bytes())
    for file, key in (("preflight/evaluation-config.json", "evaluation_config"), ("preflight/rubric.md", "rubric")):
        if files[file] != checked_file(manifest[key]):
            raise ValueError(f"Bundled {key} differs from this checkout")
    configuration = json.loads(files["preflight/evaluation-config.json"])
    verify_implementation(configuration)
    questions, label_bytes = (files[f"preflight/development/{kind}.json"] for kind in ("questions", "labels"))
    preflight = json.loads(files["preflight/preflight.json"])
    if (parse_bundle(questions, label_bytes, "development")[0] != manifest["development_bundle"]
        or preflight["development_bundle"] != manifest["development_bundle"]
        or preflight["portable_source_snapshot"] != configuration["source_snapshot"]
        or preflight["rubric_sha256"] != hash_bytes(files["preflight/rubric.md"])):
        raise ValueError("Public evaluation inputs do not match the release preflight")
    with TemporaryDirectory(prefix="profiler-review-packet-") as folder:
        root = Path(folder)
        for name in PREVIEW_FILES:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(files[name])
        summary, comparison, cases = load_preview(root.resolve())
        if summary["model_enabled"] or render_page(summary, comparison, cases).encode() != files["PREVIEW.html"]:
            raise ValueError("Offline preview HTML differs from a fresh render of the saved receipts")
    wording = json.loads(files["trace-wording.json"])
    known = [row["sha256"] for row in preflight["tool_receipts"] if row["tool"] == "summarize_trace"
             and row["arguments"] == {"run_id": RUN} and row["status"] == "ok"]
    if known != [wording["trace_receipt_sha256"]]:
        raise ValueError("The registered Trace receipt differs from release preflight")
    labels = {label.id: label for label in TypeAdapter(list[Label]).validate_json(label_bytes)}
    return {"public_cases": summary["public_cases"], "preview_receipts": len(cases),
            "wording_receipts": verify_wording(wording),
            "queue_receipts": verify_dispatch(json.loads(files["session-dispatch.json"]), wording["trace_receipt_sha256"]),
            "native_receipts": verify_native(json.loads(files["native-timing.json"]), preflight, labels),
            "comparison_receipts": verify_comparisons(json.loads(files["attribution.json"]), preflight, labels),
            "readiness_responses": verify_readiness(json.loads(files["readiness.json"]), comparison),
            "recovery_tasks": verify_recovery(json.loads(files["model-retry.json"]), known[0]),
            "html_sha256": hash_bytes(files["PREVIEW.html"]), "independent_cases": 0, "human_ratings": 0}


def seal(preview, output, commit):
    root = preview.resolve(strict=True)
    files = {name: local_bytes(root, name) for name in FILES}
    manifest = identity(files, commit)
    result = verify_contents(files)
    files[IDENTITY] = encode(manifest)
    payload = BytesIO()
    with ZipFile(payload, "w") as archive:
        for name, content in sorted(files.items()):
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED, compresslevel=9)
    raw = payload.getvalue()
    with output.open("xb") as file:
        file.write(raw)
    return {**result, "checkout_commit": commit, "archive_sha256": hash_bytes(raw)}


def verify(packet, expected_sha256=None):
    files, manifest, digest = read_packet(packet, expected_sha256)
    return {**verify_contents(files), "checkout_commit": manifest["checkout_commit"], "archive_sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("seal", help="Create a deterministic ZIP from a completed public preview")
    for arg in ("preview", "output"):
        build.add_argument("--" + arg, required=True, type=Path)
    build.add_argument("--commit", required=True)
    check = actions.add_parser("verify", help="Read and replay a public packet without running a service")
    check.add_argument("--packet", required=True, type=Path)
    check.add_argument("--sha256", help="Check against an archive checksum obtained separately")
    check.add_argument("--output", type=Path, help="Write the verified counts and fingerprints as JSON")
    args = parser.parse_args()
    try:
        if args.action == "seal":
            result = seal(args.preview, args.output, args.commit)
        else:
            result = verify(args.packet, args.sha256)
            if args.output is not None:
                write_json(args.output, result)
    except (OSError, BadZipFile, ValueError, RuntimeError, TypeError, KeyError, IndexError) as exc:
        parser.exit(2, f"Review packet failed verification: {exc}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
