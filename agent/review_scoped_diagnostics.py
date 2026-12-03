"""Verify registered diagnostic tasks bundled for offline reviewers."""

from collections import Counter
import json
from pathlib import Path

from .evaluate_answers import score
from .frozen_receipts import tool_rows
from .observability import replay
from .release_evaluation import audit_answer
from .review_operations import verify_events


DIAGNOSTICS = {
    "distinct-trace": ("p124", "distinct-trace-replay.json", "distinct-trace-receipts.json"),
    "native-timing": ("p125", "native-round-phrasing.json", "native-round-phrasing-receipts.json"),
    "timing-batch": ("p126", "timing-batch-discovery.json", "timing-batch-discovery-receipts.json"),
}
FILES = frozenset(receipts for _, _, receipts in DIAGNOSTICS.values())
REQUEST_FIELDS = ("question", "cohort", "document_version", "required_sources", "claim_verification")


def verify_result(name, result, expected, label, evaluator_version):
    replay(result, require_references=True)
    audit_answer(result)
    if any(result[key] != expected[key] for key in REQUEST_FIELDS) or result["stop_reason"] != expected["stop_reason"]:
        raise ValueError(f"Diagnostic request or decision differs from the public case: {name}")
    if tool_rows(result) != tool_rows(expected):
        raise ValueError(f"Diagnostic tool receipts differ from the checked source receipts: {name}")
    if ([(item["event"], item.get("code")) for item in result["trace"]]
        != [(item["event"], item.get("code")) for item in expected["trace"]]):
        raise ValueError(f"Diagnostic execution differs from the checked task trace: {name}")
    answer = result["answer"]
    if ("clarification" not in expected["answer"]
            and expected["trace"] == [{"event": "answer_check", "code": "requested_cohort_conflict"}]):
        # Replay has already verified the new clarification against the original request.
        answer = {key: value for key, value in answer.items() if key != "clarification"}
    if answer != expected["answer"]:
        raise ValueError(f"Diagnostic answer differs from the checked public answer: {name}")
    if label is not None and not score(label, result, evaluator_version=evaluator_version)["deterministic_gate"]:
        raise ValueError(f"Diagnostic result does not meet its public label: {name}")


def verify_scoped_diagnostics(files, labels, evaluator_version):
    groups = {}
    for group, (pin, _, filename) in DIAGNOSTICS.items():
        reference_path = Path(__file__).parent / f"{pin}-evidence" / "after-receipts.json"
        archived = json.loads(reference_path.read_bytes())
        pinned = archived["cases"]
        payload = json.loads(files[filename])
        if set(payload) != set(archived) or payload.keys() - {"cases", "model_identity", "model"} or any(
            value is not None for key, value in payload.items() if key != "cases"
        ):
            raise ValueError(f"Diagnostic packet includes an unexpected model or workload: {group}")
        cases = payload["cases"]
        if cases.keys() != pinned.keys():
            raise ValueError(f"Diagnostic case roster differs from checked evidence: {group}")

        outcomes = Counter()
        calls = public_cases = events_count = 0
        for name, row in cases.items():
            reference = pinned[name]
            label = labels.get(name)
            if label is None and name != "alias-p00-conflict":
                raise ValueError(f"Diagnostic case lacks its public development label: {name}")
            result, http = row["result"], row["http"]
            verify_result(name, result, reference["result"], label, evaluator_version)
            verify_result(name, http["result"], reference["http"]["result"], label, evaluator_version)
            events = http["events"]
            # Some original probes return the complete SSE stream without a separate stored cursor.
            if not events:
                raise ValueError(f"Diagnostic task lacks its SSE events: {name}")
            verify_events({"events": events, "cursor": http.get("cursor", events[-1]["id"])}, "finished")
            if ([(event["kind"], event["detail"]) for event in events]
                != [(event["kind"], event["detail"]) for event in reference["http"]["events"]]
                or (http.get("status", result["stop_reason"]) != result["stop_reason"])):
                raise ValueError(f"Diagnostic SSE events differ from the checked task history: {name}")
            attempts = [{"name": item["name"], "attempt": index, "status": item["result"]["status"],
                         "error_code": (item["result"]["error"] or {}).get("code")}
                        for index, item in enumerate((item for item in http["result"]["trace"] if item["event"] == "tool"), 1)]
            if [row["detail"] for row in events if row["kind"] == "tool"] != attempts:
                raise ValueError(f"Diagnostic SSE tool events do not match the saved receipts: {name}")
            outcomes[result["answer"]["status"]] += 1
            calls += len(attempts)
            public_cases += label is not None
            events_count += len(events)
        groups[group] = {"tasks": len(cases), "public_development_cases": public_cases, "tool_receipts": calls,
                         "events": events_count, "outcomes": dict(outcomes)}
    return groups
