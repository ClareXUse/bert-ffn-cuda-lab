"""Summarize profiler traces and replay their saved tool receipts offline."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

from .comparison_attribution import CODE as ATTRIBUTION_GAP, METRIC_PARTIAL, replay_partial_comparison
from .comparison_refusals import CODE as COMPARISON_GAP, replay_comparison_gap
from .claim_verification import ClaimError, ProposedAnswer, VerifyClaims, unfence
from .profile_capture_diagnosis import PROFILE_DIAGNOSED, PROFILE_DIAGNOSIS_ORIGIN, replay_profile_diagnosis
from .profile_schedule_diagnosis import SCHEDULE_CHECKED, SCHEDULE_ORIGIN, replay_profile_schedule
from .profile_window_diagnosis import WINDOW_CHECKED, WINDOW_ORIGIN, profile_window, replay_profile_window
from .runtime import BUDGET_RECEIPT_REASONS, inferred_source_scope, requested_scope_clarification
from .runtime_tools import TOOLS, TOOL_OPERATIONAL_ERRORS, ToolResult, unresolved_tool_failure
from .scoped_evidence import (AMBIGUOUS_RTX3090_BATCH, NATIVE_CLOCK_CONFLICT, VERIFIED_RTX3090_BATCH,
                              TIMING_CLOCK_BINDING_AMBIGUOUS, native_timing_scope, replay_rtx3090_comparison,
                              timing_basis_requests, timing_request_percentiles)
from .task_client import TASK_ID
from .task_store import QUEUE_WAIT_TIMEOUT, REUSABLE_RESULTS, TERMINAL, TaskError, TaskStore
from .trace_documents import (DOCUMENT_CITATIONS_REPAIRED, DOCUMENT_CYCLE_EXPORT_VERIFIED, DOCUMENT_QUERY_REFOCUSED,
                              DOCUMENT_RECOVERY_ORIGIN,
                              profile_documentation, refocused_document_lookups, repair_document_citations,
                              document_version_check, replay_document_version_check, DOCUMENT_VERSION_CHECKED,
                              VERSION_CHECK_ORIGIN, verified_cycle_export)
from .trace_requests import PAIR_MARKERS, PARTIAL_ANSWER, replay_trace_pair, replay_trace_partial, trace_pair
from .trace_timing import LEGACY_UNAVAILABLE, MARKERS as TRACE_TIMING_MARKERS, PARTIAL as TRACE_TIMING_PARTIAL, replay_trace_timing
from .within_protocol_comparison import MARKERS as WITHIN_PROTOCOL_MARKERS, replay_within_protocol_comparison

KINDS = {"official_docs", "experiment", "code", "experiment_report", "review_case"}
COMPOUND_MARKERS = {LEGACY_UNAVAILABLE, *TRACE_TIMING_MARKERS.values()}
ATTEMPT_ERRORS = {
    "model_timeout", "model_unavailable", "model_busy", "model_response_invalid", "model_http_error",
    "model_retry_exhausted",
    "model_transport_error", "model_context_error", "model_integrity_error", "model_response_too_large",
    "unknown_tool", "invalid_arguments", "document_version_conflict", "source_version_missing",
    *TOOL_OPERATIONAL_ERRORS, "duplicate_tool_call", "no_match", "no_runs", "unknown_evidence",
    "unknown_run", "config_conflict", "comparison_direction_conflict", "evidence_unavailable", "cohort_conflict",
    "requested_document_version_conflict", TIMING_CLOCK_BINDING_AMBIGUOUS,
    "requested_cohort_conflict", "cohort_mismatch", "integrity_error",
    "path_outside_root", "model_digest_mismatch", "worker_failed", "store_busy", "store_unavailable", "model_not_installed",
    "task_admission_paused",
    "model_tools_unavailable", "model_version_conflict",
    "claim_verification_failed", "source_coverage_missing", "tool_disallowed", "workflow_model_tool_request",
    "unsupported_protocol_omitted",
    "source_completion_scheduled", "document_window_expanded", DOCUMENT_CITATIONS_REPAIRED, DOCUMENT_QUERY_REFOCUSED,
    DOCUMENT_VERSION_CHECKED, DOCUMENT_CYCLE_EXPORT_VERIFIED, PROFILE_DIAGNOSED, SCHEDULE_CHECKED, WINDOW_CHECKED,
    *BUDGET_RECEIPT_REASONS,
    "joint_candidate_selection", "scoped_candidate_selection",
    "scoped_evidence_unavailable", "cross_protocol_refusal", "explicit_comparison_refusal", "trace_document_refusal",
    "timing_basis_unavailable", "timing_percentile_unavailable", "timing_percentiles_unverified", "trace_partial_answer",
    COMPARISON_GAP, ATTRIBUTION_GAP, METRIC_PARTIAL, NATIVE_CLOCK_CONFLICT, AMBIGUOUS_RTX3090_BATCH, VERIFIED_RTX3090_BATCH,
    *WITHIN_PROTOCOL_MARKERS.values(),
    *COMPOUND_MARKERS, *PAIR_MARKERS.values(), "trace_pair_unverified",
}
OUTCOMES = {
    "answered", PARTIAL_ANSWER, "insufficient_evidence", "cancelled", "source_changed", "no_new_evidence",
    "tool_budget_exhausted", "time_budget_exhausted", "context_budget_exhausted", QUEUE_WAIT_TIMEOUT,
    "claim_verification_failed", "source_coverage_missing", "invalid_final_response",
}


class ReplayError(ValueError):
    pass


def digest(value):
    payload = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("ascii")).hexdigest()


def error_code(value):
    return value if isinstance(value, str) and value in ATTEMPT_ERRORS else "other_failure"


def argument_view(arguments):
    result = {"sha256": digest(arguments)}
    if not isinstance(arguments, dict):
        return result
    known = {}
    for name in ("limit", "warmup"):
        value = arguments.get(name)
        if type(value) is int and 0 <= value <= 1000:
            known[name] = value
    for name, values in (
        ("unit", {"ms"}), ("kind", KINDS), ("mode", {"eager", "graph", "profile", "precision"}),
    ):
        value = arguments.get(name)
        if isinstance(value, str) and value in values:
            known[name] = value
    version = arguments.get("version")
    if isinstance(version, str) and re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,2}", version):
        known["version"] = version
    for name in ("query", "cohort", "case", "shape", "run_id", "baseline_id", "treatment_id", "evidence_id", "file", "symbol"):
        value = arguments.get(name)
        if isinstance(value, str):
            known[name] = {"sha256": digest(value), "bytes": len(value.encode("utf-8", errors="replace"))}
    return {**result, "safe_parameters": known}


def milliseconds(value):
    if type(value) in (float, int) and math.isfinite(value) and 0 <= value < 86400:
        return round(value * 1000, 3)
    return None


def count(value):
    return value if type(value) is int and 0 <= value < 100_000_000 else None


def category(reason, codes):
    if reason in {"answered", PARTIAL_ANSWER, "cancelled"}:
        return reason
    if reason.endswith("_budget_exhausted"):
        return "budget_exhausted"
    if reason == "source_changed":
        return reason
    if reason in {"model_timeout", "tool_timeout", QUEUE_WAIT_TIMEOUT}:
        return "timeout"
    if reason in TOOL_OPERATIONAL_ERRORS:
        return "tool_failure"
    if "tool_timeout" in codes:
        return "timeout"
    if {"document_version_conflict", "source_version_missing"} & codes:
        return "wrong_version"
    if {"invalid_arguments", "unknown_tool", "duplicate_tool_call", "cohort_conflict", "cohort_mismatch",
        "tool_disallowed", "workflow_model_tool_request"} & codes:
        return "tool_misuse"
    if {"no_match", "no_runs", "unknown_evidence"} & codes or reason == "no_new_evidence":
        return "retrieval_miss"
    if reason in {"insufficient_evidence", "source_coverage_missing"}:
        return "insufficient_evidence"
    if reason == "claim_verification_failed":
        return "claim_verification"
    if reason.startswith("model_"):
        return "model_failure"
    return "other_failure"


def verify_answer_links(answer, sources, *, verified_claims, require_references):
    citations = answer.get("citations")
    if not isinstance(citations, list) or any(not isinstance(key, str) or key not in sources for key in citations):
        raise ReplayError("Answer refers to evidence absent from the tool receipts")
    expected = [sources[key] for key in dict.fromkeys(citations)]
    if (require_references or verified_claims or "references" in answer) and answer.get("references") != expected:
        raise ReplayError("Answer references differ from the cited tool sources")
    claims = answer.get("claims", [])
    if not isinstance(claims, list) or (verified_claims and (answer["status"] in {"answered", PARTIAL_ANSWER}) != bool(claims)):
        raise ReplayError("Recorded claims do not match the answer status")
    if claims:
        linked = {}
        for claim in claims:
            links = claim.get("citations") if isinstance(claim, dict) else None
            if not isinstance(links, list) or not links or any(not isinstance(key, str) or key not in sources for key in links):
                raise ReplayError("A recorded claim lacks a citation from its tool receipts")
            linked.update(dict.fromkeys(links))
        if list(linked) != citations:
            raise ReplayError("Answer citations differ from the rendered claims")
    return citations


def verify_budget_receipt(result):
    trace = result["trace"]
    witnesses = [index for index, row in enumerate(trace)
                 if row.get("event") == "answer_check" and row.get("code") in BUDGET_RECEIPT_REASONS]
    if not witnesses:
        return None  # Older traces did not record a budget receipt.
    row = trace[-1]
    reason = result["stop_reason"]
    if witnesses != [len(trace) - 1] or row.get("code") != reason:
        raise ReplayError("The budget receipt does not match the terminal stop reason")
    fields = {key: value for key, value in row.items() if key not in {"event", "code"}}
    if any(type(value) is not int for value in fields.values()):
        raise ReplayError("The budget receipt requires integer counts")
    budget = result.get("budget")
    if not isinstance(budget, dict):
        raise ReplayError("The budget receipt requires a recorded task budget")
    if reason == "context_budget_exhausted":
        if (set(fields) != {"limit", "context_bytes", "message_bytes", "tool_schema_bytes"}
                or type(budget.get("context_bytes")) is not int
                or fields["limit"] != budget.get("context_bytes") or not 4000 <= fields["limit"] <= 28000
                or min(fields["message_bytes"], fields["tool_schema_bytes"]) < 2
                or fields["context_bytes"] != fields["message_bytes"] + fields["tool_schema_bytes"] + 3
                or fields["context_bytes"] <= fields["limit"]):
            raise ReplayError("The context budget receipt differs from the recorded counts or limit")
    else:
        if (set(fields) != {"limit", "used", "required_calls"} or type(budget.get("max_tools")) is not int
                or fields["limit"] != budget.get("max_tools")
                or not 1 <= fields["limit"] <= 8 or fields["used"] != result["tool_calls"]):
            raise ReplayError("The tool budget receipt differs from the recorded attempts or limit")
        paired_preflight = (fields["required_calls"] == 2 and fields["used"] == 0 and fields["limit"] == 1
                            and len(trace) == 1 and result.get("claim_verification") is True
                            and isinstance(result.get("question"), str)
                            and isinstance(result.get("required_sources"), list)
                            and trace_pair(result["question"], result.get("cohort"), result["required_sources"],
                                           2, set(TOOLS)) is not None)
        version_check = window = None
        if (len(trace) == 1 and result.get("claim_verification") is True
                and isinstance(result.get("question"), str) and isinstance(result.get("required_sources"), list)
                and fields["used"] == 0 < fields["limit"] < fields["required_calls"]):
            version_check = document_version_check(result["question"], result.get("document_version"),
                                                   result["required_sources"], set(TOOLS))
            window = profile_window(result["question"], result.get("cohort"), result.get("document_version"),
                                    result["required_sources"], set(TOOLS))
        version_preflight = version_check and len(version_check.versions) == fields["required_calls"]
        window_preflight = window and len(window.calls()) == fields["required_calls"]
        if not (paired_preflight or version_preflight or window_preflight) and (
                fields["required_calls"], fields["used"]) != (1, fields["limit"]):
            raise ReplayError("The tool budget receipt does not justify the blocked call")
    return fields


def replay_trace(trace):
    if not isinstance(trace, list):
        raise ReplayError("Missing the saved agent trace")
    by_source = {}
    sources = {}
    steps = []
    tokens = Counter(input=0, output=0)
    codes = set()
    attempts = Counter()
    for item in trace:
        if not isinstance(item, dict):
            raise ReplayError("Malformed agent trace event")
        kind = item.get("event")
        if kind == "tool":
            try:
                receipt = ToolResult.model_validate_json(json.dumps(item["result"]), strict=True)
            except (KeyError, ValueError):
                raise ReplayError("Invalid saved tool receipt") from None
            candidates, ids = [], []
            for source in receipt.sources:
                evidence_id = by_source.setdefault(source.source_id, f"E{len(by_source) + 1}")
                if evidence_id not in sources:
                    sources[evidence_id] = {"id": evidence_id, **source.model_dump(mode="json")}
                ids.append(evidence_id)
                candidates.append({"id": evidence_id, "source_id_sha256": digest(source.source_id), "kind": source.kind})
            if item.get("reference_ids", []) != ids:
                raise ReplayError("Tool receipt evidence IDs do not match the recorded references")
            code = error_code(receipt.error.code) if receipt.error else None
            if code:
                codes.add(code)
            name = item.get("name")
            steps.append({"step": "tool", "name": name if isinstance(name, str) and name in TOOLS else "unknown_tool",
                          "status": receipt.status, "code": code, "arguments": argument_view(
                              item.get("effective_arguments", item.get("arguments"))),
                          "candidates": candidates, "elapsed_ms": milliseconds(item.get("elapsed_seconds")),
                          "receipt_sha256": digest(receipt.model_dump(mode="json"))})
            attempts["tool"] += 1
        elif kind in {"model", "model_error"}:
            attempt = count(item.get("attempt"))
            attempts["model"] += 1
            attempts["retry"] += int(attempt is not None and attempt > 1)
            prompt = count(item.get("prompt_eval_count"))
            completion = count(item.get("eval_count"))
            if kind == "model":
                tokens["input"] += prompt or 0
                tokens["output"] += completion or 0
            code = error_code(item.get("code")) if kind == "model_error" else None
            if code:
                codes.add(code)
            steps.append({"step": kind, "attempt": attempt, "code": code,
                          "elapsed_ms": milliseconds(item.get("wall_seconds")), "input_tokens": prompt,
                          "output_tokens": completion, "context_bytes": count(item.get("context_bytes"))})
        elif kind == "answer_check":
            code = error_code(item.get("code"))
            codes.add(code)
            steps.append({"step": "answer_check", "code": code})
    metrics = {"input_tokens": tokens["input"], "output_tokens": tokens["output"], "tool_calls": attempts["tool"],
               "model_calls": attempts["model"], "model_retries": attempts["retry"],
               "model_ms": round(sum(step["elapsed_ms"] or 0 for step in steps
                                     if step["step"] in {"model", "model_error"}), 3),
               "tool_ms": round(sum(step["elapsed_ms"] or 0 for step in steps if step["step"] == "tool"), 3)}
    return sources, steps, codes, metrics


def verify_document_refocus(result, sources):
    trace = result["trace"]
    markers = [index for index, row in enumerate(trace)
               if row.get("event") == "answer_check" and row.get("code") == DOCUMENT_QUERY_REFOCUSED]
    if len(markers) != 1 or markers[0] < 2:
        raise ReplayError("Refocused documentation lookup is missing its original declaration")
    position, = markers
    previous = trace[:position]
    model, rejection = previous[-2:]
    if (model["event"] != "model" or rejection.get("code") != "claim_verification_failed"
            or result.get("claim_verification") is not True):
        raise ReplayError("Refocused documentation lookup is missing its original declaration")
    try:
        proposal = ProposedAnswer.model_validate_json(unfence(model["message"]["content"]))
        known = {citation for row in previous if row["event"] == "tool" for citation in row.get("reference_ids", ())}
        evidence = {key: {name: value for name, value in sources[key].items() if name != "id"} for key in known}
        version = result["document_version"]
        verifier = VerifyClaims(evidence, previous, cohort=result["cohort"], docs_version=version)
        _, issues = verifier.review(proposal)
        expected = refocused_document_lookups(result["question"], version, result["required_sources"], proposal, issues, previous)
    except (ClaimError, KeyError, TypeError, ValueError):
        expected = None
    if not expected or issues != rejection.get("issues"):
        raise ReplayError("Refocused documentation lookup differs from the original declaration or its scope")
    for index, lookup in enumerate(expected, position + 1):
        step = trace[index] if index < len(trace) else {}
        if (step.get("name") == "search_docs" and step.get("origin") == DOCUMENT_RECOVERY_ORIGIN
                and step.get("effective_arguments", step.get("arguments")) == lookup):
            continue
        if result["stop_reason"] in {"cancelled", "time_budget_exhausted", "tool_budget_exhausted"}:
            tail = trace[index:]
            if not tail or (len(tail) == 1 and tail[0].get("event") == "answer_check"
                            and tail[0].get("code") == result["stop_reason"]):
                break
        raise ReplayError("Refocused documentation receipt differs from the verified lookup")


def window_outcome(answer, trace):
    """Project only evidence already checked against the joint answer and its tool receipts."""
    coverage = answer.get("window_coverage")
    if coverage is None:
        return {}
    window_citations = []
    document_citations = {}
    for claim in answer["claims"]:
        declared = claim["claim"]
        if declared["kind"] == "trace_window":
            window_citations.extend(claim["citations"])
        elif declared["kind"] == "documentation":
            document_citations[(declared["fact"], declared["version"])] = claim["citations"]
    window = coverage["trace"]
    report = {"window_coverage": {
        "trace": {"attempt": window["trace_index"] + 1, "status": window["status"], "citations": window_citations},
        "documents": [{"fact": item["fact"], "version": item["version"], "attempt": item["trace_index"] + 1,
                       "status": item["status"], "citations": document_citations.get((item["fact"], item["version"]), [])}
                      for item in coverage["documents"]],
    }}
    if retry := answer.get("window_retry"):
        replacement = trace[retry["trace_index"]]
        report["window_retry"] = {
            "tool": replacement["name"], "original_attempt": retry["original_trace_index"] + 1,
            "retry_attempt": retry["trace_index"] + 1, "original_error": retry["original_error"],
            "retry_status": replacement["result"]["status"],
            "retry_error": (replacement["result"].get("error") or {}).get("code"),
        }
    return report


def replay(result, *, require_references=False):
    """Resolve historical runtime receipts without changing the answer-level evaluation contract."""
    if not isinstance(result, dict):
        raise ReplayError("Missing the saved agent trace")
    sources, steps, codes, metrics = replay_trace(result.get("trace"))
    if (count(result.get("tool_calls")) != metrics["tool_calls"]
            or result.get("tokens") != {"input": metrics["input_tokens"], "output": metrics["output_tokens"]}):
        raise ReplayError("Trace counts do not reconcile with the saved summary")
    answer = result.get("answer")
    if answer is None and result.get("stop_reason") == "cancelled":
        answer = {"status": "cancelled", "citations": [], "references": []}
    if not isinstance(answer, dict) or answer.get("status") not in {"answered", PARTIAL_ANSWER, "insufficient_evidence", "cancelled"}:
        raise ReplayError("Invalid recorded answer status")
    citations = verify_answer_links(answer, sources, verified_claims=result.get("claim_verification") is True,
                                    require_references=require_references)
    reason = result.get("stop_reason")
    if not isinstance(reason, str):
        raise ReplayError("Missing stop reason")
    inferred = None
    has_clarification = ("clarification" in answer or any("scope_receipt_version" in step for step in result["trace"]))
    if "inferred_source_scope" in result:
        inferred = inferred_source_scope(result["question"], result["required_sources"])
        if inferred is None or result["inferred_source_scope"] != inferred or result.get("claim_verification") is not True:
            raise ReplayError("Inferred source scope differs from the original question")
        expected = set(inferred["required_sources"])
        conflict = ("requested_cohort_conflict" if result.get("cohort") not in {None, inferred["cohort"]} else
                    "requested_document_version_conflict"
                    if result.get("document_version") not in {None, inferred["document_version"]} else None)
        if conflict and not has_clarification and (reason != "insufficient_evidence" or answer["status"] != "insufficient_evidence"
                         or result["trace"] != [{"event": "answer_check", "code": conflict}] or citations):
            raise ReplayError("An explicitly supplied scope conflict must stop before evidence collection")
        if answer["status"] == "answered" and {sources[citation]["kind"] for citation in citations} != expected:
            raise ReplayError("The answer does not cover the inferred source scope")
        if "trace_document_refusal" in codes:
            plan = profile_documentation(result["question"], inferred["cohort"], inferred["document_version"],
                                         expected, result["budget"]["max_tools"], set(TOOLS))
            if (plan is None or reason != "insufficient_evidence"
                    or plan.refusal(result["trace"]) != {key: value for key, value in answer.items() if key != "references"}):
                raise ReplayError("Inferred documentation refusal differs from its tool receipt")
    budget_receipt = verify_budget_receipt(result)
    if budget_receipt is not None and (answer["status"] != "insufficient_evidence" or citations
                                       or answer.get("claims") or answer.get("refusal_evidence")):
        raise ReplayError("A budget receipt cannot present an evidence verdict")
    if reason in TOOL_OPERATIONAL_ERRORS or "tool_failure" in answer:
        witness = unresolved_tool_failure(result["trace"])
        if (witness is None or reason != witness["code"] or answer.get("tool_failure") != witness
                or type(answer["tool_failure"].get("trace_index")) is not int
                or answer["status"] != "insufficient_evidence" or citations or answer.get("refusal_evidence")):
            raise ReplayError("Tool failure does not match the unresolved tool receipt")
    clarification_kind = None
    if has_clarification:
        clarification = requested_scope_clarification(result["question"], result, inferred)
        if (clarification is None or reason != "insufficient_evidence" or result.get("claim_verification") is not True
                or result["trace"] != [clarification[0]]
                or type(result["trace"][0].get("scope_receipt_version")) is not int
                or clarification[1] != {key: value for key, value in answer.items() if key != "references"}):
            raise ReplayError("The scope clarification differs from the original request")
        clarification_kind = clarification[1]["clarification"]["kind"]
    elif TIMING_CLOCK_BINDING_AMBIGUOUS in codes:
        requested_fields = timing_request_percentiles(result["question"])
        if (not requested_fields or timing_basis_requests(result["question"], requested_fields)
                or result.get("claim_verification") is not True or reason != "insufficient_evidence"
                or answer["status"] != "insufficient_evidence" or citations or answer.get("claims")
                or result["trace"] != [{"event": "answer_check", "code": TIMING_CLOCK_BINDING_AMBIGUOUS}]):
            raise ReplayError("The timing clock clarification does not match the original question")
    capture_diagnosed = PROFILE_DIAGNOSED in codes or "profile_diagnosis" in answer
    if capture_diagnosed:
        try:
            verified_capture = replay_profile_diagnosis(result, sources)
        except (KeyError, TypeError, ValueError, IndexError):
            verified_capture = False
        if not verified_capture:
            raise ReplayError("Profile diagnosis differs from the registered capture or the pinned build source")
    elif (answer["status"] in {"answered", PARTIAL_ANSWER}
          and any(row.get("origin") == PROFILE_DIAGNOSIS_ORIGIN for row in result["trace"])):
        raise ReplayError("The profile diagnosis is missing its verified record")
    schedule_bound = SCHEDULE_CHECKED in codes or "profile_schedule" in answer or (
        (answer["status"] in {"answered", PARTIAL_ANSWER} or bool(answer.get("refusal_evidence")))
        and any(row.get("origin") == SCHEDULE_ORIGIN for row in result["trace"])
    )
    if schedule_bound:
        try:
            verified_schedule = replay_profile_schedule(result, sources)
        except (KeyError, TypeError, ValueError, IndexError):
            verified_schedule = False
        if not verified_schedule:
            raise ReplayError("Profile schedule differs from the request or exact-version source")
    window_bound = WINDOW_CHECKED in codes or "window_coverage" in answer or "window_retry" in answer or (
        (answer["status"] in {"answered", PARTIAL_ANSWER} or bool(answer.get("refusal_evidence")))
        and any(row.get("origin") == WINDOW_ORIGIN for row in result["trace"])
    )
    if window_bound:
        try:
            verified_window = replay_profile_window(result, sources)
        except (KeyError, TypeError, ValueError, IndexError):
            verified_window = False
        if not verified_window:
            raise ReplayError("Profile window differs from the request or the registered audit")
    elif any(row.get("claim", {}).get("kind") == "trace_window" for row in answer.get("claims", ())):
        window_claims = [row for row in answer["claims"] if row["claim"]["kind"] == "trace_window"]
        try:
            declaration = ProposedAnswer(status="answered", claims=[row["claim"] for row in window_claims])
            evidence = {key: {name: value for name, value in row.items() if name != "id"}
                        for key, row in sources.items()}
            verifier = VerifyClaims(evidence, result["trace"], cohort=result["cohort"])
            checked, issues = verifier.review(declaration)
            verified_window = result.get("claim_verification") is True and not issues and checked == window_claims
        except (ClaimError, KeyError, TypeError, ValueError):
            verified_window = False
        if not verified_window:
            raise ReplayError("Trace window claim differs from its registered audit")
    version_coverage = DOCUMENT_VERSION_CHECKED in codes or "document_coverage" in answer
    if version_coverage:
        try:
            verified_versions = replay_document_version_check(result, sources)
        except (KeyError, TypeError, ValueError, IndexError):
            verified_versions = False
        if not verified_versions:
            raise ReplayError("Document version coverage differs from the requested releases or saved receipts")
    elif (any(row.get("origin") == VERSION_CHECK_ORIGIN for row in result["trace"])
          and reason not in {"cancelled", "time_budget_exhausted", *TOOL_OPERATIONAL_ERRORS}):
        raise ReplayError("Document version lookups are missing their terminal coverage")
    proof_code = (answer.get("refusal_evidence") or {}).get("code")
    if DOCUMENT_QUERY_REFOCUSED in codes:
        verify_document_refocus(result, sources)
    if DOCUMENT_CYCLE_EXPORT_VERIFIED in codes:
        trace = result["trace"]
        evidence = {key: {field: value for field, value in row.items() if field != "id"} for key, row in sources.items()}
        verifier = VerifyClaims(evidence, trace[:-1], docs_version=result["document_version"])
        expected = verified_cycle_export(result["question"], result["document_version"], result["required_sources"], verifier)
        actual = {key: value for key, value in answer.items() if key != "references"}
        if (result.get("claim_verification") is not True or reason != "answered" or expected != actual
                or trace[-1] != {"event": "answer_check", "code": DOCUMENT_CYCLE_EXPORT_VERIFIED}):
            raise ReplayError("Kineto export facts differ from the exact-version tool receipts")
    if DOCUMENT_CITATIONS_REPAIRED in codes or "citation_repair" in answer:
        trace = result["trace"]
        markers = [index for index, row in enumerate(trace)
                   if row.get("event") == "answer_check" and row.get("code") == DOCUMENT_CITATIONS_REPAIRED]
        recorded = trace[-1]
        if (markers != [len(trace) - 1] or reason != "answered" or result.get("claim_verification") is not True
                or type(recorded.get("model_trace_index")) is not int):
            raise ReplayError("Documentation citation repair is missing its terminal model declaration")
        evidence = {key: {field: value for field, value in row.items() if field != "id"} for key, row in sources.items()}
        try:
            verifier = VerifyClaims(evidence, trace[:-1], docs_version=result["document_version"])
            expected = repair_document_citations(result["question"], result["document_version"], result["required_sources"],
                                                 trace[:-1], verifier)
        except (KeyError, TypeError, ValueError):
            expected = None
        if expected != (recorded["model_trace_index"], {key: value for key, value in answer.items() if key != "references"}):
            raise ReplayError("Documentation citation repair differs from the model declaration or registered receipts")
    within_protocols = codes.intersection(WITHIN_PROTOCOL_MARKERS.values())
    if within_protocols or proof_code in WITHIN_PROTOCOL_MARKERS.values():
        try:
            verified_within = len(within_protocols) == 1 and replay_within_protocol_comparison(
                result, sources, next(iter(within_protocols)))
        except (KeyError, TypeError, ValueError):
            verified_within = False
        if not verified_within:
            raise ReplayError("Separate protocol outputs differ from their registered comparison receipts")
    device_comparison = codes.intersection({AMBIGUOUS_RTX3090_BATCH, VERIFIED_RTX3090_BATCH})
    if device_comparison or proof_code == AMBIGUOUS_RTX3090_BATCH:
        try:
            verified_device = len(device_comparison) == 1 and replay_rtx3090_comparison(result, sources, next(iter(device_comparison)))
        except (KeyError, ValueError, TypeError):
            verified_device = False
        if not verified_device:
            raise ReplayError("RTX 3090 batch decision differs from the registered roster receipts")
    paired = codes.intersection(PAIR_MARKERS.values())
    if paired or proof_code in PAIR_MARKERS.values():
        try:
            verified_pair = len(paired) == 1 and replay_trace_pair(result, sources, next(iter(paired)))
        except (KeyError, TypeError, ValueError):
            verified_pair = False
        if not verified_pair:
            raise ReplayError("Paired Trace output differs from the requested runs or saved receipts")
    compound = codes & COMPOUND_MARKERS
    if compound or proof_code == TRACE_TIMING_PARTIAL:
        try:
            verified_compound = len(compound) == 1 and replay_trace_timing(result, sources, next(iter(compound)))
        except (KeyError, TypeError, ValueError):
            verified_compound = False
        if not verified_compound:
            raise ReplayError("Combined Trace and timing answer differs from its registered receipts")
    if NATIVE_CLOCK_CONFLICT in codes or proof_code == NATIVE_CLOCK_CONFLICT:
        try:
            scope = native_timing_scope(result["question"], result["cohort"], set(result["required_sources"]), set(TOOLS))
            expected = scope.clock_refusal(result["trace"]) if scope else None
            verified_clock_gap = (expected == {key: value for key, value in answer.items() if key != "references"}
                                  and NATIVE_CLOCK_CONFLICT in codes and reason == "insufficient_evidence")
        except (KeyError, TypeError, ValueError):
            verified_clock_gap = False
        if not verified_clock_gap:
            raise ReplayError("Native timing refusal differs from the requested round or the saved evidence")
    comparison_codes = (ATTRIBUTION_GAP, METRIC_PARTIAL)
    if codes.intersection(comparison_codes) or proof_code in comparison_codes:
        try:
            verified_partial = (proof_code in comparison_codes and codes.intersection(comparison_codes) == {proof_code}
                                and replay_partial_comparison(result, sources))
        except (KeyError, TypeError, ValueError):
            verified_partial = False
        if not verified_partial:
            raise ReplayError("Partial comparison differs from the requested metrics, attribution, or saved receipt")
    elif not (compound or paired or within_protocols or version_coverage or capture_diagnosed or schedule_bound or window_bound) and (
            answer["status"] == PARTIAL_ANSWER or reason == PARTIAL_ANSWER):
        try:
            verified_partial = replay_trace_partial(result, sources)
        except (KeyError, TypeError, ValueError):
            verified_partial = False
        if not verified_partial:
            raise ReplayError("Partial answer differs from the requested fields or the saved Trace receipt")
    if COMPARISON_GAP in codes or proof_code == COMPARISON_GAP:
        try:
            verified_gap = COMPARISON_GAP in codes and replay_comparison_gap(result)
        except (KeyError, TypeError, ValueError):
            verified_gap = False
        if not verified_gap:
            raise ReplayError("Timing refusal differs from the requested metric or the saved comparison receipt")
    outcome = {"status": answer["status"], "stop_reason": reason if reason in OUTCOMES else error_code(reason),
               "failure_category": category(reason, codes), "citations": citations}
    if budget_receipt is not None:
        outcome["budget_receipt"] = budget_receipt
    if clarification_kind is not None:
        outcome["clarification_kind"] = clarification_kind
    if window_bound:
        outcome.update(window_outcome(answer, result["trace"]))
    return {"format": "profiler-agent-replay/1", "origin": "saved_tool_receipts", "outcome": outcome,
            "metrics": {"duration_ms": milliseconds(result.get("elapsed_seconds")), **metrics}, "steps": steps}


def replay_task(task):
    """Project a terminal task separately from its runtime answer and disclose the trace scope."""
    if not isinstance(task, dict) or not isinstance(task.get("task_id"), str) or not TASK_ID.fullmatch(task["task_id"]):
        raise ReplayError("The saved task identifier is invalid")
    status = task.get("status")
    result = task.get("result")
    if not isinstance(status, str) or status not in TERMINAL or not isinstance(result, dict):
        raise ReplayError("A public task replay requires a terminal task")
    reason = result.get("stop_reason")
    if not isinstance(reason, str) or not reason:
        raise ReplayError("Missing stop reason")
    answer = result.get("answer")
    answer_status = answer.get("status") if isinstance(answer, dict) else None
    if "tokens" in result or "question" in result:
        scope = "runtime"
        report = replay(result)
        witnessed_budget = "budget_receipt" in report["outcome"]
        failure = (witnessed_budget or reason.startswith("model_") or reason in TOOL_OPERATIONAL_ERRORS
                   or (status == "failed" and reason == "time_budget_exhausted"))
        expected = "cancelled" if reason == "cancelled" else "failed" if failure else answer_status
        if status != expected or (status == "failed" and answer_status not in {None, "insufficient_evidence"}):
            raise ReplayError("The saved task status differs from its runtime outcome")
    else:
        if ("answer" not in result or answer is not None or status in REUSABLE_RESULTS
                or (status == "cancelled") != (reason == "cancelled")):
            raise ReplayError("The saved task status differs from its scheduler outcome")
        codes, steps, metrics = set(), [], None
        if "trace" not in result:
            scope = "unavailable"
            if set(result) != {"stop_reason", "answer"} or reason not in {QUEUE_WAIT_TIMEOUT, "source_changed", "cancelled"}:
                raise ReplayError("The scheduler result is missing its execution receipt")
        else:
            scope = "checkpoint"
            if (set(result) - {"answer", "stop_reason", "trace", "tool_calls", "retryable", "last_model_error"}
                    or result.get("retryable") is not False
                    or (reason not in {"time_budget_exhausted", "cancelled"} and not reason.startswith("model_"))):
                raise ReplayError("The retry checkpoint has an invalid terminal result")
            _, steps, codes, counts = replay_trace(result["trace"])
            if count(result.get("tool_calls")) != counts["tool_calls"]:
                raise ReplayError("Trace counts do not reconcile with the saved checkpoint")
            metrics = {"duration_ms": None, **counts}
        report = {"format": "profiler-agent-replay/1", "origin": "saved_task_receipt", "steps": steps,
                  "metrics": metrics, "outcome": {"citations": [], "stop_reason": reason if reason in OUTCOMES
                                                 else error_code(reason), "failure_category": category(reason, codes)}}
    report["outcome"].update(status=status, answer_status=answer_status)
    return {**report, "task_id": task["task_id"], "trace_scope": scope}


def replay_receipt(raw):
    receipt = json.loads(raw)
    if isinstance(receipt, dict):
        from .task_evidence import FAILURE_FORMAT, FORMAT, verify_bytes

        if receipt.get("format") in (FORMAT, FAILURE_FORMAT):
            try:
                payload, summary = verify_bytes(raw)
            except (ValueError, KeyError, AttributeError, TypeError, OverflowError):
                raise ReplayError("The saved portable task failed terminal evidence verification") from None
            report = replay_task(payload["task"])
            if "window_execution" in summary:
                report["outcome"]["window_execution"] = summary["window_execution"]
            return {**report, "terminal_events_verified": True}
        if "task" in receipt:
            return replay_task(receipt["task"])
        if "task_id" in receipt and "result" in receipt:
            return replay_task(receipt)
    return replay(receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--receipt", type=Path, help="Saved runtime JSON, terminal task JSON or portable task evidence")
    source.add_argument("--store", type=Path, help="Private task database")
    parser.add_argument("--task-id")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.store) != bool(args.task_id):
        parser.error("--store and --task-id must be used together")
    try:
        if args.store:
            task = TaskStore(args.store).status(os.environ.get("PROFILER_SESSION_TOKEN"), args.task_id)
            output = replay_task(task)
        else:
            output = replay_receipt(args.receipt.read_bytes())
    except TaskError as exc:
        parser.exit(2, f"{exc.code}\n")
    except (OSError, ValueError, KeyError, AttributeError, TypeError, OverflowError) as exc:
        message = str(exc) if isinstance(exc, ReplayError) else "Unable to read the saved agent receipt"
        parser.exit(2, message + "\n")
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
