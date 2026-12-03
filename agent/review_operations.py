"""Verify service readiness and model-recovery receipts from a sealed review."""

from collections import Counter
import math

from .eval_freeze import hash_bytes
from .evaluation_snapshot import encode
from .frozen_receipts import tool_rows
from .model_retry_probe import QUESTION, RUN
from .observability import replay
from .readiness_probe import MODEL_ROUTES
from .release_evaluation import audit_answer
from .task_store import MODEL_RETRY_DELAYS


STORAGE = ("evidence_index", "corpus_index", "task_store")


def verify_stream_admission(report, comparison, service_sha256):
    ok = (200, None, None)
    session_full = (429, "session_stream_full", "1")
    global_full = (503, "stream_full", "1")
    offers = {owner: Counter(map(tuple, rows)) for owner, rows in report["offers"].items()}
    expected = {"A": Counter({ok: 4, session_full: 12}), "E": Counter({global_full: 8})}
    expected.update({owner: Counter({ok: 4}) for owner in "BCD"})
    comparison_digest = hash_bytes(encode(comparison))
    if (report["mode"] != "session-limit" or report["session_limit"] != 4 or offers != expected
        or report["counts"] != {"first_session": 4, "peers": [4, 4, 4], "rejected_at_global_limit": 8}
        or (report["saturation_code"], report["saturation_retry_after"]) != global_full[1:]
        or report["http_while_saturated"] != {"health": 200, "ready": 200, "foreign": 404}
        or report["comparison_hashes"] != [comparison_digest, comparison_digest]
        or report["comparison_sha256"] != comparison_digest or report["service_sha256"] != service_sha256):
        raise ValueError("Event stream admission differs from the recorded workload or comparison")

    recovery = report["recovery"]
    attempts = [tuple(row) for row in recovery["attempts"]]
    if not attempts or attempts[-1] != ok or any(row != global_full for row in attempts[:-1]):
        raise ValueError("Event stream reconnect responses do not show release of a global slot")
    failures = {"session_stream_full": 12, "stream_full": 8 + len(attempts) - 1}
    events = [recovery["cursor"], *recovery["live"]]
    ids = [event["id"] for event in events]
    kinds = [event["kind"] for event in events]
    elapsed = report["disconnect_recovery_ms"]
    if (kinds != ["created", "cancel_requested", "cancelled"] or report["replay"] != kinds[1:]
        or any(type(event_id) is not int or event_id <= 0 for event_id in ids) or ids != sorted(set(ids))
        or recovery["live"] != recovery["replay"] or report["admission_rejections"] != failures
        or report["stream_failure_spans"] != (failures | {"not_found": 1})
        or type(elapsed) not in {int, float} or not math.isfinite(elapsed) or not 0 <= elapsed <= 3000):
        raise ValueError("Event stream cursor replay or rejection telemetry does not reconcile")
    return {"stream_offers": sum(sum(rows.values()) for rows in offers.values()), "stream_replayed_events": len(ids) - 1}


def verify_readiness(report, comparison):
    if (any(report[key] is not False for key in ("baseline", "actual_model_metadata", "model_generation"))
        or report["comparison_receipt_sha256"] != hash_bytes(encode(comparison))):
        raise ValueError("Readiness probe did not use the registered comparison with the model fixture")
    rows = report["readiness"]
    offline = rows["model_down"]["body"]["checks"]["model"]["code"]
    if offline not in {"model_unavailable", "model_timeout"}:
        raise ValueError("The disconnected model probe did not report a transport failure")
    probes = {
        "evidence_model_down": (False, None, None),
        "model_down": (True, "model", offline),
        "empty": (True, "model", "model_not_installed"),
        "mismatch": (True, "model", "model_version_conflict"),
        "busy": (True, "model", "model_busy"),
        "timeout": (True, "model", "model_timeout"),
        "missing_corpus": (False, "corpus_index", "file_missing"),
        "unreadable_corpus": (False, "corpus_index", "sqlite_unreadable"),
        "restored_corpus": (False, None, None),
        "missing_evidence": (False, "evidence_index", "file_missing"),
        "restored_evidence": (False, None, None),
    }

    def body(model, dependency=None, code=None):
        components = (*STORAGE, "model") if model else STORAGE
        checks = {key: {"status": "ready"} for key in components}
        if dependency:
            checks[dependency] = {"status": "unavailable", "code": code}
        return {"status": "unavailable" if dependency else "ready", "checks": checks}

    if set(rows) != set(probes) | {"burst"}:
        raise ValueError("Readiness receipts are missing or unexpected")
    for key, expected in probes.items():
        row = rows[key]
        elapsed = row["elapsed_ms"]
        if (row["http_status"] != (503 if expected[1] else 200) or row["body"] != body(*expected)
            or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0
            or (key == "timeout" and elapsed >= 3000)):
            raise ValueError(f"Readiness receipt differs from the expected response for {key}")
    burst = rows["burst"]
    if (burst != {"responses": 8, "response_statuses": [200] * 8, "body": body(True),
                  "upstream_metadata_requests": MODEL_ROUTES}
        or report["readiness_failure_codes_by_route"] != {
            "/ready": {"dependency_unavailable": 3, "forbidden_origin": 1},
            "/ready/model": {"dependency_unavailable": 5},
        }):
        raise ValueError("Readiness burst responses or telemetry do not reconcile")
    return len(probes) + len(burst["response_statuses"])


def verify_events(row, last_kind):
    events = row["events"]
    ids = [event["id"] for event in events]
    if (not events or any(type(event_id) is not int or event_id <= 0 for event_id in ids)
        or ids != sorted(set(ids)) or events[0]["kind"] != "created" or events[-1]["kind"] != last_kind
        or row["cursor"] != ids[-1] or sum(event["kind"] == "dispatch_requested" for event in events) != 1):
        raise ValueError("Recovery SSE events do not reconstruct one task dispatch")
    return events


def verify_schedule(events):
    scheduled = [event for event in events if event["kind"] == "model_retry_scheduled"]
    if len(scheduled) > len(MODEL_RETRY_DELAYS):
        raise ValueError("The retry schedule exceeds the attempt limit")
    deadlines = []
    for index, event in enumerate(scheduled):
        detail = event["detail"]
        deadline, not_before = detail["deadline"], detail["not_before"]
        resumed = next((row for row in events if row["kind"] == "resumed" and row["id"] > event["id"]), None)
        if (detail["attempt"] != index + 1 or detail["code"] != "model_not_installed"
            or not all(type(value) in (int, float) and math.isfinite(value) for value in (deadline, not_before))
            or not -0.2 <= not_before - event["at"] <= MODEL_RETRY_DELAYS[index] + .2 or not_before > deadline
            or (resumed and not not_before - .05 <= resumed["at"] <= deadline + .05)):
            raise ValueError("Model retry attempts, cause or backoff do not match the SSE evidence")
        deadlines.append(deadline)
    if deadlines and max(deadlines) - min(deadlines) > .05:
        raise ValueError("The wall-clock deadline changed across model retries")
    return [event["detail"] for event in scheduled]


def verify_recovery(report, trace_sha256):
    if report["baseline"] is not False or report["model_fixture"] is not True or report["required_manual_resume"] is not False:
        raise ValueError("The release requires recovery with the isolated model fixture")
    first, resumed = report["first_deferral"], report["recovered"]
    complete = {**resumed, "events": [*first["events"], *resumed["events"]]}
    events = verify_events(complete, "finished")
    first_result, result = first["result"], resumed["result"]
    verify_events(first, "model_retry_scheduled")
    initial_schedule = verify_schedule(events)
    cached = [event["detail"]["cached_tool_attempts"] for event in events if event["kind"] == "resumed"]
    if (len(initial_schedule) != 1 or first["status"] != "queued" or first_result["stop_reason"] != "model_not_installed"
        or first_result["retryable"] is not True
        or first_result["automatic_retry"] != {key: value for key, value in initial_schedule[0].items() if key != "code"}
        or cached != [1] or resumed["status"] != "answered" or result["stop_reason"] != "answered"
        or events[-1]["detail"] != {"status": "answered", "reason": "answered"}
        or result["question"] != QUESTION or first_result["trace"] != [event for event in result["trace"] if event["event"] == "tool"]
        or replay(result, require_references=True)["metrics"]["model_calls"] != 1):
        raise ValueError("The automatically resumed task does not reconcile with its saved checkpoint")
    audit_answer(result)

    controls = report["controls"]
    expected = {"exhausted": ("failed", "model_retry_exhausted"), "deadline": ("failed", "time_budget_exhausted"),
                "cancelled": ("cancelled", "cancelled"), "evidence": ("insufficient_evidence", "insufficient_evidence"),
                "wrong_digest": ("queued", "model_version_conflict"), "failed_generation": ("failed", "model_http_error")}
    if set(controls) != set(expected) | {"scheduled_attempts", "evidence_completed_before_retry"}:
        raise ValueError("Recovery controls are missing or unexpected")
    schedules = {}
    for name, (status, reason) in expected.items():
        row = controls[name]
        final_kind = "worker_error" if status == "queued" else "finished"
        history = verify_events(row, final_kind)
        detail = {"code": reason} if status == "queued" else {"status": status, "reason": reason}
        model_routes = [event for event in row["result"]["trace"] if event["event"] in {"model", "model_error"}]
        resumes = sum(event["kind"] == "resumed" for event in history)
        if (row["status"] != status or row["result"]["stop_reason"] != reason
            or history[-1]["detail"] != detail or len(model_routes) != int(name == "failed_generation")
            or (name != "deadline" and resumes != (3 if name == "exhausted" else 0))
            or (model_routes and (model_routes[0]["event"], model_routes[0].get("code")) != ("model_error", reason))):
            raise ValueError(f"Recovery control differs from its terminal contract for {name}")
        schedules[name] = verify_schedule(history)

    for task in (resumed, *[controls[name] for name in expected]):
        result = task["result"]
        rows = tool_rows(result)
        if (result["tool_calls"] != 1 or len(rows) != 1 or rows[0][:2] != ("summarize_trace", {"run_id": RUN})
            or hash_bytes(encode(rows[0][2])) != trace_sha256
            or sum(event["kind"] == "tool" for event in
                   (complete["events"] if task is resumed else task["events"])) != 1):
            raise ValueError("A recovery task lacks its one registered Trace receipt")

    exhausted = controls["exhausted"]["events"]
    last_retry = max(event["id"] for event in exhausted if event["kind"] == "model_retry_scheduled")
    last_resume = max(event["id"] for event in exhausted if event["kind"] == "resumed")
    evidence = controls["evidence"]
    proof = evidence["result"]["answer"]["refusal_evidence"]
    health = report["health"]
    if (schedules["exhausted"] != controls["scheduled_attempts"] or len(schedules["exhausted"]) != 3
        or len(schedules["cancelled"]) != 1 or not schedules["deadline"]
        or [row["kind"] for row in controls["cancelled"]["events"][-2:]] != ["cancel_requested", "finished"]
        or controls["deadline"]["events"][-1]["at"] < schedules["deadline"][0]["deadline"] - .1
        or any(schedules[name] for name in ("evidence", "wrong_digest", "failed_generation"))
        or not controls["evidence_completed_before_retry"] or not last_retry < evidence["cursor"] < last_resume
        or proof.get("missing_metrics") != ["sm_occupancy"] or proof.get("run_id") != RUN
        or health["automatic_model_retries_scheduled"] != 1 + sum(map(len, schedules.values()))
        or health["automatic_model_retries_waiting"] != 0 or health["queue_depth_all_tasks"] != 0):
        raise ValueError("Recovery limits or evidence dispatch cannot be replayed")
    return len(expected) + 1
