"""Replay curated HTTP task exports against evidence already checked inside the review ZIP."""

from collections import Counter

from .audit_evidence_rebuild import EAGER, GRAPH
from .eval_freeze import hash_bytes
from .evaluation_snapshot import encode
from .model_outage_probe import RUN
from .model_retry_probe import QUESTION
from .runtime import Budget
from .task_evidence import verify_bytes
from .task_store import TaskSpec


TRACE = f"For trace {RUN}, report the recorded kernel event count"
TIMING = f"Compare baseline {EAGER} and treatment {GRAPH} using"
ANSWER_SCENARIOS = {
    "answered": f"{TRACE}. {TIMING} GPU Event P95.",
    "partial_answer": f"{TRACE}. {TIMING} E2E P99.9.",
    "insufficient_evidence": f"For trace {RUN}, report measured SM occupancy. {TIMING} E2E P99.9.",
}
# Status, terminal cause, scheduled retries, resumed retries, and trace availability.
FAILURE_SCENARIOS = {
    "cancel_before_start": ("cancelled", "cancelled", 0, 0, False),
    "cancel_during_retry": ("cancelled", "cancelled", 1, 0, True),
    "model_http_failure": ("failed", "model_http_error", 0, 0, True),
    "retry_exhausted": ("failed", "model_retry_exhausted", 3, 3, True),
    "retry_reproduced": ("failed", "model_retry_exhausted", 3, 3, True),
}
DIRECTORY = "portable-tasks"
FILES = frozenset(f"{DIRECTORY}/{name}.json" for name in (*ANSWER_SCENARIOS, *FAILURE_SCENARIOS))


def verify_task_exports(files, *, trace_sha256, comparison):
    tool_sources = {
        "summarize_trace": ({"run_id": RUN}, trace_sha256),
        "compare_runs": ({"baseline_id": EAGER, "treatment_id": GRAPH, "unit": "ms"}, hash_bytes(encode(comparison))),
    }
    failure_spec = TaskSpec(question=QUESTION, required_sources=["experiment"], budget=Budget(model_retries=0))
    outcomes, task_ids = Counter(), set()
    events = tools = 0
    for name in (*ANSWER_SCENARIOS, *FAILURE_SCENARIOS):
        payload, summary = verify_bytes(files[f"{DIRECTORY}/{name}.json"])
        task = payload["task"]
        if (summary["task_id"] in task_ids
                or set(task) != {"task_id", "status", "cancel_requested", "elapsed_seconds", "result"}):
            raise ValueError(f"Unexpected or reused public task identity: {name}")
        task_ids.add(summary["task_id"])
        result = task["result"]
        if name in ANSWER_SCENARIOS:
            spec = TaskSpec(question=ANSWER_SCENARIOS[name])
            expected_tools = {"summarize_trace", "compare_runs"}
            if summary["status"] != name or result["stop_reason"] != name:
                raise ValueError(f"Portable answer differs from its public scenario: {name}")
        else:
            spec = failure_spec
            status, reason, scheduled, resumed, has_trace = FAILURE_SCENARIOS[name]
            expected_tools = {"summarize_trace"} if has_trace else set()
            model_errors = ["model_http_error"] if name == "model_http_failure" else []
            if (summary["status"], summary["stop_reason"], summary["model_retry_causes"],
                summary["resumed_retries"], summary["trace_available"], summary["model_errors"]) != (
                    status, reason, ["model_not_installed"] * scheduled, resumed, has_trace, model_errors):
                raise ValueError(f"Portable failure differs from its public scenario: {name}")
        if payload["spec"] != spec.model_dump(mode="json"):
            raise ValueError(f"Portable task specification differs from the public scenario: {name}")
        for step in result.get("trace", ()):
            if step["event"] not in {"tool", "answer_check", "model_error"}:
                raise ValueError(f"Unexpected model generation in public task: {name}")
            if step["event"] != "tool":
                continue
            tool = step["name"]
            measured = (step.get("effective_arguments", step["arguments"]), hash_bytes(encode(step["result"])))
            if tool not in expected_tools or measured != tool_sources[tool]:
                raise ValueError(f"Portable tool receipt differs from checked release evidence: {name} ({tool})")
            expected_tools.remove(tool)
            tools += 1
        if expected_tools:
            raise ValueError(f"Missing checked tool receipts for public task: {name}")
        events += summary["events"]
        outcomes[summary["status"]] += 1
    return {"tasks": len(task_ids), "events": events, "tool_receipts": tools, "outcomes": dict(outcomes)}
