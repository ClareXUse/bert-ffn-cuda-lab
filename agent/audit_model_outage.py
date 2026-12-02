"""Verify saved outage and recovery observations from separate loopback services."""

import argparse
import json
from pathlib import Path

from .assemble_development import write_json
from .model_outage_probe import RUN, trace_lookups


def tool_events(observation):
    return [row for row in observation["result"]["trace"] if row["event"] == "tool"]


def assert_recovered(trial):
    recovered = trial["recovered_model_task"]
    result = recovered["result"]
    answer = result["answer"]
    if (recovered["status"] != "answered" or answer["status"] != "answered"
        or answer["claims"][0]["claim"].get("run_id") != RUN
        or not any(row["event"] == "model" for row in result["trace"])
        or answer["claims"][0]["trace_metrics"][0] != {"field": "kernel_events", "unit": "count", "value": 639}
        or trial["cross_session_statuses"] != [404, 404]):
        raise ValueError("The loopback trial did not recover the expected authenticated result")
    return recovered


def verify(baseline, candidates):
    original = assert_recovered(baseline)
    before = baseline["offline_missing_measurement"]
    original_deferred = baseline["offline_model_deferred"]
    if (not baseline["baseline"] or before["status"] != "queued" or before["result"] is not None
        or original_deferred["status"] != "queued" or original_deferred["result"] is not None
        or trace_lookups(before) or trace_lookups(original_deferred) or len(trace_lookups(original)) != 1):
        raise ValueError("The baseline did not reproduce the initial model guard")

    for trial in candidates:
        offline = trial["offline_missing_measurement"]
        deferred = trial["offline_model_deferred"]
        recovered = assert_recovered(trial)
        cached = trial["offline_cached_refusal"]
        recheck = trial["offline_model_result_recheck"]
        trace = offline["result"]["trace"]
        proof = offline["result"]["answer"]["refusal_evidence"]
        if (trial["baseline"] or offline["status"] != "insufficient_evidence"
            or any(row["event"] in {"model", "model_error"} for row in trace)
            or proof["run_id"] != RUN or proof["missing_metrics"] != ["sm_occupancy"]
            or proof["original_trace_sha256"] != recovered["result"]["answer"]["claims"][0]["original_trace_sha256"]
            or len(trace_lookups(offline)) != 1 or len(trace_lookups(deferred)) != 1 or trace_lookups(recovered)
            or tool_events(deferred) != tool_events(recovered)
            or not any(evt["kind"] == "resumed" and evt["detail"]["cached_tool_attempts"] == 1
                       for evt in recovered["events"])):
            raise ValueError("The candidate did not preserve the original receipt across recovery")
        if (deferred["status"] != "queued" or deferred["result"]["stop_reason"] != "model_unavailable"
            or deferred["result"]["retryable"] is not True or deferred["result"]["answer"] is not None
            or cached["result"] != offline["result"] or trace_lookups(cached)
            or not any(evt["kind"] == "terminal_result_reused" for evt in cached["events"])
            or recheck["status"] != "answered"
            or not any(evt["kind"] == "worker_error" and evt["detail"]["code"] == "model_unavailable"
                       for evt in recheck["events"])):
            raise ValueError("The candidate did not distinguish deferred, cached and model-bound results")
    n = len(candidates)
    return {
        "baseline_trials": 1, "candidate_trials": n,
        "baseline_offline_evidence_results": 0, "candidate_offline_evidence_results": n,
        "candidate_model_deferrals_with_receipt": n, "candidate_recovered_after_restart": n,
        "candidate_trace_requeries_during_recovery": 0,
        "candidate_cached_refusals_verified_offline": n, "candidate_model_rechecks_rejected_offline": n,
        "cross_session_404": 2 * (1 + n),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_bytes())
    candidates = [json.loads(path.read_bytes()) for path in args.candidate]
    write_json(args.output, verify(baseline, candidates))


if __name__ == "__main__":
    main()
