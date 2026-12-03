import unittest

from agent.claim_verification import CONTROLLED
from agent.eval_freeze import Label, hash_bytes
from agent.evaluation_snapshot import encode
from agent.numeric_evidence_audit import NumericEvidenceAudit


class NumericEvidenceAuditTests(unittest.TestCase):
    def test_late_conflicting_measurement_and_wrong_clock_do_not_hide_a_target_failure(self):
        metric = {"field": "relative_p95_change_percent", "cohort": CONTROLLED, "case": "encoder-b1-s128-fp16",
                  "warmup": 100, "basis": "gpu_event", "unit": "%", "value": "-10.000000",
                  "denominator_ms": "2.000000"}
        wall = {**metric, "basis": "synchronized_wall"}
        label = Label(id="timing", outcome="answered", source_ids=["example"],
                      reviewer_checks=["fixture"], numbers=[metric, wall])
        display = {key: value for key, value in metric.items() if key != "value"}
        first = {**display, "display": "-10.0", "kind": "measurement", "receipt": "T1"}
        second = {**display, "display": "-40.0", "denominator_ms": "9.0", "unit": "ms"}
        checks = [
            {"check_status": "deterministic_checks_passed", "claim": first},
            {"check_status": "deterministic_checks_passed", "claim": {"kind": "timing_summary", "receipt": "T2"},
             "measurements": [second]},
        ]
        trace = [{"event": "tool", "name": "compare_runs", "receipt": receipt,
                  "result": {"status": "ok", "sources": [{"source_id": receipt, "sha256": "0" * 64}],
                             "data": {}}} for receipt in ("T1", "T2")]
        failures = []
        audit = NumericEvidenceAudit(failures=failures)
        audit.record("timing", "candidate", label, {"trace": trace, "answer": {"claims": checks}})
        self.assertEqual(audit.summary()["candidate"]["comparison"],
                         {"targets": 2, "correct": 0, "missing": 1, "mismatch": 1,
                          "wrong_value": 1, "wrong_unit": 1, "wrong_denominator": 1})
        conflict, missing = failures
        self.assertEqual(conflict["observations"][1]["failed_checks"], ["value", "unit", "denominator"])
        self.assertEqual(conflict["tool_receipts"][1]["sha256"], hash_bytes(encode(trace[1]["result"])))
        self.assertEqual(missing["scope"]["basis"], "synchronized_wall")
        self.assertEqual(missing["observations"], [])

    def test_trace_run_and_native_round_are_part_of_the_target(self):
        trace = {"run_id": "record/a", "field": "kernel_events", "unit": "count", "value": 9}
        native = {"run_id": "3090-windows-20261201-01/example", "basis": "gpu_event", "percentile": "p95",
                  "round": 1, "unit": "ms", "value": 1.25}
        label = Label(id="scopes", outcome="answered", source_ids=["example"], reviewer_checks=["fixture"],
                      trace_numbers=[trace], native_timings=[native])
        claims = [
            {"check_status": "deterministic_checks_passed",
             "claim": {"kind": "trace_summary", "receipt": "T1", "run_id": "record/other"},
             "trace_metrics": [{"field": "kernel_events", "unit": "count", "value": 9}]},
            {"check_status": "deterministic_checks_passed",
             "claim": {"kind": "native_timing", "receipt": "T2", "run_id": native["run_id"]},
             "native_metrics": [{key: val for key, val in native.items() if key != "run_id"} | {"round": 0}]},
        ]
        audit = NumericEvidenceAudit()
        audit.record(label.id, "candidate", label, {"trace": [], "answer": {"claims": claims}})
        self.assertEqual(audit.summary()["candidate"]["trace"]["missing"], 1)
        self.assertEqual(audit.summary()["candidate"]["native"]["missing"], 1)
