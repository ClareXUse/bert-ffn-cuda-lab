import unittest
from unittest.mock import Mock, patch

from agent.eval_freeze import Case, Label
from agent.reviewer_preflight import audit_private, refusal_witness
from agent.runtime_tools import failure


class ReviewerPreflightTests(unittest.TestCase):
    def test_value_scope_and_reference_errors_do_not_print_label_content(self):
        run_id = "3090-windows-20261201-01/012-encoder-b1-s128-fp32-eager-w10-p0"
        case = Case(id="private",question="Private question",required_sources=["experiment"],cohort=run_id.split("/")[0],
                    leakage_groups=["template:private","experiment:private"])
        label = Label(id=case.id,outcome="answered",source_ids=[f"{run_id}/missing.csv"],
                      native_timings=[{"run_id":run_id,"basis":"gpu_event","percentile":"p95","unit":"ms",
                                       "round":0,"value":99.9}],reviewer_checks=["Private label"])
        catalog = Mock()
        catalog.list_runs.return_value = []
        catalog.get_run_config.return_value = {"native_timing":[{"round":0,"gpu_p95_ms":5.321}]}
        with patch("agent.reviewer_preflight.source_registry",return_value={}):
            actual = audit_private(catalog,None,[case],{case.id:label})
        self.assertEqual(actual,[{"case_id":"private","issues":["native_timing_mismatch","numeric_proof_not_labeled",
                                                                "required_source_not_labeled","unavailable_reference"]}])
        self.assertEqual(label.native_timings[0].value,99.9)

    def test_refusal_witness_matches_error_and_bound_arguments(self):
        case = Case(id="private",question="Profiler scope",leakage_groups=["template:private","experiment:private"],cohort="valid")
        label = Label(id=case.id,outcome="insufficient_evidence",reviewer_checks=["Confirm the exact bound tool reply."],
                      refusal_receipts=[{"tool":"summarize_trace","error":"evidence_unavailable",
                                         "arguments":{"run_id":["different/run","valid/run"]}}])
        with patch("agent.reviewer_preflight.dispatch",return_value=failure("evidence_unavailable","No capture")) as tool:
            self.assertTrue(refusal_witness(None,None,case,label.refusal_receipts[0]))
            tool.assert_called_once_with(None,None,"summarize_trace",{"run_id":"valid/run"})
        with patch("agent.reviewer_preflight.dispatch",return_value=failure("unknown_run","Missing run")):
            self.assertFalse(refusal_witness(None,None,case,label.refusal_receipts[0]))
