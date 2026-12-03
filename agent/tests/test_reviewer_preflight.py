import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from agent.eval_freeze import Case, Label
from agent.reviewer_preflight import audit_private, comparison_label_issues, refusal_witness
from agent.runtime_tools import ToolResult, failure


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

    def test_comparison_intake_checks_gaps_scope_and_decision_from_the_same_receipt(self):
        root = Path(__file__).resolve().parents[1]
        case_id = "mixed-comparison-legacy-wall-partial"
        case_row = next(row for row in json.loads((root / "eval/mixed-comparison-questions.json").read_bytes())
                        if row["id"] == case_id)
        label_row = next(row for row in json.loads((root / "eval/mixed-comparison-labels.json").read_bytes())
                         if row["id"] == case_id)
        case = Case.model_validate(case_row)
        label = Label.model_validate(label_row)
        with ZipFile(root / "p67-evidence/windows-receipts.zip") as archive:
            saved = json.loads(archive.read("offline.json"))["cases"]["legacy-wall-partial"]["result"]
        comparison = next(event for event in saved["trace"] if event.get("name") == "compare_runs")
        receipt = ToolResult.model_validate(comparison["result"])
        with patch("agent.reviewer_preflight.dispatch", return_value=receipt) as tool:
            self.assertEqual(comparison_label_issues(None, case, label), set())
            tool.assert_called_once_with(None, None, "compare_runs", comparison["effective_arguments"])
            for update, expected in (
                ({"comparison_metric_gaps": []}, "comparison_metric_gap_mismatch"),
                ({"attribution_gap": ["host_submission"]}, "comparison_attribution_mismatch"),
                ({"facts": ["cuda_graph_launch"]}, "comparison_fact_scope_mismatch"),
                ({"numbers": label.numbers[:-1]}, "comparison_numeric_scope_mismatch"),
                ({"outcome": "answered", "comparison_metric_gaps": [], "attribution_gap": []},
                 "comparison_outcome_mismatch"),
            ):
                with self.subTest(update=update):
                    wrong = label.model_copy(update=update)
                    self.assertEqual(comparison_label_issues(None, case, wrong), {expected})
