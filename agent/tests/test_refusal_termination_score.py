from unittest import TestCase

from agent.eval_freeze import Label
from agent.evaluate_answers import REFUSAL_TERMINAL_VERSION, score, summarize


class RefusalTerminationTests(TestCase):
    def setUp(self):
        self.label = Label(id="refusal", outcome="insufficient_evidence", reviewer_checks=["Check the evidence gap."])
        self.result = {"answer": {"status": "insufficient_evidence", "citations": [], "references": [], "claims": []},
                       "trace": [], "tool_calls": 0, "tokens": {"input": 0, "output": 0}, "elapsed_seconds": 1.0}

    def test_failed_terminal_does_not_pass_as_a_refusal_in_current_version(self):
        for reason in ("invalid_final_response", "model_timeout", "time_budget_exhausted", "tool_budget_exhausted",
                       "cancelled", "source_changed", "claim_verification_failed", "no_new_evidence"):
            with self.subTest(reason=reason):
                result = self.result | {"stop_reason": reason}
                old = score(self.label, result, evaluator_version=REFUSAL_TERMINAL_VERSION - 1)
                new = score(self.label, result, evaluator_version=REFUSAL_TERMINAL_VERSION)
                self.assertTrue(old["deterministic_gate"])
                self.assertFalse(new["deterministic_gate"])
                self.assertFalse(new["answer_or_refusal"])
                self.assertTrue(new["refusal_status_match"])
                self.assertEqual(new["refusal_blocking_terminal"], reason)

    def test_summary_preserves_denominators_and_only_counts_failed_terminals_with_refusal_status(self):
        expected = self.result | {"stop_reason": "insufficient_evidence"}
        failed = self.result | {"stop_reason": "invalid_final_response"}
        missed = self.result | {"stop_reason": "cancelled", "answer": self.result["answer"] | {"status": "cancelled"}}
        rows = [score(self.label, row, evaluator_version=REFUSAL_TERMINAL_VERSION) for row in (expected, failed, missed)]
        self.assertIsNone(rows[0]["refusal_blocking_terminal"])
        self.assertIsNone(rows[-1]["refusal_blocking_terminal"])
        summary = summarize(rows)
        self.assertEqual(summary["expected_refusal"], {"passed": 1, "total": 3})
        self.assertEqual(summary["expected_refusal_status_only"], {"passed": 2, "total": 3})
        self.assertEqual(summary["refusal_terminal_failures"], {"invalid_final_response": 1})
