from types import SimpleNamespace
import unittest

from agent.claim_verification import LEGACY
from agent.joint_evidence import REQUIRED, comparison_in, supplemental_calls
from agent.runtime import select_checked


class JointEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.case = "ffn-b8-s512"
        self.prompt = "Compare FFN B8/S512 at warmup 100; explain CUDA Graph replay and the old protocol."
        self.compare = {
            "event": "tool", "name": "compare_runs", "receipt": "T3",
            "arguments": {"baseline_id": f"{LEGACY}/example-eager", "treatment_id": f"{LEGACY}/example-graph"},
            "result": {"status": "ok", "data": {"condition": {"cohort": LEGACY, "case": self.case, "warmup": 100}}},
        }

    def test_only_unambiguous_case_and_version_enable_followups(self):
        self.assertIs(comparison_in([self.compare], LEGACY, "2.7", REQUIRED, self.prompt), self.compare)
        self.assertIsNone(comparison_in([self.compare], LEGACY, "2.5", REQUIRED, self.prompt))
        self.assertIsNone(comparison_in([self.compare], LEGACY, "2.7", REQUIRED, self.prompt.replace("100", "10")))
        self.assertIsNone(comparison_in([self.compare], LEGACY, "2.7", {"experiment"}, self.prompt))

    def test_plan_respects_tool_budget_and_ties_code_to_registered_comparison(self):
        verifier = SimpleNamespace(evidence={}, proofs={})
        plan = supplemental_calls(self.compare, verifier, [], 2)
        self.assertEqual([step["function"]["name"] for step in plan], ["search_docs", "search_code"])
        self.assertEqual(plan[0]["function"]["arguments"]["version"], "2.7")
        self.assertEqual(plan[1]["function"]["arguments"]["run_id"], self.compare["arguments"]["treatment_id"])
        self.assertTrue(all(step["origin"] == "required_source_completion" for step in plan))
        self.assertEqual(supplemental_calls(self.compare, verifier, [], 0), [])

    def test_selection_rejects_duplicate_or_unavailable_ids(self):
        options = [{"claim": {"kind": "documentation"}, "text": "Known fact.", "citations": ["E1"]}] * 3
        for raw in ('{"status":"answered","selected":["C1","C1"]}', '{"status":"answered","selected":["C9"]}',
                    '{"status":"insufficient_evidence","selected":["C1"]}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                select_checked(raw, options)
        answered = select_checked('{"status":"answered","selected":["C1"]}', options)
        self.assertEqual(answered["citations"], ["E1"])
