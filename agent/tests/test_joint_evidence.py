from types import SimpleNamespace
import unittest

from agent.claim_verification import LEGACY
from agent.joint_evidence import REQUIRED, comparison_call, comparison_in, proof_parts, starting_call, supplemental_calls
from agent.runtime import select_checked
from agent.runtime_tools import ToolResult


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

    def test_plan_starts_only_for_one_explicit_condition_and_both_modes(self):
        plan = starting_call(self.prompt, LEGACY, "2.7", REQUIRED, 8)
        self.assertEqual(plan[0]["function"]["arguments"], {"cohort": LEGACY, "case": self.case, "warmup": 100})
        self.assertFalse(starting_call(self.prompt, LEGACY, "2.7", REQUIRED, 4))
        self.assertFalse(starting_call(self.prompt + " Also compare warmup 10.", LEGACY, "2.7", REQUIRED, 8))
        one_mode = ToolResult(status="ok", data={"runs": [{"id": "a", "mode": "eager"}]})
        self.assertFalse(comparison_call(one_mode))
        pair = ToolResult(status="ok", data={"runs": [{"id": "a", "mode": "eager"}, {"id": "b", "mode": "graph"}]})
        self.assertEqual(comparison_call(pair)[0]["function"]["arguments"], {"baseline_id": "a", "treatment_id": "b"})

    def test_legacy_warmup_prefers_excerpt_with_common_and_extra_phases(self):
        title = {"kind": "code", "title": "scripts/round2_probe.py:run"}
        excerpts = {
            "E9": "for _ in range(a.warmup):fn()\nfor _ in range(a.warmup):graph.replay()",
            "E10": "for _ in range(a.warmup):graph.replay()\nwriter.writerow(...)\ntorch.testing.assert_close(...)",
        }
        proofs = {
            label: [({"name": "search_code", "arguments": {"run_id": self.compare["arguments"]["treatment_id"]},
                      "result": {"data": [{"excerpt": excerpt}]}}, 0)]
            for label, excerpt in excerpts.items()
        }
        for labels in (excerpts, reversed(excerpts)):
            verifier = SimpleNamespace(evidence=dict.fromkeys(labels, title), proofs=proofs)
            code, _, _ = proof_parts(self.compare, verifier)
            self.assertEqual(code, {"extra_replay_warmup": "E9", "interleaved_csv_and_check": "E10"})

    def test_selection_rejects_duplicate_or_unavailable_ids(self):
        options = [{"claim": {"kind": "documentation"}, "text": "Known fact.", "citations": ["E1"]}] * 3
        for raw in ('{"status":"answered","selected":["C1","C1"]}', '{"status":"answered","selected":["C9"]}',
                    '{"status":"insufficient_evidence","selected":["C1"]}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                select_checked(raw, options)
        answered = select_checked('{"status":"answered","selected":["C1"]}', options)
        self.assertEqual(answered["citations"], ["E1"])
        with self.assertRaisesRegex(ValueError, "available verified candidate"):
            select_checked('{"status":"answered","selected":["C2"]}', options[:1])
