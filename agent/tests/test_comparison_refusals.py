from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase
from zipfile import ZipFile

from agent.comparison_refusals import CODE, comparison_gap
from agent.eval_freeze import Case
from agent.evaluate_answers import run_case
from agent.observability import ReplayError, replay
from agent.runtime import Budget, evidence_worker_candidate
from agent.runtime_tools import TOOLS, ToolResult
from agent.tests.test_runtime import RecordTools, ScriptedModel


class ComparisonRefusalTests(TestCase):
    def setUp(self):
        archive = Path(__file__).resolve().parents[1] / "p53-evidence/public-extension/receipts.zip"
        with ZipFile(archive) as frozen:
            result = json.loads(frozen.read("wall-p95-controlled.workflow_registered.json"))["result"]
        self.receipts = [event["result"] for event in result["trace"] if event["event"] == "tool"]

    def run_request(self, metric, arm):
        question = f"For cohort 3090-p00-20261202-02, compare {metric} for encoder B1/S128 FP16 eager and Graph at warmup 100."
        case = Case(id="test", question=question, required_sources=["experiment"],
                    leakage_groups=["template:test", "experiment:test"])
        tools = RecordTools(*(ToolResult.model_validate(row) for row in self.receipts))
        result = run_case(case, arm, ScriptedModel(), tools, None)
        self.assertEqual([name for name, _ in tools.calls], ["list_runs", "compare_runs"])
        self.assertEqual(replay(result)["metrics"]["model_calls"], 0)
        self.assertEqual(result["answer"]["citations"], [])
        self.assertEqual(result["answer"]["refusal_evidence"]["code"], CODE)
        return result

    def test_p99_and_request_latency_bind_both_strategies_to_the_same_receipt(self):
        for metric, basis, percentile in (("GPU Event P99", "gpu_event", "p99"),
                                          ("end-to-end request P95", "request_latency", "p95")):
            with self.subTest(metric=metric):
                left, right = (self.run_request(metric, arm) for arm in (
                    "workflow_registered_candidates", "agent_trace_documents"))
                answer = left["answer"]
                self.assertEqual(answer, right["answer"])
                proof = answer["refusal_evidence"]
                self.assertEqual((proof["requested_basis"], proof["requested_percentile"]), (basis, percentile))
                self.assertEqual(proof["available_metrics"], {"gpu_event": ["p50", "p95"],
                                                             "synchronized_wall": ["p50", "p95"]})

    def test_replay_rejects_inconsistent_basis_values_or_comparison_shape(self):
        original = self.run_request("GPU Event P99", "agent_trace_documents")
        for mutation in ("wrong basis", "different cohort", "wrong receipt order", "removed check"):
            result = deepcopy(original)
            if mutation == "wrong basis":
                result["answer"]["refusal_evidence"]["requested_basis"] = "synchronized_wall"
            elif mutation == "different cohort":
                result["trace"][1]["result"]["data"]["condition"]["cohort"] = "3090-round02-20261201-01"
            elif mutation == "wrong receipt order":
                result["trace"][0], result["trace"][1] = result["trace"][1], result["trace"][0]
            else:
                result["trace"].pop()
            with self.subTest(mutation=mutation), self.assertRaises(ReplayError):
                replay(result)

    def test_supported_multiple_or_excluded_metrics_use_the_regular_route(self):
        prefix = "Compare encoder B1/S128 FP16 eager and Graph at warmup 100"
        for metric in ("GPU Event P95", "GPU Event P95 and P99", "GPU Event P95, excluding end-to-end latency",
                       "throughput P99"):
            with self.subTest(metric=metric):
                self.assertIsNone(comparison_gap(f"{prefix}, {metric}.", "3090-p00-20261202-02",
                                                 {"experiment"}, 8, set(TOOLS)))

    def test_worker_admission_uses_the_same_named_scope_and_tool_budget(self):
        question = ("For cohort 3090-p00-20261202-02, compare GPU Event P99 "
                    "for encoder B1/S128 FP16 eager and Graph at warmup 100.")
        self.assertTrue(evidence_worker_candidate(question, None, None, [], Budget(max_tools=2)))
        self.assertTrue(evidence_worker_candidate(question, None, None, ["experiment"], Budget(max_tools=2)))
        self.assertFalse(evidence_worker_candidate(question, None, None, [], Budget(max_tools=1)))
        self.assertFalse(evidence_worker_candidate(question, "3090-round02-20261201-01", None, [], Budget()))
        self.assertFalse(evidence_worker_candidate(question, None, None, ["experiment", "official_docs"], Budget()))
        self.assertFalse(evidence_worker_candidate(question.replace("P99", "P95"), None, None, [], Budget()))
