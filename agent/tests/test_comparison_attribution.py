from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase
from zipfile import ZipFile

from agent.comparison_attribution import CODE, comparison_attribution
from agent.eval_freeze import Case, Label
from agent.evaluate_answers import run_case, score
from agent.observability import ReplayError, replay
from agent.runtime import Budget, evidence_worker_candidate
from agent.runtime_tools import TOOLS, ToolResult
from agent.tests.test_runtime import RecordTools, ScriptedModel


MEASUREMENT = ("For cohort 3090-p00-20261202-02, compare GPU Event P50 for "
               "encoder B1/S128 FP16 eager and Graph at warmup 100.")
QUESTION = MEASUREMENT + " Which background GPU process caused the gap?"


class ComparisonAttributionTests(TestCase):
    def test_attribution_replays_for_the_agent_and_fixed_workflow(self):
        archive = Path(__file__).resolve().parents[1] / "p53-evidence/public-extension/receipts.zip"
        with ZipFile(archive) as frozen:
            old = json.loads(frozen.read("wall-p95-controlled.workflow_registered.json"))["result"]
        receipts = [event["result"] for event in old["trace"] if event["event"] == "tool"]
        case = Case(id="test", question=QUESTION, required_sources=["experiment"],
                    leakage_groups=["template:test", "experiment:test"])
        answers = []
        for arm in ("agent_trace_documents", "workflow_registered_candidates"):
            tools = RecordTools(*(ToolResult.model_validate(row) for row in receipts))
            result = run_case(case, arm, ScriptedModel(), tools, None)
            self.assertEqual([name for name, _ in tools.calls], ["list_runs", "compare_runs"])
            self.assertEqual(replay(result)["metrics"]["model_calls"], 0)
            self.assertEqual(result["stop_reason"], "partial_answer")
            self.assertEqual(result["answer"]["refusal_evidence"]["code"], CODE)
            self.assertEqual(result["answer"]["refusal_evidence"]["topics"], ["background_gpu_activity"])
            self.assertEqual(len(result["answer"]["references"]), 6)
            answers.append(result["answer"])
        self.assertEqual(*answers)
        claim = result["answer"]["claims"][0]["measurements"][0]
        label = Label(id="test", outcome="partial_answer", attribution_gap=["background_gpu_activity"],
                      source_ids=[source["source_id"] for source in result["answer"]["references"]],
                      numbers=[{key: claim[key] for key in ("cohort", "case", "warmup", "field", "unit")} |
                               {"value": claim["display"] + "00"}], reviewer_checks=["Keep the numeric result and limit."])
        self.assertTrue(score(label, result)["deterministic_gate"])
        label.attribution_gap = ["host_submission"]
        self.assertFalse(score(label, result)["deterministic_gate"])
        for mutate in (
            lambda row: row["answer"]["refusal_evidence"].update(topics=["host_submission"]),
            lambda row: row["answer"]["refusal_evidence"].update(trace_index=0),
            lambda row: row["answer"].update(answer="The background process caused this gap."),
            lambda row: row["answer"]["claims"][0]["measurements"][0].update(display="42.0000"),
            lambda row: row["trace"].pop(),
        ):
            changed = deepcopy(result)
            mutate(changed)
            with self.assertRaises(ReplayError):
                replay(changed)

    def test_preserves_conceptual_negated_and_conflicting_scope_questions(self):
        for other, sources in (
            (MEASUREMENT, {"experiment"}),
            (MEASUREMENT + " Do not attribute the gap to background GPU activity.", {"experiment"}),
            (QUESTION, {"experiment", "code", "official_docs"}),
            (QUESTION.replace("P50", "P99"), {"experiment"}),
            (MEASUREMENT + " Did host submission cause the difference in encoder B8/S512?", {"experiment"}),
            ("Did background GPU processes cause the P50 gap?", {"experiment"}),
        ):
            with self.subTest(question=other, sources=sources):
                self.assertIsNone(comparison_attribution(other, None, sources, 8, set(TOOLS)))
        self.assertTrue(evidence_worker_candidate(QUESTION, None, None, ["experiment"], Budget(max_tools=2)))
        self.assertFalse(evidence_worker_candidate(QUESTION, None, None, ["experiment"], Budget(max_tools=1)))
