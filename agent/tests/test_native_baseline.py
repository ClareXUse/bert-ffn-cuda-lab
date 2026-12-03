from copy import deepcopy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from agent.audit_eval_numbers import audit_native_timings
from agent.eval_freeze import Label
from agent.evaluate_answers import score
from agent.evidence import EvidenceCatalog, NATIVE_WINDOWS, NATIVE_WSL, index
from agent.native_baseline import PUBLICATIONS, index as index_native
from agent.runtime import run
from agent.runtime_tools import dispatch
from agent.scoped_evidence import native_timing_scope


class NativeBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        workspace = Path(temporary.name)
        repo = Path(__file__).resolve().parents[2]
        for publication in PUBLICATIONS:
            shutil.copytree(repo / publication.root, workspace / publication.root)
        database = workspace / "evidence.sqlite"
        index(workspace,database,())
        cls.counts = index_native(workspace,database)
        cls.catalog = EvidenceCatalog(workspace,database)

    def run_id(self, cohort, mode, case):
        result = dispatch(self.catalog,None,"list_runs",{"cohort":cohort,"mode":mode,"case":case})
        self.assertEqual(result.data["matches"],1)
        return result.data["runs"][0]["id"]

    def test_grid_recomputed_and_platforms_cannot_be_pooled(self):
        self.assertEqual(self.counts, {"native_timing_cases":48,"native_timing_samples":4800,
                                       "native_profiles":2,"native_failed_profiles":1})
        first, second = (self.run_id(cohort,"eager","encoder-b1-s128-fp32") for cohort in (NATIVE_WINDOWS,NATIVE_WSL))
        timed = dispatch(self.catalog,None,"get_run_config",{"run_id":first})
        self.assertEqual([row["samples"] for row in timed.data["native_timing"]],[50,50])
        self.assertNotEqual(timed.data["native_timing"][0]["gpu_p95_ms"],timed.data["native_timing"][0]["wall_p95_ms"])
        self.assertEqual(len(timed.sources),3)
        compared = dispatch(self.catalog,None,"compare_runs",{"baseline_id":first,"treatment_id":second})
        self.assertEqual(compared.error.code,"config_conflict")

    def test_profile_sources_preserve_observed_and_missing_fields(self):
        windows,wsl = (self.run_id(cohort,"profile","ffn-b1-s128-fp32") for cohort in (NATIVE_WINDOWS,NATIVE_WSL))
        fail = dispatch(self.catalog,None,"get_run_config",{"run_id":windows})
        self.assertEqual(fail.data["profile_capture"]["cuda_kernel_events"],0)
        self.assertEqual(dispatch(self.catalog,None,"summarize_trace",{"run_id":windows}).error.code,"evidence_unavailable")
        result = dispatch(self.catalog,None,"summarize_trace",{"run_id":wsl})
        self.assertEqual(result.data["kernel_events"],15)
        self.assertIsNone(result.data["kernel_union_us"])
        self.assertIsNone(result.data["gaps_within_kernel_span_us"])

    def test_platform_precision_and_shape_resolve_the_explicit_clock_and_round(self):
        scope = native_timing_scope("Windows encoder B1/S128 FP32 第 1 轮同步墙钟 P95？",None,set(),{"list_runs","get_run_config"})
        self.assertEqual(scope.cohort,NATIVE_WINDOWS)
        self.assertEqual(scope.case,"encoder-b1-s128-fp32")
        self.assertEqual(scope.selections, ((0, "synchronized_wall", ("p95",)),))

    def test_separate_round_clauses_bind_each_clock_and_percentile(self):
        cases = {
            "Windows encoder B1/S128 FP32: round 0 GPU Event P50 and round 1 synchronized wall P95.": (
                (0, "gpu_event", ("p50",)), (1, "synchronized_wall", ("p95",))),
            "WSL encoder B1/S128 FP32：第 1 轮 GPU Event P95、第 2 轮同步墙钟 P50。": (
                (0, "gpu_event", ("p95",)), (1, "synchronized_wall", ("p50",))),
            "Windows encoder B1/S128 FP32: synchronized wall P50 for round 0 and P95 for round 1.": (
                (0, "synchronized_wall", ("p50",)), (1, "synchronized_wall", ("p95",))),
            "WSL encoder B1/S128 FP32: P95 for round 0 GPU Event and round 1 synchronized wall.": (
                (0, "gpu_event", ("p95",)), (1, "synchronized_wall", ("p95",))),
            "Windows encoder B1/S128 FP32: for round 0 and round 1, GPU Event P95.": ((None, "gpu_event", ("p95",)),),
            "Windows encoder B1/S128 FP32: round 0 GPU Event P50, round 1 wall P95 and P50.": (),
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                scope = native_timing_scope(question, None, {"experiment"}, {"list_runs", "get_run_config"})
                self.assertEqual(scope.selections, expected)

    def test_native_target_recomputes_clock_round_and_actual_value(self):
        class UnexpectedModel:
            def chat(self, *args, **kwargs):
                raise AssertionError("The native timing scope is fully determined by the checked receipt")

        class Transport:
            def __init__(self, catalog):
                self.catalog = catalog

            def invoke(self, name, arguments, timeout):
                return dispatch(self.catalog,None,name,arguments)

        question = "Windows encoder B1/S128 FP32 第 1 轮同步墙钟 P95？"
        result = run(question,UnexpectedModel(),Transport(self.catalog),verify_claims=True,grounded_diagnostics=True)
        run_id = self.run_id(NATIVE_WINDOWS,"eager","encoder-b1-s128-fp32")
        refs = [ref["source_id"] for ref in result["answer"]["references"]]
        label = Label(id="native",outcome="answered",source_ids=refs,reviewer_checks=["Check raw data and clock."],
                      exact_native_fields=True,
                      native_timings=[{"run_id":run_id,"round":0,"basis":"synchronized_wall",
                                       "percentile":"p95","unit":"ms","value":5.6869}])
        self.assertEqual(len(audit_native_timings(self.catalog,[label])),1)
        self.assertTrue(score(label,result)["deterministic_gate"])
        broad = run("Windows encoder B1/S128 FP32 同步墙钟 P95？", UnexpectedModel(), Transport(self.catalog),
                    verify_claims=True, grounded_diagnostics=True)
        broad_score = score(label, broad)
        self.assertTrue(broad_score["native_timing_checks"][0]["passed"])
        self.assertFalse(broad_score["native_timing_scope"])
        self.assertFalse(broad_score["deterministic_gate"])
        label.native_timings[0].basis = "gpu_event"
        self.assertFalse(score(label,result)["deterministic_gate"])
        with self.assertRaisesRegex(ValueError,"differs from the registered timing"):
            audit_native_timings(self.catalog,[label])

        scope = native_timing_scope(question, None, {"experiment"}, {"list_runs", "get_run_config"})
        other_id = self.run_id(NATIVE_WSL, "eager", "encoder-b1-s128-fp32")
        extra = deepcopy(result["answer"])
        extra["claims"].append(deepcopy(extra["claims"][0]))
        extra["claims"][-1]["claim"]["run_id"] = other_id
        self.assertFalse(scope.covers(extra))

        conflict = run(f"For WSL, report round 0 GPU Event P50 for run {run_id}.", UnexpectedModel(),
                       Transport(self.catalog), verify_claims=True, grounded_diagnostics=True)
        self.assertEqual(conflict["stop_reason"], "insufficient_evidence")
        self.assertEqual(conflict["answer"]["claims"], [])
        self.assertEqual(conflict["trace"][-1]["code"], "native_timing_platform_conflict")
