from copy import deepcopy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from agent.audit_eval_numbers import audit_native_timings
from agent.eval_freeze import Label
from agent.evaluate_answers import score
from agent.evidence import EvidenceCatalog, NATIVE_LAPTOP, NATIVE_WINDOWS, NATIVE_WSL, index
from agent.native_baseline import PUBLICATIONS, index as index_native, native_context
from agent.observability import ReplayError, replay
from agent.runtime import run
from agent.runtime_tools import ToolResult, dispatch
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
        self.assertEqual(self.counts, {"native_timing_cases":73,"native_timing_samples":7300,
                                       "native_profiles":4,"native_failed_profiles":1})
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

    def test_laptop_archive_recomputes_the_recheck_and_refuses_the_flagged_round(self):
        original = f"{NATIVE_LAPTOP}/017-encoder-b8-s512-fp32-eager-w10-p0"
        recheck = f"{NATIVE_LAPTOP}/024-encoder-b8-s512-fp32-eager-w10-p1"
        first, next_try = (dispatch(self.catalog, None, "get_run_config", {"run_id": run_id})
                           for run_id in (original, recheck))
        self.assertEqual(first.data["excluded_timing_rounds"], [{"round": 1, "samples": 50, "clock_order_violations": 50}])
        self.assertEqual([row["round"] for row in first.data["native_timing"]], [0])
        self.assertEqual([row["round"] for row in next_try.data["native_timing"]], [0, 1])
        self.assertNotEqual(first.data["source_commit"], next_try.data["source_commit"])
        self.assertNotEqual(first.sources[1].sha256, next_try.sources[1].sha256)

        fixture = f"{NATIVE_LAPTOP}/900-encoder-b2-s128-fp32-eager-w10-p0"
        second = f"{NATIVE_LAPTOP}/901-encoder-b2-s128-fp32-eager-w10-p1"

        class Transport:
            def invoke(self, name, arguments, timeout):
                if name == "list_runs":
                    return ToolResult(status="ok", data={"matches": 2, "runs": [{"id": fixture}, {"id": second}]})
                run_id = arguments["run_id"]
                rounds = [0] if run_id == fixture else [0, 1]
                data = {"run_id": run_id, "study_context": native_context(NATIVE_LAPTOP),
                        "args": {"scope": "encoder", "batch": 2, "sequence": 128, "dtype": "float32"},
                        "native_timing": [{"round": index, "samples": 50, "gpu_p95_ms": 3.1 + index,
                                           "wall_p95_ms": 4.7 + index} for index in rounds]}
                if run_id == fixture:
                    data["excluded_timing_rounds"] = [{"round": 1, "samples": 50, "clock_order_violations": 50}]
                refs = [{"source_id": f"{run_id}/{file}", "url": f"https://example.org/{run_id}/{file}",
                         "title": file, "sha256": "a" * 64, "kind": "experiment"}
                        for file in ("metadata.json", "raw.csv", "summary.csv")]
                return ToolResult(status="ok", data=data, sources=refs)

        def diagnose(question):
            return run(question, None, Transport(), verify_claims=True, grounded_diagnostics=True)

        refused = diagnose(f"For {fixture}, give GPU Event P95 in round 1.")
        self.assertEqual(refused["stop_reason"], "insufficient_evidence")
        self.assertEqual(refused["trace"][-1]["code"], "native_timing_clock_order_conflict")
        self.assertEqual(len(refused["answer"]["references"]), 3)
        replay(refused, require_references=True)
        forged = deepcopy(refused)
        forged["answer"]["refusal_evidence"]["excluded_rounds"] = [{"round": 0, "samples": 50, "clock_order_violations": 50}]
        with self.assertRaisesRegex(ReplayError, "differs from the requested round"):
            replay(forged, require_references=True)
        scoped = diagnose("RTX 4070 Laptop WSL encoder B2/S128 FP32 第 1 轮同步墙钟 P95？")
        self.assertEqual(scoped["stop_reason"], "answered")
        self.assertEqual(scoped["answer"]["claims"][0]["claim"]["run_id"], fixture)
        recovered = diagnose(f"RTX 4070 Laptop WSL: for {second}, give GPU Event P95 in round 1.")
        self.assertEqual(recovered["stop_reason"], "answered")
        metric = recovered["answer"]["claims"][0]["native_metrics"][0]
        self.assertEqual(metric["value"], 4.1)

    def test_early_laptop_trace_has_its_own_hash_and_unsupported_interval(self):
        case = "encoder-b1-s128-fp32"
        laptop, wsl = (self.run_id(cohort, "profile", case) for cohort in (NATIVE_LAPTOP, NATIVE_WSL))
        left, right = (dispatch(self.catalog, None, "summarize_trace", {"run_id": run_id}).data
                       for run_id in (laptop, wsl))
        self.assertEqual(left["kernel_events"], right["kernel_events"])
        self.assertNotEqual(left["original_trace_sha256"], right["original_trace_sha256"])
        self.assertNotEqual(left["kernel_duration_sum_us"], right["kernel_duration_sum_us"])
        self.assertIsNone(left["kernel_union_us"])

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
