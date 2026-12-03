from types import SimpleNamespace
import unittest

from agent.claim_verification import CONTROLLED, LEGACY
from agent.runtime_tools import TOOLS, dispatch
from agent.scoped_evidence import (exact_comparison, experiment_shape, explicit_percentiles, named_timing_cohort,
                                   native_rounds, profile_trace, rtx3090_comparison, scoped_experiment, timing_basis_requests)
from agent.trace_timing import trace_timing
from agent.within_protocol_comparison import within_protocol_comparison


class ScopedEvidenceTests(unittest.TestCase):
    def test_separate_protocol_comparisons_require_explicit_groupwise_intent(self):
        question = ("For each of the legacy protocol and P00, compare eager and CUDA Graph GPU Event P50 "
                    "for FP16 encoder B1/S128 at warmup 100.")
        plan = within_protocol_comparison(question, None, set(), 4, set(TOOLS))
        self.assertEqual([item.cohort for item in plan.plans], [LEGACY, CONTROLLED])
        for rejected in (question.replace("For each of", "Compare data between"),
                         question + " Which protocol caused the faster execution?",
                         "On RTX 4070, " + question,
                         question.replace("compare eager", "do not compare eager"),
                         question + " Pool both groups before comparison."):
            self.assertIsNone(within_protocol_comparison(rejected, None, set(), 4, set(TOOLS)))
        self.assertIsNone(within_protocol_comparison(question, LEGACY, set(), 4, set(TOOLS)))

    def test_native_round_ordinals_keep_numeric_index_conventions(self):
        self.assertEqual(native_rounds("First round and round 0"), {0})
        self.assertEqual(native_rounds("first\tand  second rounds"), {0, 1})
        self.assertEqual(native_rounds("次轮或第２轮"), {1})
        self.assertEqual(native_rounds("third round 第四轮"), {2, 3})

    def test_descriptive_shapes_must_agree_with_explicit_coordinates(self):
        self.assertEqual(experiment_shape("encoder fp32 batch size 1 sequence length 128"), ("encoder", 1, 128, "float32", None))
        self.assertEqual(experiment_shape("fp16 编码器批量大小1，序列长度128"), ("encoder", 1, 128, "float16", None))
        self.assertIsNone(experiment_shape("encoder b1/s128 fp32 and batch size 2"))
        self.assertIsNone(experiment_shape("encoder b1/s128 fp32 and sequence length 256"))
        self.assertIsNone(experiment_shape("encoder fp32 batch size 1.5 sequence length 128"))
        self.assertIsNone(experiment_shape("encoder fp32 batch size 1 or 8 sequence length 128"))
        self.assertIsNone(experiment_shape("fp16 编码器批量大小1，序列长度128至512"))

    def test_trace_and_timing_plan_bind_separate_runs_and_respect_sources(self):
        trace = f"{LEGACY}/046-encoder-b1-s512-profile-w100-p0"
        eager = f"{CONTROLLED}/003-encoder-b1-s128-fp16-eager-w100-p0"
        graph = f"{CONTROLLED}/002-encoder-b1-s128-fp16-graph-w100-p0"
        question = f"For trace {trace}, report kernel event count. Compare baseline {eager} and treatment {graph} using GPU Event P95."
        route = trace_timing(question, None, set(), 2, set(TOOLS))
        self.assertEqual(route.trace.projection, (trace, ("kernel_events",)))
        self.assertEqual(route.timing.pair, {"baseline_id": eager, "treatment_id": graph})
        self.assertIsNone(trace_timing(question, LEGACY, set(), 2, set(TOOLS)))
        self.assertIsNone(trace_timing(question, None, {"experiment", "code"}, 2, set(TOOLS)))
        self.assertIsNone(trace_timing(question, None, set(), 1, set(TOOLS)))
        self.assertIsNone(trace_timing(question + " Can this prove a causal effect?", None, set(), 2, set(TOOLS)))

    def test_percentile_aliases_preserve_decimal_requests_and_sentence_punctuation(self):
        self.assertEqual(explicit_percentiles("P50中位数，P99.90，GPU Event 99.95th percentile and 第９５百分位数。"),
                         ("p50", "p95", "p99.9", "p99.95"))
        self.assertEqual(explicit_percentiles(f"Run {CONTROLLED}/003-encoder-b1-s128-fp16-eager-w100-p0. B95, 95% and P95."),
                         ("p95",))
        self.assertEqual(explicit_percentiles("99.1234567th percentile, P99.1234567 and P99.9.1"), ())

    def test_default_source_scope_resolves_exact_timing_without_hiding_document_requests(self):
        first = f"{CONTROLLED}/003-encoder-b1-s128-fp16-eager-w100-p0"
        second = f"{CONTROLLED}/002-encoder-b1-s128-fp16-graph-w100-p0"
        question = f"Compare baseline {first} and treatment {second} using GPU Event 95th percentile."
        self.assertEqual(exact_comparison(question, None, set(), set(TOOLS)).percentiles, ("p95",))
        self.assertIsNone(exact_comparison(question + " Also explain the official docs.", None, set(), set(TOOLS)))

    def test_mixed_clock_phrasing_preserves_requested_percentile_per_clock(self):
        question = "Compare eager and Graph GPU Event P50 and synchronized wall P95 for encoder B1/S128 FP16 at warmup 100."
        plan = scoped_experiment(question, CONTROLLED, {"experiment"}, 8, set(TOOLS))
        self.assertEqual(plan.basis_requests, (("gpu_event", ("p50",)), ("synchronized_wall", ("p95",))))
        self.assertEqual(timing_basis_requests("Compare both CUDA Event and wall-clock P95.", ("p95",)),
                         (("gpu_event", ("p95",)), ("synchronized_wall", ("p95",))))
        self.assertIsNone(scoped_experiment(question + " Include end-to-end P95.", CONTROLLED, {"experiment"}, 8, set(TOOLS)))

    def test_named_timing_scope_distinguishes_context_and_multi_cohort_requests(self):
        self.assertEqual(named_timing_cohort(f"For cohort {CONTROLLED}, compare eager and Graph P50."), CONTROLLED)
        self.assertEqual(named_timing_cohort(f"在批次 {LEGACY} 比较第 99.95 百分位数。"), LEGACY)
        self.assertEqual(named_timing_cohort(f"在批次 {LEGACY} 中比较 P50，排除预热时间。"), LEGACY)
        for question in (f"Exclude batch {LEGACY} when reporting P50.",
                         f"不要用批次 {LEGACY}，比较 P50。",
                         f"Compare P50 for cohort {CONTROLLED} and cohort {LEGACY}.",
                         f"Compare P50 for batch {CONTROLLED} against {LEGACY}/035-encoder-b1-s128-fp16-eager-w100-p0.",
                         f"What files are in batch {LEGACY}?"):
            with self.subTest(question=question):
                self.assertIsNone(named_timing_cohort(question))

    def test_plain_timing_scope_does_not_replace_explicit_document_requests(self):
        question = f"For cohort {CONTROLLED}, compare encoder B1/S128 FP16 eager and Graph P50 at warmup 100."
        plan = scoped_experiment(question, CONTROLLED, set(), 8, set(TOOLS), named=True)
        self.assertEqual(plan.start()["function"]["arguments"]["cohort"], CONTROLLED)
        self.assertIsNone(scoped_experiment(question + " Cite official docs.", CONTROLLED, set(), 8, set(TOOLS), named=True))

    def test_project_aliases_bind_one_protocol_for_timing_comparisons(self):
        request = "compare encoder B1/S128 FP16 eager and Graph P50 at warmup 100."
        self.assertEqual(named_timing_cohort("In P00, " + request), CONTROLLED)
        self.assertEqual(named_timing_cohort("在旧协议下，" + request), LEGACY)
        self.assertIsNone(named_timing_cohort("Without using P00, " + request))
        self.assertIsNone(named_timing_cohort("For P00 and legacy protocol, " + request))
        self.assertIsNone(named_timing_cohort("For Windows P00, " + request))
        self.assertIsNone(named_timing_cohort("For sampling round 2, " + request))

    def test_device_lookup_needs_a_single_named_device_and_condition(self):
        request = "compare encoder B1/S128 FP16 eager and Graph P50 at warmup 100."
        route = rtx3090_comparison("For 3090, " + request, None, set(), 8, set(TOOLS))
        self.assertEqual([plan.cohort for plan in route.plans], [LEGACY, CONTROLLED])
        for heading in ("For RTX 3090 and RTX 4070, ", "Without RTX 3090, ", "For RTX 3090 under P00, ", "For Windows RTX 3090, "):
            self.assertIsNone(rtx3090_comparison(heading + request, None, set(), 8, set(TOOLS)))

    def test_profile_id_accepts_sentence_punctuation_and_rejects_file_names(self):
        run_id = f"{LEGACY}/046-encoder-b1-s512-profile-w100-p0"
        self.assertEqual(profile_trace(f"Summarize the trace for {run_id}.", LEGACY, {"experiment"}, set(TOOLS)).run_id,
                         run_id)
        self.assertIsNone(profile_trace(f"Summarize the trace for {run_id}.json", LEGACY, {"experiment"}, set(TOOLS)))

    def test_shape_without_precision_does_not_guess_a_case_suffix(self):
        question = "Compare encoder B1/S512 eager and Graph P50 at warmup 100."
        plan = scoped_experiment(question, LEGACY, {"experiment"}, 8, set(TOOLS))
        filters = plan.start()["function"]["arguments"]
        self.assertEqual(filters, {"cohort": LEGACY, "shape": "encoder-b1-s512", "warmup": 100, "limit": 18})
        explicit = scoped_experiment(question + " Use FP16.", LEGACY, {"experiment"}, 8, set(TOOLS))
        self.assertEqual(explicit.start()["function"]["arguments"]["case"], "encoder-b1-s512-fp16")
        for suffix in (" Use BF16.", " Also compare warmup 10.", " Compare against P00.", " Why is Graph faster?"):
            self.assertIsNone(scoped_experiment(question + suffix, LEGACY, {"experiment"}, 8, set(TOOLS)))

    def test_roster_requires_both_modes_at_one_unambiguous_condition(self):
        rows = [{"id": f"test/{mode}", "case": "encoder-b1-s128-fp16", "warmup": 100,
                 "mode": mode, "protocol": "p00-controlled-v1", "cohort": CONTROLLED} for mode in ("eager", "graph")]
        extra = {**rows[-1], "id": "test/other", "case": "encoder-b1-s1280"}
        catalog = SimpleNamespace(list_runs=lambda: [*rows, extra])
        result = dispatch(catalog, None, "list_runs", {"shape": "encoder-b1-s128"})
        plan = scoped_experiment("P00 encoder B1/S128: where is Graph capture relative to samples?",
                                 CONTROLLED, {"experiment", "code"}, 4, set(TOOLS))
        tools = plan.followups(result.model_dump())
        self.assertEqual([tool["function"]["name"] for tool in tools],
                         ["get_run_config", "get_run_config", "search_code"])
        self.assertEqual(tools[-1]["function"]["arguments"]["file"], "scripts/timing_protocol.py")
        data = result.model_dump()["data"]
        for bad in ({**data, "matches": 3}, {"runs": data["runs"][:1], "matches": 1},
                    {**data, "runs": [data["runs"][0], {**data["runs"][1], "warmup": 10}]},
                    {**data, "runs": [data["runs"][0], {**data["runs"][1], "case": "encoder-b1-s128"}]}):
            self.assertFalse(plan.followups({"status": "ok", "data": bad}))

    def test_scoped_timing_accepts_p95_and_keeps_other_percentiles_or_units_out(self):
        question = "在 P00的 FFN B8/S512、100 次预热中，比较 eager 和 Graph 的进程 P50中位数。"
        plan = scoped_experiment(question, CONTROLLED, {"experiment"}, 8, set(TOOLS))
        self.assertEqual(plan.start()["function"]["arguments"]["shape"], "ffn-b8-s512")
        mixed = scoped_experiment(question + " 同时给出 P95。", CONTROLLED, {"experiment"}, 8, set(TOOLS))
        self.assertEqual(mixed.percentiles, ("p50", "p95"))
        tail = scoped_experiment(question.replace("P50", "P95"), CONTROLLED, {"experiment"}, 8, set(TOOLS))
        self.assertEqual(tail.percentiles, ("p95",))
        for suffix in (" 同时给出 P99。", " 使用端到端延迟。"):
            self.assertIsNone(scoped_experiment(question + suffix, CONTROLLED, {"experiment"}, 8, set(TOOLS)))
