import json
import unittest
from copy import deepcopy

from agent.claim_verification import LEGACY, TRACE_ARTIFACTS, TRACE_METRICS, render
from agent.eval_freeze import Label
from agent.evaluate_answers import score
from agent.observability import ReplayError, replay
from agent.runtime import run
from agent.runtime_tools import ToolResult
from agent.trace_requests import PARTIAL_ANSWER, checked_trace_gap, checked_trace_refusal, requested_measurements, requested_trace_metrics


RUN = f"{LEGACY}/046-encoder-b1-s512-profile-w100-p0"
OTHER = f"{LEGACY}/048-encoder-b8-s32-profile-w100-p0"
QUESTION = f"Report the measured SM occupancy for trace {RUN}."
PHRASING_CONTROLS = {
    "short-en": (f"For trace {RUN}, SM occupancy?", ("sm_occupancy",)),
    "short-zh": (f"Trace {RUN}，SM 占用率？", ("sm_occupancy",)),
    "short-list": (f"Trace {RUN}: achieved occupancy and peak GPU memory?", ("peak_gpu_memory", "sm_occupancy")),
    "short-mixed": (f"Trace {OTHER}：端到端 P95 延迟和峰值显存用量？", ("end_to_end_latency", "peak_gpu_memory")),
    "suffix-run": (f"SM occupancy for trace {RUN}?", ("sm_occupancy",)),
    "contraction": (f"What’s the measured SM occupancy for trace {RUN}?", ("sm_occupancy",)),
    "dram": (f"Trace {RUN}: DRAM throughput?", ("memory_bandwidth",)),
    "independent": (f"Report kernel count for trace {RUN}; peak GPU memory?", ("peak_gpu_memory",)),
    "exclude": (f"For trace {RUN}, report kernel events, not SM occupancy.", ()),
    "cannot": (f"Can this trace {RUN} quantify SM occupancy?", ()),
    "method": (f"Report kernel count for trace {RUN} and explain how to measure SM occupancy.", ()),
    "definition": (f"Read trace {RUN}. What is the definition of SM occupancy?", ()),
    "unqualified-throughput": (f"Trace {RUN}: throughput?", ()),
    "declarative": (f"Trace {RUN}: SM occupancy is unavailable.", ()),
    "excluded-shorthand": (f"Trace {RUN}: no SM occupancy?", ()),
    "run-2": (f"SM occupancy for trace {RUN} or trace {OTHER}?", ()),
    "zh-exclusion": (f"Trace {RUN}，不要峰值显存？", ()),
    "zh-inline": (f"Trace {RUN}，SM occupancy和峰值显存？", ("peak_gpu_memory", "sm_occupancy")),
}


class TraceTransport:
    def invoke(self, name, arguments, timeout):
        if name != "summarize_trace":
            raise AssertionError(f"Unexpected tool {name}")
        run_id = arguments["run_id"]
        return ToolResult(status="ok", data={
            "kernel_events": 8, "kernel_duration_sum_us": 101.1, "kernel_union_us": 88.2,
            "gaps_within_kernel_span_us": 12.4, "unit": "microseconds", "original_trace_sha256": "a" * 64,
        }, sources=[{"source_id": f"{run_id}/{name}", "url": f"https://example.com/{run_id}/{name}",
                     "title": name, "sha256": "b" * 64, "kind": "experiment"} for name in TRACE_ARTIFACTS])


class UnexpectedModel:
    def chat(self, *args, **kwargs):
        raise AssertionError("A checked receipt already establishes the missing measurement")


class SelectTrace:
    def chat(self, messages, tools, timeout):
        return {"message": {"role": "assistant", "content": '{"status":"answered","selected":["C1"]}'},
                "prompt_eval_count": 1, "eval_count": 1}


class TraceRequestTests(unittest.TestCase):
    def test_registered_trace_answers_project_requested_metrics(self):
        for question, expected in (
            (f"For trace {RUN}, report kernel events, not gap time.", ["kernel_events"]),
            (f"For profiler trace {RUN}, record the kernel event count, excluding gap time.", ["kernel_events"]),
            (f"Trace {RUN}，Kernel 事件数与区间并集？", ["kernel_events", "kernel_union_us"]),
            (f"Trace {RUN}，请返回 Kernel 事件数与区间并集。", ["kernel_events", "kernel_union_us"]),
            (f"Report cumulative kernel duration for trace {RUN}. Can that sum establish end-to-end latency?",
             ["kernel_duration_sum_us"]),
            (f"Summarize the kernel interval metrics for trace {RUN}.", list(TRACE_METRICS)),
        ):
            with self.subTest(question=question):
                result = run(question, SelectTrace(), TraceTransport(), required_sources={"experiment"},
                             verify_claims=True, grounded_diagnostics=True)
                answer = result["answer"]
                self.assertEqual(answer["status"], "answered")
                claim = answer["claims"][0]
                self.assertEqual([row["field"] for row in claim["trace_metrics"]], expected)
                self.assertEqual(len(answer["references"]), 3)
                self.assertEqual(claim["original_trace_sha256"], "a" * 64)
                if expected == ["kernel_events"]:
                    self.assertEqual(claim["text"], "Kernel 事件数为 8 个。")

    def test_exact_trace_scoring_rejects_extra_fields_and_false_prose(self):
        def invoke(question):
            return run(question, SelectTrace(), TraceTransport(), required_sources={"experiment"},
                       verify_claims=True, grounded_diagnostics=True)

        result = invoke(f"For trace {RUN}, report kernel events.")
        broad = invoke(f"Summarize the kernel interval metrics for trace {RUN}.")
        references = [ref["source_id"] for ref in result["answer"]["references"]]
        label = Label(id="count", outcome="answered", reviewer_checks=["Check the exact projection."],
                      source_ids=references, evidence_groups=[[ref] for ref in references], exact_trace_fields=True,
                      trace_numbers=[{"run_id": RUN, "field": "kernel_events", "unit": "count", "value": 8}])
        self.assertTrue(score(label, result)["trace_field_scope"])
        baseline = score(label, broad)
        self.assertTrue(baseline["trace_checks"][0]["passed"])
        self.assertFalse(baseline["deterministic_gate"])
        changed = deepcopy(result)
        changed["answer"]["claims"][0]["text"] += "GPU 功耗为 250 W。"
        changed["answer"]["answer"] = render("answered", changed["answer"]["claims"])["answer"]
        self.assertFalse(score(label, changed)["trace_field_scope"])
        changed = deepcopy(result)
        changed["answer"]["claims"][0]["claim"]["receipt"] = "T8"
        self.assertFalse(score(label, changed)["trace_field_scope"])

    def test_short_question_with_available_and_missing_metrics_returns_a_verified_partial_answer(self):
        question = f"Trace {RUN}: kernel event count and SM occupancy?"
        self.assertEqual(requested_trace_metrics(question), ("kernel_events", "sm_occupancy"))
        result = run(question, UnexpectedModel(), TraceTransport(), required_sources={"experiment"},
                     verify_claims=True, grounded_diagnostics=True)
        answer = result["answer"]
        self.assertEqual(answer["status"], PARTIAL_ANSWER)
        self.assertEqual(answer["claims"][0]["trace_metrics"], [{"field": "kernel_events", "value": 8, "unit": "count"}])
        self.assertEqual(len(answer["references"]), 3)
        self.assertTrue(checked_trace_gap(result, RUN, ("sm_occupancy",), original_trace_sha256="a" * 64))
        self.assertEqual(answer["refusal_evidence"]["available_metrics"], list(TRACE_METRICS))
        self.assertEqual(replay(result, require_references=True)["outcome"]["failure_category"], PARTIAL_ANSWER)
        references = [ref["source_id"] for ref in answer["references"]]
        label = Label(id="partial", outcome=PARTIAL_ANSWER, reviewer_checks=["Check both parts of the answer."],
                      source_ids=references, evidence_groups=[[ref] for ref in references], exact_trace_fields=True,
                      trace_numbers=[{"run_id": RUN, "field": "kernel_events", "unit": "count", "value": 8}],
                      trace_refusal={"run_id": RUN, "missing_metrics": ["sm_occupancy"], "original_trace_sha256": "a" * 64})
        self.assertTrue(score(label, result)["deterministic_gate"])
        for mutate in (
            lambda row: row["answer"]["refusal_evidence"].update(trace_index=9),
            lambda row: row["answer"]["refusal_evidence"].update(missing_metrics=["memory_bandwidth"]),
            lambda row: row["answer"]["claims"][0]["trace_metrics"][0].update(value=9),
            lambda row: row["answer"].update(answer="Unsupported numerical claim"),
            lambda row: row.update(stop_reason="answered"),
        ):
            changed = deepcopy(result)
            mutate(changed)
            with self.assertRaises(ReplayError):
                replay(changed, require_references=True)

    def test_partial_answer_requires_one_verified_trace_run_and_experiment_only_scope(self):
        question = f"Trace {RUN}: kernel event count and SM occupancy?"

        def workflow(run_id):
            yield "summarize_trace", {"run_id": run_id}

        result = run(question, UnexpectedModel(), TraceTransport(), required_sources={"experiment", "official_docs"},
                     verify_claims=True, workflow=workflow(RUN))
        self.assertTrue(checked_trace_refusal(result, RUN, ("sm_occupancy",)))
        wrong = run(question, SelectTrace(), TraceTransport(), required_sources={"experiment"}, verify_claims=True,
                    workflow=workflow(OTHER))
        self.assertEqual(wrong["answer"]["status"], "insufficient_evidence")
        self.assertFalse(wrong["answer"]["claims"])

    def test_trace_projection_applies_to_model_proposed_claims_without_source_hint(self):
        class ToolChoosingModel:
            def chat(self, messages, tools, timeout):
                if messages[-1]["role"] != "tool":
                    message = {"role": "assistant", "tool_calls": [{"function": {
                        "name": "summarize_trace", "arguments": {"run_id": RUN}}}]}
                else:
                    message = {"role": "assistant", "content": json.dumps({"status": "answered", "claims": [{
                        "kind": "trace_summary", "run_id": RUN, "receipt": "T1", "citations": ["E1", "E2", "E3"],
                    }]})}
                return {"message": message, "prompt_eval_count": 1, "eval_count": 1}

        result = run(f"For trace {RUN}, how many kernel events were recorded?", ToolChoosingModel(), TraceTransport(),
                     verify_claims=True)
        self.assertEqual(result["answer"]["claims"][0]["trace_metrics"],
                         [{"field": "kernel_events", "unit": "count", "value": 8}])

    def test_trace_metric_phrasing(self):
        for name, (question, expected) in PHRASING_CONTROLS.items():
            with self.subTest(phrasing=name):
                self.assertEqual(requested_measurements(question), expected)

    def test_trace_output_verbs_are_only_cues_in_request_positions(self):
        cases = {
            f"For profiler trace {RUN}, record the kernel event count.": ("kernel_events",),
            f"For trace {RUN} record the total kernel duration.": ("kernel_duration_sum_us",),
            f"Could you show the kernel event count for trace {RUN}?": ("kernel_events",),
            f"Trace {RUN}: return the kernel interval union.": ("kernel_union_us",),
            f"Display the gap time for trace {RUN}.": ("gaps_within_kernel_span_us",),
            f"For trace {RUN}, give the sum of kernel durations and union of kernel execution intervals.":
                ("kernel_duration_sum_us", "kernel_union_us"),
            f"For trace {RUN}, give the uncovered time inside the kernel span and kernel event count.":
                ("gaps_within_kernel_span_us", "kernel_events"),
            f"Explain the meaning of union of kernel execution intervals for trace {RUN}.": (),
            f"Retrieve the kernel event count from trace {RUN}.": ("kernel_events",),
            f"Trace {RUN}，请只记录 Kernel 事件数，不要区间并集。": ("kernel_events",),
            f"Trace {RUN}: record the kernel event count, excluding gap time.": ("kernel_events",),
            f"Trace {RUN}，请显示 Kernel 事件数和 SM 占用率。": ("kernel_events", "sm_occupancy"),
            f"The record of trace {RUN} contains the kernel event count.": (),
            f"Record of the kernel event count for trace {RUN}.": (),
            f"Trace {RUN}, record shows kernel events.": (),
            f"Trace {RUN}，记录显示 Kernel 事件数和区间并集。": (),
            f"Trace {RUN}，返回了 Kernel 事件数。": (),
            f"Could this trace {RUN} show SM occupancy?": (),
            f"Explain how to record the kernel event count for trace {RUN}.": (),
            f"Display the definition of SM occupancy for trace {RUN}.": (),
            f"For trace {RUN}, do not record the kernel event count.": (),
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(requested_trace_metrics(question), expected)

    def test_explicit_output_verb_preserves_a_typed_missing_field(self):
        result = run(f"Display the measured SM occupancy for trace {RUN}.", UnexpectedModel(), TraceTransport(),
                     required_sources={"experiment"}, verify_claims=True, grounded_diagnostics=True)
        self.assertTrue(checked_trace_refusal(result, RUN, ("sm_occupancy",)))
        self.assertEqual(result["tokens"], {"input": 0, "output": 0})

    def test_shorthand_requires_a_tool_receipt_for_each_requested_field(self):
        question, fields = PHRASING_CONTROLS["short-mixed"]
        result = run(question, UnexpectedModel(), TraceTransport(), verify_claims=True, grounded_diagnostics=True)
        self.assertTrue(checked_trace_refusal(result, OTHER, fields, original_trace_sha256="a" * 64))
        self.assertFalse(checked_trace_refusal(result, RUN, fields))
        self.assertFalse(checked_trace_refusal(result, OTHER, fields[:1]))

    def test_requested_measurements_exclude_caveats_and_explicit_negation(self):
        examples = {
            "Report kernel count, memory bandwidth and SM occupancy.": ("memory_bandwidth", "sm_occupancy"),
            "Could you quantify the host-side launch overhead?": ("host_launch_overhead",),
            "请给出 Kernel 区间并集和端到端 P95 延迟。": ("end_to_end_latency",),
            "GPU 平均功耗为多少？": ("gpu_power",),
            "Report kernel events, not SM occupancy.": (),
            "Without estimating end-to-end P95 latency, give the kernel interval union.": (),
            "Report kernel duration. Does their sum by itself measure end-to-end latency?": (),
            "Give kernel count. Can this trace identify the background process?": (),
            "不要报告峰值显存，只报告 Kernel 事件数。": (),
        }
        for question, expected in examples.items():
            with self.subTest(question=question):
                self.assertEqual(requested_measurements(question), expected)

    def test_successful_trace_receipt_supports_a_specific_missing_measurement(self):
        for sources, cohort in (({"experiment"}, LEGACY), (set(), None)):
            with self.subTest(required_sources=sources, cohort=cohort):
                result = run(QUESTION, UnexpectedModel(), TraceTransport(), required_sources=sources, cohort=cohort,
                             verify_claims=True, grounded_diagnostics=True)
                answer = result["answer"]
                self.assertEqual(answer["status"], "insufficient_evidence")
                self.assertEqual(answer["claims"], [])
                self.assertEqual(result["trace"][0]["result"]["status"], "ok")
                self.assertEqual(answer["refusal_evidence"]["run_id"], RUN)
                self.assertEqual(answer["refusal_evidence"]["missing_metrics"], ["sm_occupancy"])
                self.assertEqual(answer["refusal_evidence"]["original_trace_sha256"], "a" * 64)
                self.assertEqual(result["tokens"], {"input": 0, "output": 0})

    def test_another_runs_valid_claim_cannot_fill_the_requested_scope(self):
        class WrongRunModel:
            def chat(self, messages, tools, timeout):
                content = json.dumps({"status": "answered", "claims": [{
                    "kind": "trace_summary", "run_id": OTHER, "receipt": "T1", "citations": ["E1", "E2", "E3"],
                }]})
                return {"message": {"role": "assistant", "content": content}, "prompt_eval_count": 1, "eval_count": 1}

        def workflow():
            yield "summarize_trace", {"run_id": OTHER}

        result = run(QUESTION, WrongRunModel(), TraceTransport(), required_sources={"experiment"}, cohort=LEGACY,
                     verify_claims=True, workflow=workflow())
        self.assertEqual(result["answer"]["status"], "insufficient_evidence")
        self.assertNotIn("refusal_evidence", result["answer"])
        self.assertEqual(result["trace"][-1]["code"], "requested_trace_measurement_unverified")

    def test_typed_refusal_requires_the_evidenced_missing_metric(self):
        result = run(QUESTION, UnexpectedModel(), TraceTransport(), required_sources={"experiment"}, cohort=LEGACY,
                     verify_claims=True, grounded_diagnostics=True)
        label = Label(id="test", outcome="insufficient_evidence", reviewer_checks=["Match the registered measurement scope."],
                      trace_refusal={"run_id": RUN, "missing_metrics": ["sm_occupancy"], "original_trace_sha256": "a" * 64})
        self.assertTrue(score(label, result)["trace_refusal_evidence"])
        changed = deepcopy(result)
        changed["answer"]["refusal_evidence"]["missing_metrics"] = ["memory_bandwidth"]
        self.assertFalse(score(label, changed)["deterministic_gate"])
        changed = deepcopy(result)
        changed["trace"][0]["result"]["data"]["sm_occupancy"] = .3
        self.assertFalse(score(label, changed)["deterministic_gate"])
        changed = deepcopy(result)
        changed["answer"]["refusal_evidence"]["original_trace_sha256"] = "c" * 64
        changed["trace"][0]["result"]["data"]["original_trace_sha256"] = "c" * 64
        self.assertFalse(score(label, changed)["deterministic_gate"])
