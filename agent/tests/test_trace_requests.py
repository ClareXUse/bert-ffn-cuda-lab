import json
import unittest
from copy import deepcopy

from agent.claim_verification import LEGACY, TRACE_ARTIFACTS
from agent.eval_freeze import Label
from agent.evaluate_answers import score
from agent.runtime import run
from agent.runtime_tools import ToolResult
from agent.trace_requests import checked_trace_refusal, requested_measurements


RUN = f"{LEGACY}/046-encoder-b1-s512-profile-w100-p0"
OTHER = f"{LEGACY}/048-encoder-b8-s32-profile-w100-p0"
QUESTION = f"Report the kernel event count and measured SM occupancy for trace {RUN}."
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


class TraceRequestTests(unittest.TestCase):
    def test_trace_metric_phrasing(self):
        for name, (question, expected) in PHRASING_CONTROLS.items():
            with self.subTest(phrasing=name):
                self.assertEqual(requested_measurements(question), expected)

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
