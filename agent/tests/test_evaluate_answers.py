import json
import unittest

from agent.claim_verification import CONTROLLED, LEGACY
from agent.eval_freeze import Case, NumberTarget
from agent.evaluate_answers import fixed_workflow, matched_number
from agent.registered_workflow import registered_workflow
from agent.runtime import run
from agent.runtime_tools import ToolResult, failure


class Transport:
    def __init__(self):
        self.calls = []

    def invoke(self, name, arguments, timeout):
        self.calls.append(name)
        return ToolResult(status="ok", data={"retrieved": True}, sources=[{
            "source_id": "example", "url": "https://example.com/a", "title": "Evidence", "kind": "official_docs"}])


class Model:
    def __init__(self, *messages):
        self.requests = []
        self.messages = iter(messages)

    def chat(self, messages, tools, timeout):
        self.requests.append((list(messages), tools))
        return {"message": next(self.messages), "prompt_eval_count": 1, "eval_count": 1}


def answer(status, evidence=()):
    return {"role": "assistant", "content": json.dumps({"status": status, "answer": "test answer",
                                                       "citations": list(evidence)})}


class EvaluationTests(unittest.TestCase):
    def test_fixed_document_workflow_provides_evidence_before_first_model_call(self):
        case = Case(id="test", question="Graph replay?", leakage_groups=["template:definition", "document:graph"],
                    docs_version="2.7", required_sources=["official_docs"])
        model = Model(answer("answered", ["E1"]))
        transport = Transport()
        result = run(case.question, model, transport, workflow=fixed_workflow(case, False), docs_version="2.7")
        self.assertEqual(result["stop_reason"], "answered")
        self.assertEqual(transport.calls, ["search_docs"])
        self.assertEqual(result["trace"][0]["event"], "tool")
        self.assertEqual(result["trace"][0]["arguments"]["version"], "2.7")
        messages, tools = model.requests[0]
        self.assertEqual(tools, [])
        self.assertIn("Retrieved evidence JSON", messages[-1]["content"])

    def test_disabled_dynamic_tool_is_rejected_before_transport(self):
        attempt = {"role": "assistant", "tool_calls": [
            {"function": {"name": "search_code", "arguments": {"query": "something", "run_id": "example"}}}]}
        model = Model(attempt, answer("insufficient_evidence"))
        transport = Transport()
        result = run("Check code", model, transport, tool_names={"search_docs"})
        self.assertEqual([item["function"]["name"] for item in model.requests[0][1]], ["search_docs"])
        self.assertEqual(transport.calls, [])
        failure = next(e for e in result["trace"] if e["event"] == "tool")
        self.assertEqual(failure["result"]["error"]["code"], "tool_disallowed")

    def test_guided_workflow_keeps_dynamic_tools_available_after_prefetch(self):
        case = Case(id="test", question="Graph replay?", leakage_groups=["template:definition", "document:graph"],
                    docs_version="2.7", required_sources=["official_docs"])
        attempt = {"role": "assistant", "tool_calls": [
            {"function": {"name": "list_runs", "arguments": {}}}]}
        model = Model(attempt, answer("answered", ["E1"]))
        transport = Transport()
        result = run(case.question, model, transport, workflow=fixed_workflow(case, False), guided=True)
        self.assertEqual(result["stop_reason"], "answered")
        self.assertEqual(transport.calls, ["search_docs", "list_runs"])
        first, second = model.requests
        self.assertTrue(first[1])
        self.assertEqual(first[0][-1]["role"], "user")
        self.assertEqual(second[0][-1]["role"], "tool")

    def test_fixed_experiment_matches_modes_at_same_warmup(self):
        case = Case(id="test", question="Compare FFN B8/S512, 100 次预热, relative difference",
                    leakage_groups=["template:confirmation", "experiment:ffn"], cohort="sample",
                    required_sources=["experiment"])
        route = fixed_workflow(case, True)
        self.assertEqual(next(route), ("list_runs", {"cohort": "sample", "case": "ffn-b8-s512", "warmup": 100}))
        listing = ToolResult(status="ok", data={"runs": [{"id": "old", "mode": "graph", "warmup": 10},
            {"id": "graph", "mode": "graph", "warmup": 100}, {"id": "base", "mode": "eager", "warmup": 100}]})
        self.assertEqual(route.send(listing), ("compare_runs", {"baseline_id": "base", "treatment_id": "graph"}))

    def test_registered_workflow_keeps_explicit_trace_and_doc_version(self):
        target = f"{LEGACY}/046-encoder-b1-s512-profile-w100-p0"
        case = Case(id="trace", question=f"For trace {target}, read PyTorch 2.5 export_chrome_trace.",
                    docs_version="2.5", required_sources=["experiment", "official_docs"],
                    leakage_groups=["template:doc-with-trace", "experiment:trace"])
        route = registered_workflow(case, 8)
        self.assertEqual(next(route), ("summarize_trace", {"run_id": target}))
        docs, args = route.send(ToolResult(status="ok", data={"kernel_events": 1}))
        self.assertEqual((docs, args["version"], args["kind"]), ("search_docs", "2.5", "official_docs"))
        with self.assertRaises(StopIteration):
            route.send(failure("source_version_missing", "The specified version is unavailable"))

        route = registered_workflow(case, 8)
        next(route)
        with self.assertRaises(StopIteration):
            route.send(failure("evidence_unavailable", "No registered trace for this run"))

    def test_registered_workflow_retrieves_code_bound_to_matching_runs(self):
        eligible = Case(id="protocol", question="For P00 FFN B8/S512 W100, locate capture and sampling in code.",
                        cohort=CONTROLLED, required_sources=["experiment", "code"],
                        leakage_groups=["template:code-protocol", "experiment:ffn"])
        route = registered_workflow(eligible, 8)
        name, filters = next(route)
        self.assertEqual((name, filters["shape"], filters["warmup"]), ("list_runs", "ffn-b8-s512", 100))
        runs = [{"id": f"{CONTROLLED}/{mode}", "mode": mode, "case": "ffn-b8-s512",
                 "warmup": 100, "protocol": "p00-controlled-v1"} for mode in ("eager", "graph")]
        listing = ToolResult(status="ok", data={"runs": runs, "matches": 2})
        followup = [route.send(listing), next(route), next(route)]
        self.assertEqual([name for name, _ in followup], ["get_run_config", "get_run_config", "search_code"])
        self.assertEqual(followup[-1][1]["run_id"], runs[1]["id"])
        truncated = registered_workflow(eligible, 8)
        next(truncated)
        with self.assertRaises(StopIteration):
            truncated.send(ToolResult(status="ok", data={"runs": runs, "matches": 3}))

    def test_numeric_scoring_records_the_denominator_failure_separately(self):
        expected = NumberTarget(field="relative_change_percent", cohort="sample", case="ffn", warmup=100,
                                value="-52.1255000", unit="%", denominator_ms="2.7200000")
        item = {**expected.model_dump(), "display": "-52.126", "denominator_ms": "1.31"}
        self.assertEqual(matched_number(expected, [item]),
                         {"field": "relative_change_percent", "value": True, "unit": True, "denominator": False})
