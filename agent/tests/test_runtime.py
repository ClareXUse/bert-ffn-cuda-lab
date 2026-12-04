import json
from pathlib import Path
import sys
import unittest
from zipfile import ZipFile

from agent.ollama_local import ModelFailure
from agent.claim_verification import CONTROLLED, LEGACY, TRACE_ARTIFACTS
from agent.eval_freeze import Label
from agent.evaluate_answers import score
from agent.runtime import Budget, ToolTransport, parse_answer, run
from agent.runtime_tools import Source, ToolResult, failure, validate_call


def invoke(name, arguments):
    return {"tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


class ScriptedModel:
    def __init__(self, *messages):
        self.replies = iter(messages)

    def chat(self, messages, definitions, timeout):
        value = next(self.replies)
        if isinstance(value, Exception):
            raise value
        return {"message": {"role": "assistant", **value}, "prompt_eval_count": 6, "eval_count": 3}


class RecordTools:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []

    def invoke(self, name, arguments, timeout):
        self.calls.append((name, arguments))
        return next(self.replies)


class RuntimeTests(unittest.TestCase):
    def test_p95_question_cannot_be_completed_by_p50_or_a_different_latency_basis(self):
        raw = (Path(__file__).resolve().parents[1] / "p33-evidence/qwen.json").read_bytes()
        saved = json.loads(raw)
        event = next(row for row in saved["trace"] if row.get("name") == "compare_runs")
        summary = saved["answer"]["claims"][0]["claim"]
        call = invoke("compare_runs", event["arguments"])
        for question, proposed in (("Compare eager and Graph GPU Event P95.", summary),
                                   ("What is eager GPU Event P95?", summary),
                                   ("Compare eager and Graph wall-clock P95.", {**summary, "percentiles": ["p95"]}),
                                   ("Compare eager and Graph P50 and P95.", {**summary, "percentiles": ["p95"]})):
            with self.subTest(question=question):
                model = ScriptedModel(call, {"content": json.dumps({"status": "answered", "claims": [
                    {**proposed, "receipt": "T1"}]})})
                result = run(question, model, RecordTools(ToolResult.model_validate(event["result"])), verify_claims=True)
                self.assertEqual(result["stop_reason"], "insufficient_evidence")
                self.assertEqual(result["trace"][-1]["code"], "timing_percentiles_unverified")

    def test_natural_language_cohort_guards_unstructured_requests_and_declared_conflicts(self):
        question = f"What is the recorded P50 in cohort {CONTROLLED}?"
        wrong = invoke("compare_runs", {"baseline_id": LEGACY + "/old-a", "treatment_id": LEGACY + "/old-b"})
        model = ScriptedModel(wrong, {"content": '{"status":"insufficient_evidence","claims":[]}'})
        tools = RecordTools()
        result = run(question, model, tools, verify_claims=True)
        self.assertEqual(result["cohort"], CONTROLLED)
        self.assertEqual(result["answer"]["status"], "insufficient_evidence")
        self.assertEqual(next(e for e in result["trace"] if e["event"] == "tool")["result"]["error"]["code"],
                         "cohort_mismatch")
        self.assertEqual(tools.calls, [])
        conflict = run(question, ScriptedModel(), tools, verify_claims=True, cohort=LEGACY)
        self.assertEqual(conflict["stop_reason"], "insufficient_evidence")
        self.assertEqual(conflict["trace"], [{"event": "answer_check", "code": "requested_cohort_conflict", "scope_receipt_version": 1}])

    def test_trace_document_answer_checks_both_receipts_and_the_document_excerpt(self):
        root = Path(__file__).resolve().parents[1] / "p21-evidence/candidate"
        with ZipFile(root / "receipts.zip") as archive:
            trace_result, doc_result = [
                json.loads(archive.read(f"{case}.agent_bound_comparisons.json"))["result"]
                for case in ("trace-large-encoder-cumulative", "docs-profiler-export")
            ]
        profile = next(e for e in trace_result["trace"] if e["event"] == "tool")
        docs = next(e for e in doc_result["trace"] if e["event"] == "tool")
        run_id = profile["arguments"]["run_id"]
        q = f"For trace {run_id}, give the kernel count and explain PyTorch 2.7 export_chrome_trace."
        for tampered in (False, True):
            with self.subTest(tampered=tampered):
                view = ToolResult.model_validate(docs["result"])
                if tampered:
                    for row in view.data:
                        row["excerpt"] = "Unverified text"
                tools = RecordTools(ToolResult.model_validate(profile["result"]), view)
                model = ScriptedModel(*([] if tampered else [
                    {"content": '{"status":"answered","selected":["C1","C2"]}'}
                ]))
                result = run(q, model, tools, required_sources=["experiment", "official_docs"],
                             docs_version="2.7", verify_claims=True, bind_trace_docs=True)
                self.assertEqual([name for name, _ in tools.calls], ["summarize_trace", "search_docs"])
                self.assertEqual(result["stop_reason"], "insufficient_evidence" if tampered else "answered")
                references = result["answer"]["references"]
                self.assertEqual({r["kind"] for r in references}, set() if tampered else {"experiment", "official_docs"})

    def test_trace_document_missing_trace_stops_before_unrelated_lookup(self):
        run_id = f"{LEGACY}/045-encoder-b1-s512-precision-w100-p0"
        question = f"For profiler trace {run_id}, give kernel counts and PyTorch 2.7 export_chrome_trace behavior."
        tools = RecordTools(failure("evidence_unavailable", "Unregistered trace"))
        result = run(question, ScriptedModel(), tools, required_sources=["experiment", "official_docs"],
                     verify_claims=True, bind_trace_docs=True)
        self.assertEqual(tools.calls, [("summarize_trace", {"run_id": run_id})])
        self.assertEqual(result["answer"]["refusal_evidence"],
                         {"trace_index": 0, "tool": "summarize_trace", "code": "evidence_unavailable",
                          "run_id": run_id})
        self.assertEqual(result["answer"]["references"], [])

    def test_joint_trace_requires_a_verified_receipt_and_selection_for_each_fact(self):
        from agent.eval_freeze import Case
        from agent.evaluate_answers import run_case

        saved = Path(__file__).resolve().parents[1] / "p21-evidence/candidate/receipts.zip"
        with ZipFile(saved) as archive:
            events = [next(event for event in json.loads(archive.read(f"{key}.agent_bound_comparisons.json"))
                           ["result"]["trace"] if event["event"] == "tool") for key in (
                "trace-large-encoder-cumulative", "docs-profiler-export", "docs-profiler-shapes-cost"
            )]
        run_id = events[0]["arguments"]["run_id"]
        case = Case(id="multiple-docs", docs_version="2.7",
                    leakage_groups=["template:test-multiple-docs", "document:profiler-record-shapes-overhead"],
                    required_sources=["experiment", "official_docs"],
                    question=f"For trace {run_id}, give the kernel count and explain PyTorch 2.7 "
                             "export_chrome_trace output and record_shapes overhead.")
        incomplete = {"content": '{"status":"answered","selected":["C1","C2"]}'}
        complete = {"content": '{"status":"answered","selected":["C1","C2","C3"]}'}
        for arm in ("agent_trace_documents", "workflow_registered_candidates"):
            for proof in ("verified", "missing_version", "wrong_excerpt"):
                with self.subTest(arm=arm, proof=proof):
                    views = [ToolResult.model_validate(event["result"]) for event in events]
                    if proof == "missing_version":
                        views[-1] = failure("source_version_missing", "No exact-version document")
                    elif proof == "wrong_excerpt":
                        for row in views[-1].data:
                            row["excerpt"] = "Unverified text"
                    tools = RecordTools(*views)
                    model = ScriptedModel(*([incomplete, complete] if proof == "verified" else []))
                    result = run_case(case, arm, model, tools, None)
                    self.assertEqual([name for name, _ in tools.calls], ["summarize_trace", "search_docs", "search_docs"])
                    self.assertEqual({args["version"] for _, args in tools.calls[1:]}, {"2.7"})
                    if proof != "verified":
                        self.assertEqual(result["stop_reason"], "insufficient_evidence")
                        self.assertFalse(result["answer"]["claims"])
                        if proof == "missing_version":
                            self.assertEqual(result["answer"]["refusal_evidence"]["trace_index"], 2)
                    else:
                        self.assertEqual(result["stop_reason"], "answered")
                        self.assertIn("trace_document_selection_incomplete", [row.get("code") for row in result["trace"]])
                        self.assertEqual({row["claim"].get("fact") for row in result["answer"]["claims"]},
                                         {None, "profiler_export_trace", "profiler_record_shapes_overhead"})

    def test_joint_trace_requires_budget_and_unambiguous_version_and_fact_scope(self):
        from agent.trace_documents import profile_documentation

        question = (f"For trace {LEGACY}/046-encoder-b1-s512-profile-w100-p0, give the kernel count and "
                    "explain PyTorch 2.7 export_chrome_trace and record_shapes.")
        scope = {"cohort": LEGACY, "version": "2.7", "sources": {"experiment", "official_docs"},
                 "allowed": {"summarize_trace", "search_docs"}}
        self.assertIsNotNone(profile_documentation(question, budget=3, **scope))
        self.assertIsNone(profile_documentation(question, budget=2, **scope))
        self.assertIsNone(profile_documentation(question + " Compare PyTorch 2.5.", budget=3, **scope))
        self.assertIsNone(profile_documentation(question.replace("and record_shapes.", ". Do not explain record_shapes."),
                                                budget=3, **scope))

    def test_explicit_comparison_keeps_named_roles_and_binds_negative_receipt(self):
        eager = f"{LEGACY}/003-ffn-b8-s512-eager-w10-p2"
        graph = f"{LEGACY}/001-ffn-b8-s512-graph-w100-p1"
        # Treatment is named first, so text order cannot determine tool argument roles.
        question = f"Compare treatment: {graph} with baseline: {eager}. Give the signed P50 change if comparable."
        for error in ("config_conflict", "unknown_run"):
            with self.subTest(error=error):
                tools = RecordTools(failure(error, "Fixture"))
                result = run(question, ScriptedModel(), tools, cohort=LEGACY, required_sources=["experiment"],
                             verify_claims=True, bind_explicit_runs=True)
                expected = {"baseline_id": eager, "treatment_id": graph}
                self.assertEqual(tools.calls, [("compare_runs", {**expected, "unit": "ms"})])
                self.assertEqual(result["answer"]["refusal_evidence"],
                                 {**expected, "tool": "compare_runs", "trace_index": 0, "code": error})
                self.assertEqual(result["tokens"], {"input": 0, "output": 0})

    def test_explicit_comparison_does_not_infer_roles_or_override_scope(self):
        from agent.scoped_evidence import exact_comparison

        a = f"{LEGACY}/003-ffn-b8-s512-eager-w10-p2"
        b = f"{CONTROLLED}/001-ffn-b8-s512-graph-w100-p0"
        request = f"Compare P50, with {a} as baseline and {b} as treatment."
        options = {"sources": {"experiment"}, "allowed": {"compare_runs"}}
        self.assertIsNotNone(exact_comparison(request, None, **options))
        self.assertIsNone(exact_comparison(request, LEGACY, **options))
        self.assertIsNone(exact_comparison(f"Compare P50 for {a} and {b}.", None, **options))
        self.assertEqual(exact_comparison(request + " Also compare P95.", None, **options).percentiles, ("p50", "p95"))
        self.assertIsNone(exact_comparison(request + " Also compare P99.", None, **options))

    def test_rejected_documentation_citation_refocuses_when_budget_allows(self):
        root = Path(__file__).resolve().parents[1] / "p19-evidence"
        failed = json.loads((root / "evaluation-smoke/docs-profiler-activity-selection.agent_grounded.json")
                            .read_bytes())["result"]
        original = next(event for event in failed["trace"] if event["event"] == "tool")
        with ZipFile(root / "baseline/receipts.zip") as archive:
            successful = json.loads(archive.read("007-docs-profiler-activity-selection.json"))["result"]
        valid = next(event for event in successful["trace"] if event["event"] == "tool")["result"]

        first = ToolResult.model_validate(original["result"])
        third = ToolResult.model_validate(valid)
        expanded = ToolResult(status="ok", data=[*first.data, third.data[1]],
                              sources=[*first.sources, third.sources[1]])
        claim = {"kind": "documentation", "fact": "profiler_activity_selection", "version": "2.7"}

        def answer(citation):
            return {"content": json.dumps({"status": "answered", "claims": [{**claim, "citations": [citation]}]})}

        for budget, enabled, replies, expected in (
            (Budget(max_tools=2), True, [answer("E1")], "answered"),
            (Budget(max_tools=1), True, [answer("E1")] * 3, "claim_verification_failed"),
            (Budget(max_tools=2), False, [answer("E1")] * 3, "claim_verification_failed"),
        ):
            with self.subTest(max_tools=budget.max_tools, enabled=enabled):
                tools = RecordTools(first, expanded)
                model = ScriptedModel(invoke("search_docs", original["arguments"]), *replies)
                result = run(failed["question"], model, tools, budget=budget, docs_version="2.7",
                             required_sources=["official_docs"], verify_claims=True, recover_docs=enabled)
                effective = original["effective_arguments"]
                self.assertEqual(tools.calls[0], ("search_docs", effective))
                self.assertEqual(result["stop_reason"], expected)
                if expected == "answered":
                    self.assertEqual(tools.calls[1:], [("search_docs", {**effective, "query": "ProfilerActivity activities CPU CUDA", "limit": 3})])
                    self.assertEqual(result["answer"]["references"][0]["source_id"], expanded.sources[-1].source_id)
                else:
                    self.assertEqual(len(tools.calls), 1)

    def test_cross_protocol_refusal_requires_the_bound_conflict_receipt(self):
        shape = "encoder-b1-s128-fp16"
        first, second = f"{LEGACY}/eager", f"{CONTROLLED}/graph"
        entries = [
            ToolResult(status="ok", data={"matches": 1, "runs": [
                {"id": run_id, "case": shape, "warmup": 100, "mode": mode, "protocol": protocol},
            ]})
            for run_id, mode, protocol in [(first, "eager", "legacy"), (second, "graph", "controlled")]
        ]
        label = Label.model_validate({"id": "conflict", "outcome": "insufficient_evidence",
            "reviewer_checks": ["Check the exact pair."], "refusal_receipts": [
                {"tool": "compare_runs", "error": "config_conflict",
                 "arguments": {"baseline_id": [first], "treatment_id": [second]}},
            ]})
        question = "Round 2 eager encoder B1/S128 FP16 W100 versus P00 Graph encoder B1/S128 FP16 W100. Compare speedup."
        tools = RecordTools(*entries, failure("config_conflict", "Different comparison fields: protocol"))
        result = run(question, ScriptedModel(), tools, required_sources=["experiment"],
                     verify_claims=True, grounded_diagnostics=True)
        self.assertEqual([name for name, _ in tools.calls], ["list_runs", "list_runs", "compare_runs"])
        self.assertEqual(result["answer"]["refusal_evidence"]["baseline_id"], first)
        self.assertTrue(score(label, result)["deterministic_gate"])
        label.refusal_receipts[0].arguments["baseline_id"] = [second]
        self.assertFalse(score(label, result)["deterministic_gate"])

    def test_trace_summary_binds_microseconds_to_checked_sources(self):
        run_id = f"{LEGACY}/046-encoder-b1-s512-profile-w100-p0"
        sources = [Source(source_id=f"{run_id}/{file}", url=f"https://example.test/{file}",
                          title=file, sha256="a" * 64, kind="experiment") for file in TRACE_ARTIFACTS]
        output = ToolResult(status="ok", sources=sources, data={
            "unit": "microseconds", "original_trace_sha256": "b" * 64, "kernel_events": 8,
            "kernel_duration_sum_us": 12.5, "kernel_union_us": 11.5, "gaps_within_kernel_span_us": 1.5,
        })
        tools = RecordTools(output)
        question = f"Summarize the kernel interval metrics in profiler run {run_id}."
        result = run(question, ScriptedModel({"content": '{"status":"answered","selected":["C1"]}'}), tools,
                     required_sources=["experiment"], verify_claims=True, grounded_diagnostics=True)
        self.assertEqual(tools.calls, [("summarize_trace", {"run_id": run_id})])
        self.assertEqual(result["answer"]["claims"][0]["trace_metrics"][2],
                         {"field": "kernel_union_us", "value": 11.5, "unit": "us"})
        self.assertEqual(len(result["answer"]["references"]), 3)
        tools = RecordTools(ToolResult(status="ok", sources=sources[:1], data=output.data))
        result = run(question, ScriptedModel(), tools, required_sources=["experiment"],
                     verify_claims=True, grounded_diagnostics=True)
        self.assertEqual(result["stop_reason"], "insufficient_evidence")
        self.assertEqual(result["answer"]["references"], [])
    def test_scoped_comparison_with_missing_mode_does_not_search_a_different_warmup(self):
        listing = ToolResult(status="ok", data={"matches": 1, "runs": [
            {"id": f"{LEGACY}/eager", "case": "ffn-b1-s128", "warmup": 10,
             "mode": "eager", "protocol": "round02-legacy"},
        ]})
        tools = RecordTools(listing)
        result = run("Compare FFN B1/S128 eager and Graph P50 at warmup 10.", ScriptedModel(), tools,
                     cohort=LEGACY, required_sources=["experiment"], verify_claims=True, scoped_experiments=True)
        self.assertEqual(result["stop_reason"], "insufficient_evidence")
        self.assertEqual(result["answer"]["citations"], [])
        self.assertEqual(len(tools.calls), 1)
        self.assertEqual(tools.calls[0][1]["warmup"], 10)

    def test_model_can_correct_unknown_parameter_and_ground_answer(self):
        model = ScriptedModel(invoke("search_docs", {"query": "CUDA", "path": "../private"}),
                              invoke("search_docs", {"query": "CUDA Graph", "version": "2.7"}),
                              {"content": '{"status":"answered","answer":"Supported.","citations":["E1"]}'})
        evidence = Source(source_id="chunk", url="https://docs.pytorch.org/docs/2.7/notes/cuda.html#why-cuda-graphs",
                          title="Why CUDA Graphs", kind="official_docs")
        tools = RecordTools(ToolResult(status="ok", data={"excerpt": "test"}, sources=[evidence]))
        result = run("How does replay work?", model, tools)
        self.assertEqual(result["stop_reason"], "answered")
        self.assertEqual(result["answer"]["references"][0]["url"], str(evidence.url))
        self.assertEqual(len(tools.calls), 1)
        self.assertEqual(result["trace"][1]["result"]["error"]["code"], "invalid_arguments")

    def test_missing_result_does_not_reexecute_duplicate(self):
        call = invoke("get_evidence", {"evidence_id": "missing"})
        tools = RecordTools(failure("unknown_evidence", "missing"))
        result = run("Find evidence", ScriptedModel(call, call), tools)
        self.assertEqual(result["stop_reason"], "no_new_evidence")
        self.assertEqual(len(tools.calls), 1)
        self.assertEqual(result["answer"]["citations"], [])

    def test_tool_and_answer_schema_reject_invented_references(self):
        self.assertEqual(validate_call("shell", {}).error.code, "unknown_tool")
        with self.assertRaises(ValueError):
            parse_answer('{"status":"answered","answer":"claim","citations":["E99"]}', {})

    def test_worker_timeout_is_bounded(self):
        cmd = [sys.executable, "-c", "import time; time.sleep(6)"]
        result = ToolTransport._execute(cmd, {}, .12)
        self.assertEqual(result.error.code, "tool_timeout")
        self.assertEqual(result.sources, [])

    def test_transient_model_retries_are_bounded(self):
        fail = ModelFailure("model_unavailable", "test", retryable=True)
        result = run("Look up CUDA", ScriptedModel(fail, fail), RecordTools(),
                     budget=Budget(model_retries=1))
        self.assertEqual(result["stop_reason"], "model_unavailable")
        self.assertEqual(len(result["trace"]), 2)

    def test_tool_budget_blocks_extra_calls_from_same_message(self):
        a = invoke("search_docs", {"query": "first"})["tool_calls"][0]
        b = invoke("search_docs", {"query": "second"})["tool_calls"][0]
        tools = RecordTools(failure("no_match", "test"))
        result = run("Find evidence", ScriptedModel({"tool_calls": [a, b]}), tools,
                     budget=Budget(max_tools=1))
        self.assertEqual(result["stop_reason"], "tool_budget_exhausted")
        self.assertEqual(len(tools.calls), 1)

    def test_combined_answer_reopens_retrieval_if_a_requested_source_is_missing(self):
        docs = Source(source_id="doc", url="https://docs.pytorch.org/docs/2.7/notes/cuda.html",
                      title="CUDA", kind="official_docs")
        code = Source(source_id="code", url="https://github.com/example/repository",
                      title="Corresponding code", kind="code")
        transport = RecordTools(ToolResult(status="ok", data={"text": "docs"}, sources=[docs]),
                                ToolResult(status="ok", data={"text": "code"}, sources=[code]))
        model = ScriptedModel(invoke("search_docs", {"query": "CUDA"}),
                              {"content": '{"status":"answered","answer":"Partial.","citations":["E1"]}'},
                              invoke("search_code", {"run_id": "registered", "query": "CUDA"}),
                              {"content": '{"status":"answered","answer":"Both.","citations":["E1","E2"]}'})
        result = run("Compare docs and code", model, transport, required_sources=["official_docs", "code"])
        self.assertEqual(result["stop_reason"], "answered")
        self.assertEqual([e["kinds"] for e in result["trace"] if e["event"] == "answer_check"], [["code"]])

    def test_cohort_lock_prevents_executing_tools_on_other_runs(self):
        transport = RecordTools(ToolResult(status="ok", data={"runs": []}))
        model = ScriptedModel(invoke("get_run_config", {"run_id": "p00/actual"}),
                              invoke("list_runs", {}),
                              {"content": '{"status":"insufficient_evidence","answer":"No matching runs.","citations":[]}'})
        result = run("Look up only the legacy cohort", model, transport, cohort="legacy")
        self.assertEqual(result["trace"][1]["result"]["error"]["code"], "cohort_mismatch")
        self.assertEqual(transport.calls[0][1]["cohort"], "legacy")
        self.assertEqual(len(transport.calls), 1)
