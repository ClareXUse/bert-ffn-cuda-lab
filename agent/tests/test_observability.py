from copy import deepcopy
import json
import unittest

from agent.observability import ReplayError, replay
from agent.runtime_tools import ToolResult, failure


PRIVATE = "PRIVATE_STUB Bearer creds Z:/personal/private.json"


def replay_fixture():
    hit = ToolResult(status="ok", data={"excerpt": PRIVATE}, sources=[{
        "source_id": PRIVATE, "title": PRIVATE, "url": "https://private.example/data", "kind": "official_docs"}])
    return {"question": PRIVATE, "stop_reason": "answered", "elapsed_seconds": .4,
            "answer": {"status": "answered", "answer": PRIVATE, "citations": ["E1"]},
            "tool_calls": 2, "tokens": {"input": 23, "output": 7},
            "trace": [
                {"event": "model_error", "code": "model_timeout", "wall_seconds": .1, "attempt": 1},
                {"event": "model", "message": {"content": PRIVATE}, "attempt": 2, "prompt_eval_count": 23,
                 "eval_count": 7, "wall_seconds": .2, "context_bytes": 333},
                {"event": "tool", "name": "search_docs", "arguments": {"query": PRIVATE, "version": "99.1"},
                 "result": failure("source_version_missing", PRIVATE).model_dump(mode="json"), "elapsed_seconds": .01},
                {"event": "tool", "name": "search_docs", "effective_arguments": {"query": PRIVATE, "version": "2.7"},
                 "result": hit.model_dump(mode="json"), "reference_ids": ["E1"], "elapsed_seconds": .02},
            ]}


class ObservabilityTests(unittest.TestCase):
    def test_replay_counts_uses_saved_receipts_and_omits_raw_strings(self):
        output = replay(replay_fixture())
        self.assertEqual(output["metrics"], {"duration_ms": 400.0, "input_tokens": 23, "output_tokens": 7,
                                             "tool_calls": 2, "model_calls": 2, "model_retries": 1,
                                             "model_ms": 300.0, "tool_ms": 30.0})
        self.assertEqual(output["outcome"]["citations"], ["E1"])
        self.assertEqual(output["steps"][-1]["arguments"]["safe_parameters"]["version"], "2.7")
        self.assertEqual(output["steps"][1]["context_bytes"], 333)
        self.assertNotIn("PRIVATE_STUB", json.dumps(output))
        self.assertNotIn("private.example", json.dumps(output))

    def test_replay_refuses_corrupt_summaries(self):
        original = replay_fixture()
        for key, replacement in (("tool_calls", 8), ("tokens", {"input": 0, "output": 0})):
            with self.subTest(key=key), self.assertRaises(ReplayError):
                replay({**original, key: replacement})
        with self.assertRaises(ReplayError):
            result = deepcopy(original)
            result["trace"][-1]["reference_ids"] = ["E9"]
            replay(result)

    def test_replay_binds_first_serialized_receipt_and_rendered_claims(self):
        result = replay_fixture()
        result["claim_verification"] = True
        first = result["trace"][-1]
        result["answer"].update(references=[{"id": "E1", **first["result"]["sources"][0]}],
                                claims=[{"citations": ["E1"]}])
        later = deepcopy(first)
        later["result"]["sources"][0]["title"] = "Later title for same source ID"
        result["trace"].append(later)
        result["tool_calls"] += 1
        self.assertEqual(replay(result)["outcome"]["citations"], ["E1"])
        for field, bad in (("references", [{"id": "E1", **later["result"]["sources"][0]}]),
                           ("citations", []), ("claims", [{"citations": ["E2"]}]), ("claims", [])):
            with self.subTest(field=field), self.assertRaises(ReplayError):
                replay({**result, "answer": {**result["answer"], field: bad}})

    def test_stop_categories_keep_budgets_distinct_from_failed_tools(self):
        result = replay_fixture()
        result["trace"] = result["trace"][2:3]
        result["tool_calls"], result["tokens"] = 1, {"input": 0, "output": 0}
        result["answer"] = {"status": "insufficient_evidence", "citations": []}
        result["stop_reason"] = "insufficient_evidence"
        self.assertEqual(replay(result)["outcome"]["failure_category"], "wrong_version")
        result["stop_reason"] = "time_budget_exhausted"
        self.assertEqual(replay(result)["outcome"]["failure_category"], "budget_exhausted")

    def test_failed_call_cannot_be_terminal_after_matching_receipt(self):
        result = replay_fixture()
        first, later = result["trace"][-2:]
        first["result"] = failure("tool_timeout", PRIVATE).model_dump(mode="json")
        result["trace"], result["tokens"] = [first], {"input": 0, "output": 0}
        result["tool_calls"] = 1
        result["stop_reason"] = "tool_timeout"
        result["answer"] = {"status": "insufficient_evidence", "citations": [], "tool_failure": {
            "tool": "search_docs", "code": "tool_timeout", "trace_index": 0}}
        self.assertEqual(replay(result)["outcome"]["failure_category"], "timeout")

        first["effective_arguments"] = later["effective_arguments"]
        result["trace"].append(later)
        result["tool_calls"] = 2
        with self.assertRaisesRegex(ReplayError, "unresolved tool receipt"):
            replay(result)
