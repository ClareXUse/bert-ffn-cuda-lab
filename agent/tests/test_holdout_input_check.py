import json
import unittest

from agent.holdout_input_check import inspect_inputs


def question(case_id, text="How is this baseline measured?"):
    return {"id": case_id, "question": text, "leakage_groups": ["template:clock", "experiment:baseline"]}


def label(case_id):
    return {"id": case_id, "outcome": "insufficient_evidence", "reviewer_checks": ["Check that evidence is absent."]}


class HoldoutInputTests(unittest.TestCase):
    def inspect(self, questions, labels):
        return inspect_inputs(json.dumps(questions).encode(), json.dumps(labels).encode())

    def test_valid_pair_has_counts_only(self):
        self.assertEqual(self.inspect([question("one")], [label("one")]),
                         {"format_passed": True, "question_count": 1, "label_count": 1, "issues": []})

    def test_reads_both_files_and_redacts_unknown_keys_and_values(self):
        invalid_question = {**question("secret-case"), "sensitive-field": "sensitive-value"}
        invalid_label = {**label("secret-case"), "outcome": "sensitive-answer"}
        report = self.inspect([invalid_question], [invalid_label])
        self.assertFalse(report["format_passed"])
        self.assertEqual(report["issues"], [
            {"file": "questions", "row": 1, "path": ["<member>"], "code": "extra_forbidden"},
            {"file": "labels", "row": 1, "path": ["outcome"], "code": "literal_error"},
        ])
        serialized = json.dumps(report)
        for token in ("secret-case", "sensitive-field", "sensitive-value", "sensitive-answer", invalid_question["question"]):
            self.assertNotIn(token, serialized)

    def test_model_rule_and_nested_type_error_are_distinguishable(self):
        invalid = {**label("one"), "outcome": "answered", "source_ids": ["example"],
                   "numbers": [{"field": "relative_change_percent", "cohort": "private", "case": "private",
                                "warmup": 100, "value": "2.111111", "unit": "%"}]}
        nested = {**label("two"), "outcome": "answered", "source_ids": ["example"],
                  "trace_numbers": [{"run_id": "private/run", "field": "kernel_events", "unit": "secret", "value": 3}]}
        report = self.inspect([question("one"), question("two", "Which counts were captured?")], [invalid, nested])
        self.assertEqual(report["issues"], [
            {"file": "labels", "row": 1, "path": ["numbers", 0], "code": "relative_denominator_required"},
            {"file": "labels", "row": 2, "path": ["trace_numbers", 0, "unit"], "code": "literal_error"},
        ])

    def test_unmatched_ids_and_normalized_duplicates_report_rows(self):
        report = self.inspect([question("one"), question("one", "Ｈow is this baseline measured?!"), question("two", " … ")],
                              [label("one"), label("unmatched")])
        self.assertFalse(report["format_passed"])
        self.assertEqual(report["issues"], [
            {"file":"questions", "row":1, "path":["id"], "code":"duplicate_id", "related_rows":[2]},
            {"file":"questions", "row":3, "path":["id"], "code":"label_missing"},
            {"file":"labels", "row":2, "path":["id"], "code":"question_missing"},
            {"file":"questions", "row":1, "path":["question"], "code":"duplicate_normalized_question", "related_rows":[2]},
            {"file":"questions", "row":3, "path":["question"], "code":"empty_normalized_question", "related_rows":[]},
        ])

    def test_json_position_and_second_file_error_are_retained(self):
        report = inspect_inputs(b'[\n{"question":"secret-value"\n', b'{}')
        syntax, wrong_type = report["issues"]
        self.assertEqual(syntax["code"], "json_invalid")
        self.assertEqual((syntax["line"], syntax["column"]), (3, 1))
        self.assertEqual(wrong_type["code"], "list_type")
        self.assertNotIn("secret-value", json.dumps(report))
