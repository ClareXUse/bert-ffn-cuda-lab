import json
from pathlib import Path
import tempfile
import unittest

from fault_diagnosis.data_audit import (ENGINES, audit, connected_groups, inspect_case,
                                       parse_root_causes, select_pilot)


class DataBoundaries(unittest.TestCase):
    def row(self, **changes):
        row = dict(id='org/repo#1', source_url='https://github.com/org/repo/issues/1',
                   review_stratum='test', download_status='downloaded', title='CUDA crash',
                   body='RuntimeError: CUDA illegal memory access',
                   root_cause_original='Implementation@@Configuration@@Implementation')
        return dict(row, **changes)

    def test_multilabel_is_set_not_combination_class(self):
        self.assertEqual(parse_root_causes(' A @@ B @@ A '), ['A', 'B'])

    def test_clean_looking_text_cannot_auto_approve(self):
        checked = inspect_case(self.row(body_history_verified=True, rights_status='reviewed'))
        self.assertFalse(checked['training_approved'])
        self.assertEqual(checked['state'], 'pending')

    def test_target_text_never_enters_input_hash(self):
        a = inspect_case(self.row(target_text='The fix is in PR #123'))
        b = inspect_case(self.row(target_text='A completely different answer'))
        self.assertEqual(a['input_sha256'], b['input_sha256'])
        self.assertEqual(a['input_chars'], b['input_chars'])

    def test_solution_and_partial_comments_are_flagged(self):
        row = inspect_case(self.row(body='CUDA crash\n## Solution\nUpgrade now', comments_complete=False))
        self.assertIn('possible_answer_in_input', row['quality_flags'])
        self.assertIn('incomplete_target_discussion', row['quality_flags'])
        self.assertIn('initial_body_unverified', row['quality_flags'])

    def test_link_transitivity_and_shared_external_fix(self):
        rows = [dict(id='a#1', input_sha256='a', related_problem_ids=['fix#9']),
                dict(id='b#2', input_sha256='b', related_problem_ids=['fix#9']),
                dict(id='c#3', input_sha256='b', related_problem_ids=[]),
                dict(id='d#4', input_sha256='d', related_problem_ids=[])]
        self.assertEqual(connected_groups(rows), [['a#1', 'b#2', 'c#3'], ['d#4']])

    def test_bare_links_and_renamed_repositories_are_grouped(self):
        row = inspect_case(self.row(id='ggml-org/llama.cpp#1',
                                   target_text='Duplicate #2; fixed https://github.com/ggerganov/llama.cpp/pull/3'))
        self.assertEqual(row['related_problem_ids'], ['ggml-org/llama.cpp#2', 'ggml-org/llama.cpp#3'])

    def test_empty_failed_inputs_do_not_form_duplicate_family(self):
        rows = [inspect_case(self.row(id=f'org/repo#{i}', title='', body='', download_status='failed')) for i in (1, 2)]
        self.assertEqual(len(connected_groups(rows)), 2)

    def test_potential_fix_heading_is_not_missed(self):
        self.assertIn('possible_answer_in_input', inspect_case(self.row(body='CUDA output\n## Potential fix\npatch'))['quality_flags'])

    def test_selection_is_order_invariant_and_balanced(self):
        rows = [dict(id=e + '#' + str(n), source='LLM-Inference-Bugs') for e in ENGINES for n in range(20)]
        rows += [dict(id=f'so-{tag}-{n}', source='StackOverflow-GPU', source_url='https://stackoverflow.com/' + tag)
                 for tag in ('pytorch', 'cuda') for n in range(20)]
        self.assertEqual(select_pilot(rows), select_pilot(list(reversed(rows))))
        self.assertEqual(len(select_pilot(rows)), 100)
        with self.assertRaises(ValueError):
            select_pilot(rows + [rows[0]])

    def test_audit_blocks_split_and_preserves_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = audit([self.row(download_status='failed')], directory)
            self.assertEqual(summary['download_status'], {'failed': 1})
            split = json.loads((Path(directory) / 'split_manifest.json').read_text())
            self.assertEqual(split['train'], [])
            self.assertEqual(split['test'], [])
            self.assertFalse(split['training_approved'])


if __name__ == '__main__':
    unittest.main()
