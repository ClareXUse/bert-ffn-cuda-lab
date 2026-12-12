import copy
import unittest

from fault_diagnosis.cross_source_graph import extend_graph


def gh(key, body=''):
    return dict(id=key, body=body, comments=[])


def so(number, body='', answer='', revision=''):
    return dict(id='so-' + str(number), status='downloaded',
                question=dict(question_id=number, body=body),
                answers=[dict(answer_id=number + 100, question_id=number, body=answer)],
                question_revisions=[dict(body=revision)], comments={})


def prior(keys, status='quarantined'):
    return {key: dict(group='original', status=status, family_members=sorted(keys),
                      exposed_members=keys[:1] if status == 'quarantined' else [],
                      prior_splits=['test'] if status == 'quarantined' else ['train']) for key in keys}


class CrossSourceTests(unittest.TestCase):
    def test_answer_and_old_revision_propagate_quarantine_across_sources(self):
        old = prior(['a/b#1', 'a/b#2'])
        gh_rows = [gh('a/b#1', 'https://stackoverflow.com/a/110'), gh('a/b#2')]
        threads = [so(10, answer='https://stackoverflow.com/q/20'),
                   so(20, revision='https://github.com/c/d/issues/3'), so(30)]
        result = extend_graph(gh_rows + [gh('c/d#3')], threads, old)
        graph = result['graph']
        for key in ['a/b#1', 'a/b#2', 'so-10', 'so-20', 'c/d#3']:
            self.assertEqual(graph[key]['status'], 'quarantined')
            self.assertEqual(graph[key]['family_members'], ['a/b#1', 'a/b#2', 'c/d#3', 'so-10', 'so-20'])
        self.assertEqual(graph['so-30']['status'], 'unexposed')
        self.assertEqual(result['answer_aliases']['so-answer-110'], 'so-10')

    def test_prior_family_retained_without_current_links(self):
        old = prior(['a/b#1', 'a/b#2'], 'development_only')
        graph = extend_graph([gh(k) for k in old], [so(10)], old)['graph']
        self.assertEqual(graph['a/b#1']['status'], 'development_only')
        self.assertEqual(graph['a/b#1']['family_members'], ['a/b#1', 'a/b#2'])

    def test_duplicate_snapshot_keeps_old_link_and_shared_commit_prefix(self):
        rows = [gh('a/b#1', 'https://github.com/x/y/commit/abcdef1234567890'), gh('a/b#1', 'new')]
        threads = [so(10, revision='https://github.com/x/y/commit/abcdef1')]
        graph = extend_graph(rows, threads, prior(['a/b#1']))['graph']
        self.assertEqual(graph['so-10']['status'], 'quarantined')

    def test_plain_numbers_do_not_become_stackoverflow_relations(self):
        graph = extend_graph([gh('a/b#1')], [so(1, '#1 #101'), so(2, 'unrelated')], prior(['a/b#1']))['graph']
        self.assertEqual(graph['so-1']['family_members'], ['so-1'])

    def test_shared_external_answer_and_question_links_merge(self):
        threads = [so(1, 'https://stackoverflow.com/a/999'), so(2, 'https://stackoverflow.com/answers/999')]
        graph = extend_graph([], threads, {})['graph']
        self.assertEqual(graph['so-1']['family_members'], ['so-1', 'so-2'])

    def test_missing_or_inconsistent_prior_and_duplicate_answer_fail(self):
        with self.assertRaisesRegex(ValueError, 'Missing prior'):
            extend_graph([], [], prior(['a/b#1']))
        old = prior(['a/b#1', 'a/b#2'])
        old['a/b#1']['family_members'] = ['a/b#1']
        with self.assertRaisesRegex(ValueError, 'Inconsistent'):
            extend_graph([gh(k) for k in old], [], old)
        threads = [so(1), so(2)]
        threads[1]['answers'][0]['answer_id'] = 101
        with self.assertRaisesRegex(ValueError, 'Duplicate or foreign answer'):
            extend_graph([], threads, {})

    def test_order_independence(self):
        rows = [gh('a/b#1', 'https://stackoverflow.com/q/10'), gh('a/b#2')]
        threads = [so(10), so(20, 'https://github.com/a/b/issues/2')]
        old = prior(['a/b#1', 'a/b#2'])
        self.assertEqual(extend_graph(rows, threads, old), extend_graph(rows[::-1], threads[::-1], copy.deepcopy(old)))


if __name__ == '__main__':
    unittest.main()
