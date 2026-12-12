import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from fault_diagnosis.stackexchange_history import reconstruct, verify_threads
from fault_diagnosis.stackexchange_intake import Archive, save


def thread():
    return dict(id='so-1', status='downloaded', answers_complete=True,
                visible_comments_pagination_complete=True,
                question=dict(question_id=1, creation_date=10, body='<p>later solution</p>',
                              title='changed title', link='https://stackoverflow.com/questions/1',
                              answer_count=1, accepted_answer_id=2),
                answers=[dict(answer_id=2, question_id=1, creation_date=20, body='answer')],
                comments={'1': [dict(comment_id=3, post_id=1, creation_date=30, body='comment')], '2': []},
                question_revisions=[dict(post_id=1, revision_number=1, revision_type='single_user',
                                         creation_date=10, body='<p>original error</p>', title='original',
                                         revision_guid='initial', content_license='CC BY-SA 4.0')])


def archive_thread(root, row):
    save(root / 'selection.json', dict(selected=[dict(id='so-1')]))
    (root / 'snapshots.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    archive = Archive(root)
    for endpoint, items in [('/questions/1', [row['question']]),
                            ('/questions/1/answers', row['answers']),
                            ('/posts/1/revisions', row['question_revisions']),
                            ('/posts/1;2/comments', row['comments']['1'])]:
        data = dict(items=items, has_more=False, quota_remaining=10)
        response = Mock(content=json.dumps(data).encode(), status_code=200, headers={}, url='fixture')
        response.json.return_value = data
        archive.session.get = Mock(return_value=response)
        archive.next_call = 0
        archive.pages(endpoint)


class HistoryTests(unittest.TestCase):
    def test_only_initial_body_and_title_even_after_reverted_fix(self):
        row = thread()
        row['question_revisions'] += [dict(post_id=1, revision_number=2, body='fix', revision_guid='second'),
                                      dict(post_id=1, revision_number=3, body='<p>original error</p>', revision_guid='third')]
        output = reconstruct(row)
        self.assertEqual(output['input_body_html'], '<p>original error</p>')
        self.assertEqual(output['initial_title'], 'original')
        self.assertEqual(len(output['later_body_versions']), 2)
        self.assertFalse(output['training_approved'])

    def test_no_current_body_fallback_for_missing_history_fields(self):
        for field in ['body', 'title', 'revision_guid', 'content_license', 'creation_date']:
            row = thread()
            del row['question_revisions'][0][field]
            self.assertNotIn('input_body_html', reconstruct(row), field)
        row = thread()
        row['question_revisions'] = []
        self.assertNotIn('input_body_html', reconstruct(row))
        row['question_revisions'] = [thread()['question_revisions'][0]] * 2
        self.assertNotIn('input_body_html', reconstruct(row))

    def test_wrong_timestamp_or_noninitial_revision_fails_closed(self):
        for field, value in [('creation_date', 11), ('revision_type', 'vote_based'), ('revision_number', 2)]:
            row = thread()
            row['question_revisions'][0][field] = value
            self.assertNotIn('input_body_html', reconstruct(row))
        for timestamp in [9, 10]:
            row = thread()
            row['answers'][0]['creation_date'] = timestamp
            self.assertEqual(reconstruct(row)['status'], 'initial_not_strictly_before_answer')

    def test_incomplete_discussion_and_foreign_revision_rejected(self):
        row = thread()
        row['answers_complete'] = False
        self.assertNotIn('input_body_html', reconstruct(row))
        row = thread()
        row['question_revisions'][0]['post_id'] = 3
        with self.assertRaises(ValueError):
            reconstruct(row)

    def test_offline_cache_miss_cannot_fetch(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Archive(Path(directory), allow_network=False)
            with patch.object(archive.session, 'get') as get:
                with self.assertRaisesRegex(RuntimeError, 'offline'):
                    archive.pages('/questions/1')
                get.assert_not_called()

    def test_raw_binding_detects_body_comment_revision_and_completeness_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = thread()
            archive_thread(root, original)
            with patch('requests.Session.get', side_effect=AssertionError('network forbidden')):
                self.assertEqual(verify_threads(root), [original])
                for kind in ['body', 'comment', 'revision', 'complete', 'identity']:
                    row = copy.deepcopy(original)
                    if kind == 'body': row['question']['body'] = 'different'
                    if kind == 'comment': row['comments']['1'] = []
                    if kind == 'revision': row['question_revisions'][0]['body'] = 'answer leakage'
                    if kind == 'complete': row['answers_complete'] = False
                    if kind == 'identity': row['id'] = 'so-2'
                    (root / 'snapshots.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
                    with self.assertRaises(ValueError, msg=kind):
                        verify_threads(root)


if __name__ == '__main__':
    unittest.main()
