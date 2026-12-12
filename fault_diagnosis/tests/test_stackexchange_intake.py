import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from fault_diagnosis.stackexchange_intake import Archive, body_tokens, collect, history_status, select


class StackExchangeIntakeTests(unittest.TestCase):
    def test_completed_collection_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'snapshots.jsonl').write_text('original', encoding='utf-8')
            with self.assertRaises(ValueError):
                collect(out / 'missing-index.jsonl', out, 32, 'seed')
            self.assertEqual((out / 'snapshots.jsonl').read_text(encoding='utf-8'), 'original')

    def test_initial_revision_is_not_inferred_from_current_body(self):
        q = dict(question_id=1, creation_date=10, body='<p>error</p>')
        self.assertEqual(history_status(q, [])['status'], 'initial_revision_missing_or_ambiguous')
        r = dict(post_id=1, revision_number=1, creation_date=11, body=q['body'])
        self.assertEqual(history_status(q, [r])['status'], 'initial_timestamp_mismatch')

    def test_reverted_solution_edit_remains_edited(self):
        q = dict(question_id=1, creation_date=10, body='<p>error</p>')
        revisions = [dict(post_id=1, revision_number=i, creation_date=9+i, body=body)
                     for i, body in enumerate([q['body'], '<p>fixed by X</p>', q['body']], 1)]
        self.assertEqual(history_status(q, revisions)['status'], 'edited_requires_diff_reconstruction')

    def test_renderer_difference_is_separate_from_text_edit(self):
        q = dict(question_id=1, creation_date=10, body='<p>error</p>\n\n<p><a href="x" rel="nofollow">link</a></p>')
        r = dict(post_id=1, revision_number=1, creation_date=10,
                 body='<p>error</p>\n<p><a href="x" rel="nofollow noreferrer">link</a></p>')
        self.assertEqual(history_status(q, [r])['status'], 'render_equivalent_body_history')
        r['body'] = r['body'].replace('href="x"', 'href="fix"')
        self.assertEqual(history_status(q, [r])['status'], 'single_revision_current_mismatch_requires_review')

    def test_code_indentation_and_values_are_preserved(self):
        self.assertNotEqual(body_tokens('<pre>x\n y</pre>'), body_tokens('<pre>x\ny</pre>'))
        self.assertNotEqual(body_tokens('<p>CUDA 11</p>'), body_tokens('<p>CUDA 12</p>'))
        self.assertNotEqual(body_tokens('<code>x  y</code>'), body_tokens('<code>x y</code>'))
        self.assertNotEqual(body_tokens('<code>x</code> <code>y</code>'), body_tokens('<code>x</code><code>y</code>'))
        self.assertNotEqual(body_tokens('<p>a <em>b</em></p>'), body_tokens('<p>a<em>b</em></p>'))

    def test_fixed_selection_is_order_independent_and_rejects_duplicates(self):
        rows = [dict(id='so-' + str(i), source='StackOverflow-GPU') for i in range(8)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'index.jsonl'
            def write(values):
                path.write_text('\n'.join(json.dumps(r) for r in values), encoding='utf-8')
            write(rows)
            a = select(path, 3, 'seed')['selected']
            write(rows[::-1])
            self.assertEqual(a, select(path, 3, 'seed')['selected'])
            write(rows + rows[:1])
            with self.assertRaises(ValueError):
                select(path, 3, 'seed')

    def test_cache_tampering_is_detected_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Archive(Path(directory))
            response = Mock(content=b'{"items":[],"has_more":false}', status_code=200,
                            url='https://api.stackexchange.com/2.3/questions/1', headers={})
            response.json.return_value = dict(items=[], has_more=False)
            archive.session.get = Mock(return_value=response)
            archive.call('/questions/1', {'page': 1})
            body = next(p for p in archive.raw.glob('*.json') if not p.name.endswith('.receipt.json'))
            body.write_bytes(b'{}')
            with self.assertRaises(ValueError):
                archive.call('/questions/1', {'page': 1})
            self.assertEqual(archive.session.get.call_count, 1)

    def test_pagination_and_quota_fail_closed(self):
        archive = Archive.__new__(Archive)
        archive.call = Mock(side_effect=[dict(items=[1], has_more=True, quota_remaining=2),
                                        dict(items=[2], has_more=False, quota_remaining=1)])
        self.assertEqual(archive.pages('/posts/1/comments'), [1, 2])
        self.assertEqual(archive.call.call_args.args[1]['page'], 2)
        archive.call = Mock(return_value=dict(items=[1], has_more=True, quota_remaining=0))
        with self.assertRaises(RuntimeError):
            archive.pages('/posts/1/comments')


if __name__ == '__main__':
    unittest.main()
