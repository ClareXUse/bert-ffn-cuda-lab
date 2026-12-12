from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from fault_diagnosis.collect_pilot import Fetcher
from fault_diagnosis.data_audit import digest, write_json


class SnapshotIntegrity(unittest.TestCase):
    def test_comment_pagination_reaches_second_page(self):
        f = Fetcher.__new__(Fetcher)
        issue = dict(number=7, title='CUDA crash', body='error', created_at='2024-01-01',
                     updated_at='2024-01-02', html_url='https://github.com/a/b/issues/7',
                     comments_url='https://api.github.com/repos/a/b/issues/7/comments', comments=101)
        f.get = Mock(side_effect=[(issue, {}), ([{'body': 'a'}] * 100, {}), ([{'body': 'b'}], {})])
        result = f.github(dict(id='a/b#7'))
        self.assertEqual(len(result['comments']), 101)
        self.assertTrue(result['comments_complete'])
        self.assertEqual(f.get.call_args.args[2]['page'], 2)

    def test_failed_comment_fetch_is_not_marked_complete(self):
        f = Fetcher.__new__(Fetcher)
        issue = dict(number=7, title='CUDA crash', body='error', created_at='2024-01-01',
                     updated_at='2024-01-02', html_url='url', comments_url='url', comments=1)
        f.get = Mock(side_effect=[(issue, {}), RuntimeError('connection failed')])
        result = f.github(dict(id='a/b#7'))
        self.assertEqual(result['download_status'], 'failed')
        self.assertNotEqual(result.get('comments_complete'), True)

    def test_cache_tampering_and_wrong_request_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            f = Fetcher.__new__(Fetcher)
            f.root = Path(directory)
            f.raw = f.root / 'raw'
            f.raw.mkdir()
            data = b'{"number":7}'
            (f.raw / 'key.json').write_bytes(data)
            write_json(f.raw / 'key.receipt.json', dict(sha256=digest(data), url='original', params=None))
            with self.assertRaises(ValueError):
                f.get('different', 'key')
            (f.raw / 'key.json').write_bytes(b'{}')
            with self.assertRaises(ValueError):
                f.get('original', 'key')


if __name__ == '__main__':
    unittest.main()
