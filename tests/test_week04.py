import ctypes
import unittest

from coursework.week04.lab import BOUNDARIES, csv_rows, shards, token_spans


class TokenShardsTest(unittest.TestCase):
    def test_mentor_uneven_split_fixture(self):
        row = next(row for row in csv_rows(BOUNDARIES) if row["kind"] == "shard_sizes_3")
        spans = list(token_spans(int(row["input"]), 3))
        self.assertEqual([count for _, count in spans], list(map(int, row["expected"].split("|"))))
        self.assertEqual([start for start, _ in spans], [0, 3, 5])

    def test_skips_empty_shards_and_rejects_invalid_or_zero_workers(self):
        self.assertEqual(list(token_spans(1, 2)), [(0, 1)])
        self.assertEqual(list(token_spans(0, 3)), [])
        for tokens, workers in [(-1, 2), (7, 0)]:
            with self.assertRaises(ValueError):
                list(token_spans(tokens, workers))

    def test_split_uses_token_boundaries_and_preserves_bias(self):
        tokens, hidden = 7, 3
        stride = hidden * ctypes.sizeof(ctypes.c_float)
        payload, bias = bytes(range(tokens * stride)), bytes([5] * stride)
        parts = shards(payload, bias, tokens, hidden, 3)
        self.assertEqual([len(part.values) for part in parts], [3 * stride, 2 * stride, 2 * stride])
        self.assertEqual(b"".join(part.values for part in parts), payload)
        self.assertTrue(all(part.bias == bias for part in parts))
