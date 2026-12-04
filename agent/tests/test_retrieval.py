import tempfile
import unittest
from pathlib import Path

from agent.retrieval import DIMENSIONS, SQLiteVectors, rrf


class TinyVectors:
    fingerprint = "test"

    def encode(self, texts):
        return [[float(text == "a"), float(text == "b"), *([0.0] * (DIMENSIONS - 2))]
                for text in texts]


class RetrievalTests(unittest.TestCase):
    def test_exact_vectors_respect_candidate_filter_and_reuse_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            vectors = SQLiteVectors(Path(temp) / "vectors.sqlite")
            encoder = TinyVectors()
            self.assertEqual(vectors.prepare(encoder, ["a", "b"]), 2)
            self.assertEqual(vectors.prepare(encoder, ["b", "a"]), 0)
            ranked = vectors.rank(encoder.fingerprint, encoder.encode(["a"])[0], {"b-id": "b"})
            self.assertEqual(ranked, [("b-id", 0.0)])

    def test_rrf_counts_ranks_instead_of_incomparable_scores(self):
        ranked = rrf([[("first", 700), ("common", 1)], [("second", 1), ("common", 0.99)]])
        self.assertEqual(ranked[0][0], "common")
