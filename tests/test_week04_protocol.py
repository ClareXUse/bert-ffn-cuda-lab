"""Behavioral checks for sampling isolation and recorded warmup/startup evidence."""
from array import array
import copy
from itertools import count
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from coursework.week04 import lab


def fixture():
    x = array("f", [float(i - 5) for i in range(21)])
    bias = array("f", [-1., 0., 1.])
    y = array("f", [max(0., v + bias[i % 3]) for i, v in enumerate(x)])
    return [("fixture", 7, 3, x.tobytes(), bias.tobytes(), y.tobytes())]


class FakePool:
    def map_async(self, function, jobs, chunksize):
        assert chunksize == 1
        replies = [function(job) for job in jobs]
        return SimpleNamespace(get=lambda timeout: replies)


def simulated_worker(job):
    path, shard = job
    if path == "transport":
        return shard.values, 0, 202
    x, bias = array("f"), array("f")
    x.frombytes(shard.values)
    bias.frombytes(shard.bias)
    y = array("f", [max(0., v + bias[i % shard.hidden]) for i, v in enumerate(x)])
    return y.tobytes(), 100, (201 if path == "serial" else 202)


class SamplingProtocolTest(unittest.TestCase):
    def collect_fixture(self, observer=None):
        ticks = count(0, 1000)
        with patch.object(lab, "batches", fixture), patch.object(lab, "measure_shard", simulated_worker), \
             patch.object(lab, "perf_counter_ns", lambda: next(ticks)), patch("builtins.print"):
            if observer is None:
                return lab.collect(FakePool())
            return observer()

    def metadata(self):
        return {"sources": lab.source_digests(), "protocol_version": 2,
                "byteorder": lab.sys.byteorder, "warmups": 5, "trials": 20, "seed": 2026,
                "processes": 2, "parent_pid": 201, "worker_pids": [202, 203],
                "library_sha256": "a" * 64, "sampling_policy": dict(lab.SAMPLING_POLICY),
                "startup_receipts": [{"pid": pid, "library_sha256": "a" * 64} for pid in [201, 202, 203]]}

    def check_summary(self, rows, meta, warmups):
        with patch.object(lab, "batches", fixture):
            return lab.summary(rows, meta, warmups)

    def test_every_output_check_and_hash_waits_for_last_sample(self):
        calls = 0
        original_request, original_check, original_digest = lab.request, lab.checked_record, lab.digest

        def request(*args):
            nonlocal calls
            calls += 1
            return original_request(*args)

        def checked(*args):
            self.assertEqual(calls, 75)
            return original_check(*args)

        def hashed(data):
            self.assertEqual(calls, 75)
            return original_digest(data)

        def observe():
            with patch.object(lab, "request", request), patch.object(lab, "checked_record", checked), \
                 patch.object(lab, "digest", hashed):
                return lab.collect(FakePool())

        rows, warmups = self.collect_fixture(observe)
        self.assertEqual((len(rows), len(warmups)), (60, 15))
        self.assertTrue(all(row["output_matches_reference"] for row in rows + warmups))
        self.assertEqual(self.check_summary(rows, self.metadata(), warmups)["fixture"]["serial"]["wall_p50_ns"], 1000)

    def test_missing_or_duplicate_warmup_is_rejected(self):
        rows, warmups = self.collect_fixture()
        for altered in [None, warmups[:-1], warmups + [warmups[0]]]:
            with self.subTest(count=None if altered is None else len(altered)), self.assertRaises(ValueError):
                self.check_summary(rows, self.metadata(), altered)

    def test_mismatched_loaded_library_or_duplicate_startup_is_rejected(self):
        rows, warmups = self.collect_fixture()
        for change in ["hash", "pid"]:
            meta = self.metadata()
            if change == "hash":
                meta["startup_receipts"][1]["library_sha256"] = "b" * 64
            else:
                meta["startup_receipts"][2] = meta["startup_receipts"][1]
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check_summary(rows, meta, warmups)

    def test_failed_comparison_and_wrong_protocol_are_rejected(self):
        rows, warmups = self.collect_fixture()
        bad = copy.deepcopy(rows)
        bad[0]["output_matches_reference"] = False
        with self.assertRaisesRegex(ValueError, "output comparison"):
            self.check_summary(bad, self.metadata(), warmups)
        meta = self.metadata()
        meta["sampling_policy"]["output_validation"] = "between_samples"
        with self.assertRaisesRegex(ValueError, "sampling policy"):
            self.check_summary(rows, meta, warmups)

    def test_new_run_cannot_silently_use_changed_source(self):
        rows, warmups = self.collect_fixture()
        meta = self.metadata()
        meta["sources"]["coursework/week04/lab.py"] = lab.LEGACY_SHA256
        with self.assertRaisesRegex(ValueError, "source hashes"):
            self.check_summary(rows, meta, warmups)

    def test_non_integer_sizes_and_truncated_payload_are_rejected(self):
        for tokens, workers in [(True, 2), (7.0, 2), (7, False)]:
            with self.subTest(tokens=tokens, workers=workers), self.assertRaises(ValueError):
                list(lab.token_spans(tokens, workers))
        for x, b, tokens, hidden in [(bytes(8), bytes(4), 3, 1), (bytes(8), bytes(8), 2, 1),
                                     (bytes(8), bytes(4), 2, 0)]:
            with self.assertRaises(ValueError):
                lab.shards(x, b, tokens, hidden, 2)


if __name__ == "__main__":
    unittest.main()
