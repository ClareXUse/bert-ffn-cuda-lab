from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from timing_protocol import measure


class ControlledTimingTests(unittest.TestCase):
    def exercise(self, mode, *, fail=False):
        events = []
        metadata = {}
        written = []
        sample_count = 0

        def invoke():
            events.append("invoke")

        def prepare():
            events.append(f"prepare-{mode}")
            return invoke

        def sample(call):
            nonlocal sample_count
            events.append("sample")
            if fail and sample_count == 1:
                raise RuntimeError("sample failed")
            sample_count += 1
            call()
            return 1, 2

        def check(output):
            events.append("check")
            return {"finite": True}

        def write(rows):
            events.append("write")
            written.extend(rows)

        def run():
            measure(metadata, prepare, lambda: events.append("sync"), sample, check, write,
                    mode=mode, warmup=100, samples=2)

        if fail:
            with self.assertRaisesRegex(RuntimeError, "sample failed"):
                run()
        else:
            run()
        return events, metadata, written

    def test_modes_have_equal_formal_warmup_and_checks_follow_all_samples(self):
        for mode in ("eager", "graph"):
            with self.subTest(mode=mode):
                events, metadata, rows = self.exercise(mode)
                self.assertEqual(events, [f"prepare-{mode}", *["invoke"] * 100, "sync",
                                          "sample", "invoke", "sample", "invoke",
                                          "invoke", "check", "write"])
                self.assertEqual(metadata["stages"][1]["invocations"], 100)
                self.assertEqual(rows, [(0, 1, 2), (1, 1, 2)])

    def test_partial_measurements_survive_a_sampling_failure(self):
        events, metadata, rows = self.exercise("eager", fail=True)
        self.assertNotIn("check", events)
        self.assertEqual(events[-1], "write")
        self.assertEqual(rows, [(0, 1, 2)])
        self.assertEqual(metadata["stages"][2]["status"], "failed")
