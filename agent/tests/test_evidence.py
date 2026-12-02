import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from agent.evidence import Artifact, CompareRequest, EvidenceCatalog, EvidenceError
from agent.evidence import EvidenceRequest, ROUND_TWO, RunRequest, from_csv, index, verify


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        reports = cls.root / ROUND_TWO.root
        shutil.copytree(Path(__file__).resolve().parents[2] / ROUND_TWO.root, reports)
        cls.db_path = cls.root / "evidence.sqlite"
        cls.counts = index(cls.root, cls.db_path, [ROUND_TWO])
        cls.catalog = EvidenceCatalog(cls.root, cls.db_path)
        cls.runs = cls.catalog.list_runs()

    def find(self, case, mode, warmup=100):
        return next(row for row in self.runs
                    if (row["case"], row["mode"], row["warmup"]) == (case, mode, warmup))

    def test_recompute_publishable_evidence_and_protocol_warning(self):
        self.assertEqual(self.counts, dict(runs=55, timing_processes=45, timing_samples=9000))
        eager = self.find("encoder-b1-s128-fp16", "eager")
        graph = self.find("encoder-b1-s128-fp16", "graph")
        result = self.catalog.compare_runs(CompareRequest(baseline_id=eager["id"], treatment_id=graph["id"]))
        self.assertEqual(result["unit"], "ms")
        self.assertAlmostEqual(result["denominator_ms"], 2.57328, places=4)
        self.assertIn("additional replay warmup", result["protocol_limit"])
        self.assertEqual(len(result["treatment"]["processes"]), 3)
        ref = result["treatment"]["processes"][0]["sources"][1]
        self.assertIn(ROUND_TWO.commit, ref["url"])
        self.assertEqual(self.catalog.get_evidence(EvidenceRequest(evidence_id=ref["id"]))["source"], ref)

    def test_conflicting_warmup_is_rejected(self):
        eager = self.find("encoder-b1-s128-fp16", "eager", warmup=10)
        graph = self.find("encoder-b1-s128-fp16", "graph")
        with self.assertRaises(EvidenceError) as failure:
            self.catalog.compare_runs(CompareRequest(baseline_id=eager["id"], treatment_id=graph["id"]))
        self.assertEqual(failure.exception.code, "config_conflict")

    def test_unknown_ids_and_path_arguments(self):
        with self.assertRaises(EvidenceError) as failure:
            self.catalog.get_run_config(RunRequest(run_id="../secrets"))
        self.assertEqual(failure.exception.code, "unknown_run")
        with self.assertRaises(ValidationError):
            RunRequest.model_validate({"run_id": "x", "path": "../secrets"})
        with self.assertRaises(ValidationError):
            CompareRequest(baseline_id="x", treatment_id="y", unit="us")

    def test_incompatible_raw_time_unit(self):
        with self.assertRaises(EvidenceError) as failure:
            from_csv(b"trial,gpu_us,wall_us\n0,1,2\n", 1)
        self.assertEqual(failure.exception.code, "unit_conflict")

    def test_trace_response_identifies_summary_only(self):
        probe = self.find("encoder-b1-s128-fp16", "profile")
        result = self.catalog.summarize_trace(RunRequest(run_id=probe["id"]))
        self.assertEqual(result["status"], "summary_only")
        self.assertEqual(result["summaries"]["gaps.json"]["kernel_events"], 675)

    def test_missing_tampered_and_outside_artifacts(self):
        path = self.root / "raw_test.csv"
        data = b"trusted"
        ref = Artifact(id="test", file=path.name, bytes=len(data),
                       sha256=hashlib.sha256(data).hexdigest(), url="https://example.invalid")
        for file, value, expected in [(path, None, "file_missing"),
                                      (path, b"changed", "integrity_error"),
                                      (self.root / ".." / "other", None, "path_outside_root")]:
            with self.subTest(expected=expected):
                if value is not None:
                    file.write_bytes(value)
                updated = ref.model_copy(update={"file": file.relative_to(self.root).as_posix()})
                with self.assertRaises(EvidenceError) as failure:
                    verify(self.root.resolve(), updated)
                self.assertEqual(failure.exception.code, expected)
