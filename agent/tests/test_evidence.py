import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from agent.audit_laptop_evidence import DIRTY, EAGER, FFN_GRAPH, GRAPH, OLD_GPU, TRACES
from agent.evidence import Artifact, CompareRequest, EvidenceCatalog, EvidenceError, LAPTOP_DEVICE, LAPTOP_LIMIT
from agent.evidence import EvidenceRequest, ROUND_TWO, RunRequest, from_csv, index, verify
from agent.prepare_demo import LAPTOP
from agent.runtime_tools import dispatch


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


class LaptopEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workspace = tempfile.TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        cls.root = Path(workspace.name)
        repo = Path(__file__).resolve().parents[2]
        for path in (ROUND_TWO.root, LAPTOP[0].root):
            shutil.copytree(repo / path, cls.root / path)
        database = cls.root / "evidence.sqlite"
        cls.counts = index(cls.root, database, [ROUND_TWO, *LAPTOP])
        cls.catalog = EvidenceCatalog(cls.root, database)

    def test_pinned_diagnostic_clocks_and_trace_identity(self):
        self.assertEqual(self.counts, {"runs": 77, "timing_processes": 63, "timing_samples": 10800})
        result = dispatch(self.catalog, None, "compare_runs", {"baseline_id": EAGER, "treatment_id": GRAPH})
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.data["condition"]["device"], LAPTOP_DEVICE)
        self.assertEqual(result.data["protocol_limit"], LAPTOP_LIMIT)
        self.assertEqual(len(result.data["baseline"]["processes"]), 3)
        row = result.data["baseline"]["processes"][0]
        self.assertNotEqual(row["gpu_p95_ms"], row["wall_p95_ms"])
        for run_id in TRACES:
            with self.subTest(run_id=run_id):
                trace = dispatch(self.catalog, None, "summarize_trace", {"run_id": run_id})
                self.assertEqual(trace.status, "ok")
                self.assertEqual(trace.data["study_context"]["device"], LAPTOP_DEVICE)
                self.assertGreater(trace.data["kernel_events"], 0)

    def test_worktree_and_cross_cohort_are_not_pooled(self):
        config = dispatch(self.catalog, None, "get_run_config", {"run_id": DIRTY})
        self.assertTrue(config.data["source_dirty"])
        for baseline, candidate, restriction in ((DIRTY, FFN_GRAPH, "modified worktree"),
                                                  (OLD_GPU, GRAPH, "across registered cohorts")):
            with self.subTest(restriction=restriction):
                result = dispatch(self.catalog, None, "compare_runs", {"baseline_id": baseline, "treatment_id": candidate})
                self.assertEqual(result.error.code, "config_conflict")
                self.assertIn(restriction, result.error.message)
                self.assertEqual(result.sources, [])
