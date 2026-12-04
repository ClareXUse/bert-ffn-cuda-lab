"""Read-only experiment tools over an operator-built SQLite catalog."""

import csv
from collections.abc import Sequence
from contextlib import closing
import hashlib
import io
import json
import re
import sqlite3
from pathlib import Path, PurePosixPath
from statistics import median
from typing import Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from scripts.round2_analysis import timing_summary


LAPTOP_COHORT = "4070-round02-20261201-01"
LAPTOP_PROTOCOL = "round02-laptop-diagnostic-v1"
LAPTOP_DEVICE = "NVIDIA GeForce RTX 4070 Laptop GPU"
LAPTOP_FFN_COMMIT = "ee443447754bfa837323134e2106ee0aa6f78445"
LAPTOP_ENCODER_COMMIT = "c488b1c95f7bad575b8ec38a58b8be29e5c919f0"
LAPTOP_ENCODER_CAPTURE = "6d2898063c335251ecd013c6e339e8370c4ae382"
LAPTOP_TIMING_COMMITS = {LAPTOP_FFN_COMMIT, LAPTOP_ENCODER_COMMIT}
LAPTOP_CAPTURE_COMMITS = {LAPTOP_ENCODER_COMMIT, LAPTOP_ENCODER_CAPTURE}
LAPTOP_SCRIPT = "e7ecf2cf3bf02659a2dbf6800d0cb1ca13dabf4485cbd9434f9b789f6382de0e"
LAPTOP_LIMIT = ("RTX 4070 Laptop diagnostic with background GPU activity and process-to-process variation. "
                "Treat timing as an observation; it cannot establish optimization gains or attribute the variation.")
NATIVE_WINDOWS = "3090-windows-20261201-01"
NATIVE_WSL = "3090-wsl-20261201-01"
NATIVE_LAPTOP = "4070-native-wsl-20261201-01"
NATIVE_PROTOCOLS = {NATIVE_WINDOWS: "native-windows-eager-v1", NATIVE_WSL: "native-wsl-eager-v1",
                    NATIVE_LAPTOP: "native-laptop-wsl-eager-v1"}
NATIVE_TRACE_COHORTS = {NATIVE_WSL, NATIVE_LAPTOP}


class EvidenceError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Publication(BaseModel):
    root: str
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    cohort: str = Field(pattern=r"^[a-z0-9-]+$")
    # Subdirectory within the artifact manifest, used for P00's two cohorts.
    prefix: str = ""
    protocol_override: Literal[LAPTOP_PROTOCOL] | None = None


class Artifact(BaseModel):
    id: str
    file: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(ge=0)
    url: str


class Run(BaseModel):
    id: str
    cohort: str
    case: str
    mode: Literal["eager", "graph", "profile", "precision"]
    warmup: int
    repetition: int
    protocol: str
    files: dict[str, str]


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    baseline_id: str
    treatment_id: str
    unit: Literal["ms"] = "ms"


WALL_TIMING_PROTOCOLS = {
    "round02-legacy": ("abb33ed6bb5ffa594f0d9e2acd597cbbaef4818e",
                       "77d4227f6db14c01cc620630b4b36b3875689708c8178c3c4867e1269a8041ab"),
    "p00-controlled-v1": ("8aa38030e068600895bc1a8169f1ed8adbe0f7fb",
                          "9fe7fc783c05a2aee9b179c515bf7b4916dd4ccac26ecd308b3a3b89b530309b"),
}
WALL_SAMPLE_TIMER = "CUDA event stream interval and synchronized wall; profiler excluded"


def has_synchronized_wall(condition):
    if condition.get("wall_timing") != WALL_SAMPLE_TIMER:
        return False
    actual = (condition.get("source_commit"), condition.get("wall_script_sha256"))
    if condition.get("protocol") == LAPTOP_PROTOCOL:
        return actual[0] in LAPTOP_TIMING_COMMITS and actual[1] == LAPTOP_SCRIPT
    return WALL_TIMING_PROTOCOLS.get(condition.get("protocol")) == actual


class EvidenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_id: str


ROUND_TWO = Publication(
    root="reports/round02/3090-validation",
    commit="3d949c5a4afcff12a49509d8ad3c3444a198335e",
    cohort="3090-round02-20261201-01",
)
LEGACY_LIMIT = (
    "Round 2 Graph had additional replay warmup and the sampling loop interleaved "
    "output checks and CSV writes. Treat the comparison as exploratory."
)
PROTOCOL_LIMITS = {"round02-legacy": LEGACY_LIMIT, LAPTOP_PROTOCOL: LAPTOP_LIMIT}
GITHUB = "https://github.com/ClareXUse/bert-ffn-cuda-lab/blob"
PROBE_DIRECTORY = re.compile(r"^[0-9]+-[a-z0-9-]+$")
PROBE_FILES = {"metadata.json", "raw.csv", "summary.json", "gaps.json", "kernels.json",
               "operators.json", "precision.json", "ffn-layers.json"}


def artifact_relative_path(relative: str) -> PurePosixPath:
    logical = PurePosixPath(relative)
    if logical.is_absolute() or ".." in logical.parts or "\\" in relative or ":" in relative:
        raise EvidenceError("path_outside_root", "Artifact is outside the evidence root")
    return logical


def inside(root: Path, relative: str) -> Path:
    logical = artifact_relative_path(relative)
    candidate = (root / logical).resolve()
    if not candidate.is_relative_to(root):
        raise EvidenceError("path_outside_root", "Artifact is outside the evidence root")
    return candidate


def verify(root: Path, ref: Artifact) -> bytes:
    path = inside(root, ref.file)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise EvidenceError("file_missing", f"Evidence unavailable: {ref.id}") from exc
    if len(raw) != ref.bytes or hashlib.sha256(raw).hexdigest() != ref.sha256:
        raise EvidenceError("integrity_error", f"Evidence hash or size differs: {ref.id}")
    return raw


def verify_laptop_metadata(meta):
    env = meta["environment_before"]["nvidia_smi"]
    name = env["stdout"].partition(",")[0]
    allowed = LAPTOP_CAPTURE_COMMITS if meta["args"]["mode"] in {"profile", "precision"} else LAPTOP_TIMING_COMMITS
    if (env["returncode"] != 0 or name != LAPTOP_DEVICE or meta["source_commit"] not in allowed
        or meta.get("script_sha256") != LAPTOP_SCRIPT or type(meta.get("source_dirty")) is not bool):
        raise EvidenceError("integrity_error", "Laptop release does not match its registered device and source")
    return name


def index(root: Path, db_path: Path, publications: Sequence[Publication]) -> dict:
    """Build atomically; only verified artifact references are written."""
    root = root.resolve()
    counts = {"runs": 0, "timing_processes": 0, "timing_samples": 0}
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS artifacts(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("DELETE FROM runs")
        db.execute("DELETE FROM artifacts")
        for publication in publications:
            manifest = inside(root, f"{publication.root}/artifact-manifest.json")
            entries = json.loads(manifest.read_bytes())
            refs = {}
            for entry in entries:
                file = entry["file"]
                inside(root, f"{publication.root}/{file}")
                if publication.prefix:
                    file_prefix = f"{publication.prefix}/"
                    if not file.startswith(file_prefix):
                        continue
                    relative = file[len(file_prefix):]
                else:
                    relative = file
                path = f"{publication.root}/{file}"
                ref = Artifact(id=f"{publication.cohort}/{relative}", file=path,
                               sha256=entry["sha256"], bytes=entry["bytes"],
                               url=f"{GITHUB}/{publication.commit}/{quote(path)}")
                refs[relative] = ref

            plan = json.loads(verify(root, refs["plan.json"]))
            source_protocol = plan.get("timing_protocol", "round02-legacy")
            protocol = publication.protocol_override or source_protocol
            for job in plan["jobs"]:
                if job.get("returncode") != 0:
                    continue
                directory = job["directory"]
                if not PROBE_DIRECTORY.fullmatch(directory):
                    raise EvidenceError("path_outside_root", "Invalid probe directory")
                files = {name: refs[f"{directory}/{name}"] for name in PROBE_FILES
                         if f"{directory}/{name}" in refs}
                metadata = json.loads(verify(root, files["metadata.json"]))
                actual_commit = metadata["source_commit"]
                # These two capture stages were republished with their own pinned source snapshots.
                laptop_capture = (protocol == LAPTOP_PROTOCOL and job["mode"] in {"profile", "precision"}
                                  and plan["source_commit"] in LAPTOP_TIMING_COMMITS and actual_commit in LAPTOP_CAPTURE_COMMITS)
                if metadata["status"] != "completed" or (actual_commit != plan["source_commit"] and not laptop_capture):
                    raise EvidenceError("integrity_error", "Plan and probe metadata differ")
                probe_protocol = metadata.get("timing_protocol", "round02-legacy")
                if probe_protocol != source_protocol or metadata["args"]["mode"] != job["mode"]:
                    raise EvidenceError("integrity_error", "Plan and probe configuration differ")
                if protocol == LAPTOP_PROTOCOL:
                    verify_laptop_metadata(metadata)
                if job["mode"] in ("eager", "graph"):
                    summary = from_csv(verify(root, files["raw.csv"]), metadata["args"]["samples"])
                    if summary != json.loads(verify(root, files["summary.json"])) or summary != job["summary"]:
                        raise EvidenceError("integrity_error", "Saved latency summary differs from raw CSV")
                    counts["timing_processes"] += 1
                    counts["timing_samples"] += summary["samples"]
                for ref in files.values():
                    verify(root, ref)
                    db.execute("INSERT INTO artifacts VALUES (?, ?)", (ref.id, ref.model_dump_json()))
                run = Run(id=f"{publication.cohort}/{directory}", cohort=publication.cohort,
                          case=job["case"], mode=job["mode"], warmup=job["warmup"],
                          repetition=job["repetition"], protocol=protocol,
                          files={name: ref.id for name, ref in files.items()})
                db.execute("INSERT INTO runs VALUES (?, ?)", (run.id, run.model_dump_json()))
                counts["runs"] += 1
    return counts


def from_csv(raw: bytes, count: int) -> dict:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    if reader.fieldnames != ["trial", "gpu_ms", "wall_ms"]:
        raise EvidenceError("unit_conflict", "Expected CUDA Event and wall times in milliseconds")
    try:
        result = timing_summary(list(reader))
    except (ValueError, KeyError, TypeError) as exc:
        raise EvidenceError("integrity_error", "Invalid timing rows") from exc
    if result["samples"] != count:
        raise EvidenceError("integrity_error", "Raw sample count differs from metadata")
    return result


class EvidenceCatalog:
    """Tool methods accept IDs only. Artifact roots are operator configuration."""

    def __init__(self, root: Path, db_path: Path):
        self.root = root.resolve()
        self.db_path = db_path.resolve()

    def _db(self):
        return sqlite3.connect(self.db_path.as_uri() + "?mode=ro", uri=True)

    def _run(self, run_id: str) -> Run:
        with closing(self._db()) as db:
            row = db.execute("SELECT payload FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise EvidenceError("unknown_run", "Run ID is not registered")
        return Run.model_validate_json(row[0])

    def _read(self, evidence_id: str):
        with closing(self._db()) as db:
            row = db.execute("SELECT payload FROM artifacts WHERE id=?", (evidence_id,)).fetchone()
        if row is None:
            raise EvidenceError("unknown_evidence", "Evidence ID is not registered")
        ref = Artifact.model_validate_json(row[0])
        return ref, verify(self.root, ref)

    def _json(self, run: Run, name: str):
        if name not in run.files:
            raise EvidenceError("evidence_unavailable", f"{name} is not available for this run")
        ref, raw = self._read(run.files[name])
        return ref, json.loads(raw)

    def list_runs(self) -> list[dict]:
        with closing(self._db()) as db:
            rows = db.execute("SELECT payload FROM runs ORDER BY id").fetchall()
        return [Run.model_validate_json(row[0]).model_dump() for row in rows]

    def get_run_config(self, request: RunRequest) -> dict:
        run = self._run(request.run_id)
        if run.cohort in NATIVE_PROTOCOLS:
            from .native_baseline import run_config

            return run_config(self, run)
        ref, meta = self._json(run, "metadata.json")
        result = {"run": run.model_dump(), "config": meta, "source": ref.model_dump(),
                  "protocol_limit": PROTOCOL_LIMITS.get(run.protocol)}
        if run.protocol == LAPTOP_PROTOCOL:
            result["device"] = verify_laptop_metadata(meta)
        return result

    def get_evidence(self, request: EvidenceRequest) -> dict:
        ref, raw = self._read(request.evidence_id)
        return {"source": ref.model_dump(), "content": json.loads(raw) if ref.file.endswith(".json") else None}

    def summarize_trace(self, request: RunRequest) -> dict:
        run = self._run(request.run_id)
        if getattr(request, "view", None) == "window":
            from .trace_window_evidence import window_summary

            return window_summary(self, run, request.annotation)
        if run.cohort in NATIVE_PROTOCOLS:
            from .native_baseline import profile_summary

            return profile_summary(self, run)
        refs = {}
        summaries = {}
        for name in ("gaps.json", "kernels.json", "ffn-layers.json"):
            if name in run.files:
                ref, data = self._json(run, name)
                refs[name] = ref.model_dump()
                summaries[name] = data
        if not summaries:
            raise EvidenceError("evidence_unavailable", "No registered trace summary")
        ref, meta = self._json(run, "metadata.json")
        refs["metadata.json"] = ref.model_dump()
        result = {"status": "summary_only", "unit": "microseconds", "summaries": summaries,
                  "original_trace_sha256": meta.get("trace_sha256"), "sources": refs}
        if run.protocol == LAPTOP_PROTOCOL:
            result["study_context"] = {"device": verify_laptop_metadata(meta), "protocol": LAPTOP_PROTOCOL,
                                       "protocol_limit": LAPTOP_LIMIT}
        return result

    def compare_runs(self, request: CompareRequest) -> dict:
        inputs = [self._run(request.baseline_id), self._run(request.treatment_id)]
        if any(run.cohort in NATIVE_PROTOCOLS for run in inputs):
            raise EvidenceError("config_conflict", "Native baselines record eager conditions without a matched treatment; query each run's own timing")
        if any(run.mode not in ("eager", "graph") for run in inputs):
            raise EvidenceError("config_conflict", "Comparison requires two timing run IDs")
        if any(run.protocol == LAPTOP_PROTOCOL for run in inputs) and inputs[0].cohort != inputs[1].cohort:
            raise EvidenceError("config_conflict", "Laptop diagnostics cannot be compared across registered cohorts")
        groups = [self._cohort(exemplar) for exemplar in inputs]
        if groups[0]["fingerprint"] != groups[1]["fingerprint"]:
            expected, actual = (group["fingerprint"] for group in groups)
            differing = sorted(key for key in expected if expected[key] != actual[key])
            raise EvidenceError("config_conflict", "Different comparison fields: " + ", ".join(differing))
        fingerprint = groups[0]["fingerprint"]
        condition = {key: fingerprint[key] for key in
                     ("scope", "batch", "sequence", "dtype", "warmup", "protocol", "source_commit", "model")}
        if fingerprint["protocol"] == LAPTOP_PROTOCOL:
            condition["device"] = fingerprint["device"].partition(",")[0]
        pinned = [group.pop("wall_pinned") for group in groups]
        if all(pinned):
            script = LAPTOP_SCRIPT if condition["protocol"] == LAPTOP_PROTOCOL else WALL_TIMING_PROTOCOLS[condition["protocol"]][1]
            condition.update(wall_timing=WALL_SAMPLE_TIMER, wall_script_sha256=script)
        condition["cohort"] = inputs[0].cohort if inputs[0].cohort == inputs[1].cohort else None
        condition["case"] = inputs[0].case if inputs[0].case == inputs[1].case else None
        for group in groups:
            del group["fingerprint"]
        baseline, treatment = (group["process_p50_median"] for group in groups)
        return {"unit": request.unit, "condition": condition,
                "relative_change_percent": 100 * (treatment - baseline) / baseline,
                "denominator_ms": baseline, "baseline": groups[0], "treatment": groups[1],
                "protocol_limit": PROTOCOL_LIMITS.get(inputs[0].protocol,
                    "Mode setup and execution paths differ. Interpret this as an observed timing contrast.")}

    def _cohort(self, exemplar: Run) -> dict:
        key = (exemplar.cohort, exemplar.case, exemplar.mode, exemplar.warmup)
        processes = []
        fingerprint = None
        wall_pinned = True
        for row in self.list_runs():
            run = Run.model_validate(row)
            if (run.cohort, run.case, run.mode, run.warmup) != key:
                continue
            meta_ref, meta = self._json(run, "metadata.json")
            args = meta["args"]
            env = meta["environment_before"]
            if run.protocol == LAPTOP_PROTOCOL:
                verify_laptop_metadata(meta)
                if meta["source_dirty"]:
                    raise EvidenceError("config_conflict", "The registered timing group includes a modified worktree")
            threads = meta.get("torch_threads") if run.protocol == LAPTOP_PROTOCOL else meta["torch_threads"]
            config = {name: args[name] for name in ("scope", "batch", "sequence", "dtype", "seed", "samples")}
            config.update(protocol=run.protocol, warmup=run.warmup, timer=meta["timer"],
                          source_commit=meta["source_commit"], source_dirty=meta["source_dirty"],
                          model=meta["model_commit"], weights=meta.get("weight_sha256"),
                          platform=env["platform"], python=env["python"], packages=env["packages"],
                          cuda=env["torch_cuda_build"], device=env["nvidia_smi"]["stdout"],
                          torch_threads=threads)
            if fingerprint is not None and fingerprint != config:
                raise EvidenceError("config_conflict", "Process configurations differ within a condition")
            fingerprint = config
            wall_pinned &= has_synchronized_wall({"protocol": run.protocol, "source_commit": meta["source_commit"],
                "wall_timing": meta["timer"], "wall_script_sha256": meta.get("script_sha256")})
            raw_ref, raw = self._read(run.files["raw.csv"])
            stats = from_csv(raw, args["samples"])
            processes.append({"id": run.id, **stats,
                              "sources": [meta_ref.model_dump(), raw_ref.model_dump()]})
        if not processes:
            raise EvidenceError("unknown_run", "No timing processes in selected condition")
        values = [row["gpu_p50_ms"] for row in processes]
        return {"fingerprint": fingerprint, "processes": processes, "mode": exemplar.mode, "wall_pinned": wall_pinned,
                "process_p50_median": median(values), "process_p50_ms_range": [min(values), max(values)],
                "p50_range_over_median": (max(values) - min(values)) / median(values)}
