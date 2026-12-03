"""Rebuild the public timing comparisons from their published samples offline."""

from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .audit_evidence_rebuild import EAGER, GRAPH, OLD_EAGER, OLD_GRAPH
from .eval_freeze import hash_bytes
from .evaluation_snapshot import encode
from .evidence import EvidenceCatalog, EvidenceError, Publication, ROUND_TWO, has_synchronized_wall, index
from .prepare_demo import CONTROLLED
from .preview_report import local_bytes
from .runtime_tools import dispatch


@dataclass(frozen=True)
class TimingSelection:
    publication: Publication
    manifest_sha256: str
    baseline: str
    treatment: str
    directories: tuple[str, ...]

    @property
    def arguments(self):
        return {"baseline_id": self.baseline, "treatment_id": self.treatment}

    @property
    def inputs(self):
        return ("plan.json", *(f"{directory}/{name}" for directory in self.directories
                               for name in ("metadata.json", "raw.csv", "summary.json")))


SELECTIONS = (
    TimingSelection(CONTROLLED, "1fe546f49be8d0eb84061f89fc0065e912386c49d55d78861787d8768546923a", EAGER, GRAPH, (
        "003-encoder-b1-s128-fp16-eager-w100-p0", "004-encoder-b1-s128-fp16-eager-w100-p1",
        "008-encoder-b1-s128-fp16-eager-w100-p2", "002-encoder-b1-s128-fp16-graph-w100-p0",
        "007-encoder-b1-s128-fp16-graph-w100-p1", "009-encoder-b1-s128-fp16-graph-w100-p2",
    )),
    TimingSelection(ROUND_TWO, "643c39919cb98823d922f05a46501b8b476d62021c7bcb002256bc62787e0829", OLD_EAGER, OLD_GRAPH, (
        "010-encoder-b1-s128-fp16-eager-w100-p2", "019-encoder-b1-s128-fp16-eager-w100-p1",
        "035-encoder-b1-s128-fp16-eager-w100-p0", "002-encoder-b1-s128-fp16-graph-w100-p2",
        "021-encoder-b1-s128-fp16-graph-w100-p1", "038-encoder-b1-s128-fp16-graph-w100-p0",
    )),
)
EXPERIMENT_CASE = "encoder-b1-s128-fp16"
WARMUP = 100


def packet_name(selection, name):
    return f"timing-sources/{selection.publication.cohort}/{name}"


def publication_path(selection, name):
    prefix = selection.publication.prefix
    return f"{prefix}/{name}" if prefix else name


def layout():
    files = {}
    for selection in SELECTIONS:
        publication = selection.publication
        files[packet_name(selection, "artifact-manifest.json")] = f"{publication.root}/artifact-manifest.json"
        for name in selection.inputs:
            files[packet_name(selection, name)] = f"{publication.root}/{publication_path(selection, name)}"
    return files


TIMING_FILES = frozenset(layout())


def collect(root):
    root = root.resolve(strict=True)
    return {name: local_bytes(root, path) for name, path in layout().items()}


def stage_selection(files, selection, root):
    manifest = files[packet_name(selection, "artifact-manifest.json")]
    if hash_bytes(manifest) != selection.manifest_sha256:
        raise ValueError("Timing publication manifest differs from the pinned Git publication")
    entries = {entry["file"]: entry for entry in json.loads(manifest)}
    subset = []
    folder = root / selection.publication.root
    for name in selection.inputs:
        relative = publication_path(selection, name)
        record = entries[relative]
        raw = files[packet_name(selection, name)]
        if (len(raw), hash_bytes(raw)) != (record["bytes"], record["sha256"]):
            raise ValueError(f"Timing input differs from the published artifact: {packet_name(selection, name)}")
        if name == "plan.json":
            plan = json.loads(raw)
            jobs = [job for job in plan["jobs"] if (job["case"], job["warmup"], job["returncode"])
                    == (EXPERIMENT_CASE, WARMUP, 0) and job["mode"] in {"eager", "graph"}]
            if sorted(job["directory"] for job in jobs) != sorted(selection.directories):
                raise ValueError("Timing package does not cover every matching process in the published plan")
            # Only the matching successful processes are rebuilt. Their metadata, summaries and samples stay byte-exact.
            raw = encode({**plan, "jobs": jobs})
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        subset.append({"file": relative, "bytes": len(raw), "sha256": hash_bytes(raw)})
    (folder / "artifact-manifest.json").write_bytes(encode(subset))


def summarize(comparison):
    data = comparison["data"]
    groups = [data[name]["processes"] for name in ("baseline", "treatment")]
    result = {"processes": [len(group) for group in groups],
              "samples": [sum(row["samples"] for row in group) for group in groups],
              "protocol_limit": data["protocol_limit"]}
    clocks = {"gpu": "cuda_event", "wall": "synchronized_wall"}
    for clock, key in clocks.items():
        if clock == "wall" and not has_synchronized_wall(data["condition"]):
            continue
        p50, p95 = ([median(row[f"{clock}_p{percentile}_ms"] for row in group) for group in groups]
                    for percentile in (50, 95))
        result[key] = {"process_p50_median_ms": p50, "process_p95_median_ms": p95,
                       "p50_denominator_ms": p50[0], "p50_change_percent": 100 * (p50[1] - p50[0]) / p50[0]}
    return result


def verify_timing(files, comparison, preflight):
    summaries = {}
    with TemporaryDirectory(prefix="profiler-timing-replay-") as directory:
        root = Path(directory).resolve()
        for selection in SELECTIONS:
            stage_selection(files, selection, root)
        catalog = root / "timing.sqlite"
        try:
            counts = index(root, catalog, [selection.publication for selection in SELECTIONS])
        except EvidenceError as exc:
            raise ValueError("The original samples did not reproduce the published timing summaries") from exc
        evidence = EvidenceCatalog(root, catalog)
        for selection in SELECTIONS:
            receipt = dispatch(evidence, root / "unused.sqlite", "compare_runs", selection.arguments).model_dump(mode="json")
            cohort = selection.publication.cohort
            known = [row["sha256"] for row in preflight["tool_receipts"]
                     if row["tool"] == "compare_runs" and row["status"] == "ok" and row["arguments"] == selection.arguments]
            if (receipt["status"] != "ok" or known != [hash_bytes(encode(receipt))]
                or (selection.publication == CONTROLLED and receipt != comparison)):
                raise ValueError(f"Raw timing replay differs from the registered comparison for {cohort}")
            summaries[cohort] = summarize(receipt)
    processes = sum(sum(case["processes"]) for case in summaries.values())
    samples = sum(sum(case["samples"]) for case in summaries.values())
    if (counts["runs"], counts["timing_processes"], counts["timing_samples"]) != (processes, processes, samples):
        raise ValueError("Raw timing coverage differs from the comparison groups")
    return {"processes": processes, "samples": samples, "comparisons": summaries}
