"""Register compact audits of historical Kineto traces as read-only evidence."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from typing import Literal

from pydantic import Field, model_validator

from .evaluation_snapshot import encode
from .evidence import Artifact, EvidenceCatalog, EvidenceError, GITHUB, RunRequest, inside, verify


WINDOW_REGISTRY = Path(__file__).with_name("trace-window-pins.json")
ANNOTATION_NAME = r"bert_(?:ffn|encoder)|bert\.layer\.[0-9]{1,6}\.ffn"
ANNOTATION_PATTERN = rf"^(?:{ANNOTATION_NAME})$"
WINDOW_FILE = "trace-window.json"
MANIFEST_FILE = "trace-manifest.json"


class TraceRequest(RunRequest):
    view: Literal["window"] | None = None
    annotation: str | None = Field(default=None, pattern=ANNOTATION_PATTERN)

    @model_validator(mode="after")
    def window_annotation(self):
        if self.annotation is not None and self.view != "window":
            raise ValueError("The annotation selector requires view=window")
        return self


def registry():
    return json.loads(WINDOW_REGISTRY.read_bytes())


def projection(report, key, annotation):
    row = report["traces"][key]
    status = report["windows_publication_status"] if key == "windows_failed_ffn" else "completed"
    selected = row["host_range"]
    if annotation is not None and annotation != selected["name"]:
        selected = next((layer for layer in row.get("layer_checks", ()) if layer["name"] == annotation), None)
        if selected is None:
            raise EvidenceError("evidence_unavailable", "No registered audit for this annotation")
    return {"status": status, "unit": row["units"], "original_trace_sha256": row["trace_sha256"],
            "original_trace_bytes": row["trace_bytes"], "capture_window": row["capture_window"],
            "host_range": selected, "recorded_events": row["recorded_events"],
            "kernel_linkage": row["kernel_linkage"]}


def expected_sources(run_id, pins):
    entry = pins["runs"][run_id]
    report = pins["report"]
    return {
        f"{run_id}/{WINDOW_FILE}": (report["sha256"], f"{GITHUB}/{report['commit']}/{report['path']}"),
        f"{run_id}/{MANIFEST_FILE}": (entry["manifest_sha256"], entry["manifest_url"]),
    }


def matches_projection(data, run_id, annotation, pins):
    entry = pins["runs"].get(run_id)
    if entry is None:
        return False
    return sha256(encode(data)).hexdigest() == entry["projection_sha256"].get(annotation or "default")


def verify_manifest(body, filename, projected):
    record = next((row for row in body if row["file"] == filename), None) if isinstance(body, list) else body
    if not record or record["file"] != filename or (
        record["sha256"], record["bytes"], record["cpu_op_events"], record["cuda_kernel_events"]
    ) != (projected["original_trace_sha256"], projected["original_trace_bytes"],
          projected["recorded_events"]["cpu_ops"], projected["recorded_events"]["kernels"]):
        raise EvidenceError("integrity_error", "Raw Trace identity differs from its original publication")
    if "status" in record and record["status"] != projected["status"]:
        raise EvidenceError("integrity_error", "Capture status differs from its original publication")


def window_summary(catalog, run, annotation):
    pins = registry()
    entry = pins["runs"].get(run.id)
    if run.mode != "profile" or entry is None:
        raise EvidenceError("evidence_unavailable", "No window audit is registered for this profile run")
    try:
        audit_ref, raw = catalog._read(f"{run.id}/{WINDOW_FILE}")
    except EvidenceError as exc:
        if exc.code == "unknown_evidence":
            raise EvidenceError("evidence_unavailable", "This evidence snapshot has no registered window audit") from exc
        raise
    manifest_ref, original = catalog._json(run, MANIFEST_FILE)
    refs = [audit_ref.model_dump(), manifest_ref.model_dump()]
    if {ref["id"]: (ref["sha256"], ref["url"]) for ref in refs} != expected_sources(run.id, pins):
        raise EvidenceError("integrity_error", "Window audit sources do not match the registered publication")
    data = projection(json.loads(raw), entry["trace"], annotation)
    if not matches_projection(data, run.id, annotation, pins):
        raise EvidenceError("integrity_error", "Window audit projection differs from its registered digest")
    verify_manifest(original, entry["filename"], data)
    return {"window_data": data, "sources": refs}


def index_windows(root, database):
    pins = registry()
    report = pins["report"]
    catalog = EvidenceCatalog(root, database)
    rows = []
    for run_id, entry in pins["runs"].items():
        run = catalog._run(run_id)
        if run.mode != "profile":
            raise EvidenceError("integrity_error", "A window audit must belong to a registered profile run")
        audit_id = f"{run_id}/{WINDOW_FILE}"
        ref = Artifact(id=audit_id, file=report["path"], sha256=report["sha256"], bytes=report["bytes"],
                       url=expected_sources(run_id, pins)[audit_id][1])
        raw = verify(root, ref)
        manifest_ref, original = catalog._json(run, MANIFEST_FILE)
        if (manifest_ref.sha256, manifest_ref.url) != expected_sources(run_id, pins).get(manifest_ref.id):
            raise EvidenceError("integrity_error", "Window audit manifest differs from its registered publication")
        decoded = json.loads(raw)
        for selector in entry["projection_sha256"]:
            annotation = None if selector == "default" else selector
            data = projection(decoded, entry["trace"], annotation)
            if not matches_projection(data, run_id, annotation, pins):
                raise EvidenceError("integrity_error", "Window audit projection differs from its registered digest")
            verify_manifest(original, entry["filename"], data)
        rows.append((ref.id, ref.model_dump_json()))
    with closing(sqlite3.connect(database)) as db, db:
        db.executemany("INSERT INTO artifacts VALUES (?, ?)", rows)
    return len(rows)


def stage_window_report(output):
    report = registry()["report"]
    path = inside(output, report["path"])
    published = Path(__file__).resolve().parents[1] / report["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(published.read_bytes())
