"""Validate the published RTX 4070 Laptop evidence through the read-only tools."""

from hashlib import sha256

from .claim_verification import LEGACY, trace_measurements
from .evaluation_snapshot import encode
from .evidence import LAPTOP_COHORT, LAPTOP_DEVICE, LAPTOP_LIMIT, LAPTOP_PROTOCOL, RunRequest, has_synchronized_wall
from .runtime_tools import dispatch


EAGER = f"{LAPTOP_COHORT}/000-encoder-b1-s512-eager-w100-p2"
GRAPH = f"{LAPTOP_COHORT}/002-encoder-b1-s512-graph-w100-p0"
DIRTY = f"{LAPTOP_COHORT}/008-ffn-b1-s128-eager-w100-p0"
FFN_GRAPH = f"{LAPTOP_COHORT}/002-ffn-b1-s128-graph-w100-p0"
OLD_GPU = f"{LEGACY}/006-encoder-b1-s512-eager-w100-p1"
TRACES = [f"{LAPTOP_COHORT}/010-{shape}-profile-w100-p0" for shape in ("encoder-b1-s512", "ffn-b1-s128")]


def audit(catalog, corpus):
    runs = [row for row in catalog.list_runs() if row["cohort"] == LAPTOP_COHORT]
    modes = {mode: sum(row["mode"] == mode for row in runs) for mode in ("eager", "graph", "profile", "precision")}
    if modes != {"eager": 12, "graph": 6, "profile": 2, "precision": 2}:
        raise ValueError("Incomplete RTX 4070 Laptop release")
    receipts = []

    def invoke(tool, arguments, expected_error=None):
        result = dispatch(catalog, corpus, tool, arguments)
        error = result.error.code if result.error else None
        if error != expected_error:
            raise ValueError(f"Unexpected diagnostic {tool} response: {error}")
        receipts.append({"tool": tool, "arguments": arguments, "error": error,
                         "sha256": sha256(encode(result.model_dump(mode="json"))).hexdigest()})
        return result

    dirty = invoke("get_run_config", {"run_id": DIRTY}).data
    if dirty["device"] != LAPTOP_DEVICE or not dirty["source_dirty"] or dirty["protocol_limit"] != LAPTOP_LIMIT:
        raise ValueError("Dirty timing provenance is absent")
    invoke("search_code", {"run_id": DIRTY, "query": "perf_counter_ns"}, "source_version_missing")
    invoke("search_code", {"run_id": EAGER, "query": "perf_counter_ns", "file": "scripts/round2_probe.py"})
    invoke("compare_runs", {"baseline_id": DIRTY, "treatment_id": FFN_GRAPH}, "config_conflict")
    invoke("compare_runs", {"baseline_id": OLD_GPU, "treatment_id": GRAPH}, "config_conflict")
    match = invoke("compare_runs", {"baseline_id": EAGER, "treatment_id": GRAPH}).data
    condition = match["condition"]
    if (condition["device"] != LAPTOP_DEVICE or condition["protocol"] != LAPTOP_PROTOCOL
        or match["protocol_limit"] != LAPTOP_LIMIT or not has_synchronized_wall(condition)):
        raise ValueError("Comparison does not retain device, clock, and study limits")
    for name in ("baseline", "treatment"):
        points = match[name]["processes"]
        if len(points) != 3 or any(not {"gpu_p50_ms", "gpu_p95_ms", "wall_p50_ms", "wall_p95_ms"} <= row.keys()
                                   for row in points):
            raise ValueError("Wrong timing population or missing clock values")

    traces = []
    for run_id in TRACES:
        result = invoke("summarize_trace", {"run_id": run_id})
        fields, digest = trace_measurements(result.data)
        if result.data["study_context"] != {"device": LAPTOP_DEVICE, "protocol": LAPTOP_PROTOCOL, "protocol_limit": LAPTOP_LIMIT}:
            raise ValueError("Registered Trace lacks diagnostic context")
        traces.append({"run_id": run_id, "metrics": fields, "original_trace_sha256": digest})
    samples = sum(catalog.get_run_config(RunRequest(run_id=row["id"]))["config"]["args"]["samples"]
                  for row in runs if row["mode"] in {"eager", "graph"})
    if samples != 1800:
        raise ValueError("The release does not contain 1,800 registered timing observations")
    return {"cohort": LAPTOP_COHORT, "device": LAPTOP_DEVICE, "runs": len(runs), "modes": modes,
            "timing_samples": samples, "comparative_protocol": LAPTOP_PROTOCOL, "trace_summaries": traces,
            "representative_receipts": receipts}
