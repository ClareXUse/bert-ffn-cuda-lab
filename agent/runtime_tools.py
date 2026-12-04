"""Bounded projections of the seven read-only tools for the model."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, JsonValue, ValidationError, model_validator

from .code_index import CodeRequest, search_code
from .evidence import CompareRequest, EvidenceCatalog, EvidenceError, EvidenceRequest, RunRequest, has_synchronized_wall
from .retrieval import SearchRequest, search_docs
from .telemetry import collect_worker_stages, phase, ranked_fields
from .trace_window_evidence import TraceRequest


class ListRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cohort: str | None = Field(default=None, max_length=80)
    case: str | None = Field(default=None, max_length=80)
    shape: str | None = Field(default=None, max_length=80, pattern=r"^(encoder|ffn)-b[1-9][0-9]*-s[1-9][0-9]*$")
    mode: Literal["eager", "graph", "profile", "precision"] | None = None
    warmup: int | None = Field(default=None, ge=1, le=1000)
    limit: int = Field(default=12, ge=1, le=18)


class DocRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=500)
    version: str | None = Field(default=None, max_length=64)
    kind: Literal["official_docs", "experiment_report", "review_case"] | None = None
    limit: int = Field(default=2, ge=1, le=3)


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source_id: str = Field(max_length=300)
    url: HttpUrl
    title: str = Field(max_length=240)
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    kind: Literal["official_docs", "experiment_report", "review_case", "code", "experiment"]


class ToolError(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    code: str
    message: str


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    status: Literal["ok", "error"]
    data: JsonValue = None
    sources: list[Source] = Field(default_factory=list, max_length=12)
    error: ToolError | None = None

    @model_validator(mode="after")
    def check_shape(self):
        if self.status == "ok" and (self.error is not None or self.data is None):
            raise ValueError("Successful tool output requires data and no error")
        if self.status == "error" and (self.error is None or self.data is not None or self.sources):
            raise ValueError("Failed tool output requires an error and carries no evidence")
        return self


MAX_TOOL_REQUEST = 8 * 1024
MAX_TOOL_REPLY = 64 * 1024
TOOL_OPERATIONAL_ERRORS = {"tool_timeout", "tool_failed", "tool_busy"}
REGISTERED_TOOL_ERRORS = {"no_runs", "no_match", "unknown_run", "config_conflict", "evidence_unavailable",
                          "unknown_evidence", "source_version_missing"}


class WorkerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str
    arguments: dict[str, JsonValue]


class WorkerReply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    result: ToolResult
    stages: list[JsonValue] = Field(default_factory=list, max_length=12)


TOOLS: dict[str, tuple[type[BaseModel], str]] = {
    "list_runs": (ListRequest, "Find registered run IDs by cohort, exact case, shape, mode and warmup. "
                  "Shape uses scope-bN-sN, for example ffn-b8-s512, and spans precision variants. "
                  "Leave case unset when discovering a registered key by shape. "
                  "Native baselines: 3090-windows-20261201-01 and 3090-wsl-20261201-01. "
                  "Legacy cohort: 3090-round02-20261201-01. Controlled cohort: 3090-p00-20261202-02."),
    "get_run_config": (RunRequest, "Read a run's model, source and protocol, with per-round timing for native baselines."),
    "compare_runs": (CompareRequest, "Recompute two comparable conditions from raw CSV. Use registered exemplar run IDs from list_runs; reports process P50s, spread and a signed change in ms."),
    "summarize_trace": (TraceRequest, "Get a registered profile run's summary. Set view=window to read the "
                       "capture boundary and same-host-range kernel linkage. Use annotation for a registered "
                       "bert.layer.N.ffn marker within an encoder trace."),
    "get_evidence": (EvidenceRequest, "Verify an exact registered evidence ID returned by a data tool, then retrieve compact content and a pinned citation."),
    "search_docs": (DocRequest, "Search documents lexically. Use short English API/section terms for PyTorch docs. Use the exact requested version (default official version: 2.7); do not substitute."),
    "search_code": (CodeRequest, "Find code at the source commit of a registered run ID; optional exact file and function. Search keywords or identifiers."),
}


def unresolved_tool_failure(trace):
    """Select the most recent worker failure not resolved by the same call."""
    resolved = []
    for index in range(len(trace) - 1, -1, -1):
        row = trace[index]
        name = row.get("name")
        if row.get("event") != "tool" or not isinstance(name, str) or name not in TOOLS:
            continue
        signature = name, row.get("effective_arguments", row.get("arguments"))
        receipt = row["result"]
        code = (receipt.get("error") or {}).get("code")
        if code in TOOL_OPERATIONAL_ERRORS and signature not in resolved:
            return {"code": code, "tool": name, "trace_index": index}
        if receipt["status"] == "ok" or code in REGISTERED_TOOL_ERRORS:
            resolved.append(signature)
    return None


def schemas():
    definitions = []
    for name, (request, description) in TOOLS.items():
        schema = request.model_json_schema()
        # Titles repeat the field names and consume model context.
        schema.pop("title", None)
        for field in schema.get("properties", {}).values():
            field.pop("title", None)
        definitions.append({"type": "function", "function": {
            "name": name, "description": description, "parameters": schema}})
    return definitions


def failure(code, message):
    return ToolResult(status="error", error=ToolError(code=code, message=message))


def project_docs(result):
    if not result["hits"]:
        return failure(result["status"], "No matching evidence in the requested version and scope.")
    sources, data = [], []
    for hit in result["hits"][:3]:
        source = hit["source"]
        sources.append(Source(source_id=hit["id"], url=hit["url"], title=hit["section"][:240],
                              sha256=source["source_digest"], kind=source["kind"]))
        data.append({"version": source["version"], "excerpt": hit["body"][:1200]})
    return ToolResult(status="ok", data=data, sources=sources)


def argument_expectation(field):
    if "anyOf" in field:
        return " or ".join(argument_expectation(option) for option in field["anyOf"])
    if "const" in field:
        return json.dumps(field["const"], ensure_ascii=False)
    if "enum" in field:
        return "one of " + ", ".join(json.dumps(value, ensure_ascii=False) for value in field["enum"])
    kind = field.get("type")
    if kind == "integer":
        lower, upper = field.get("minimum"), field.get("maximum")
        if lower is not None and upper is not None:
            return f"an integer between {lower} and {upper} inclusive"
        if lower is not None:
            return f"an integer of at least {lower}"
        if upper is not None:
            return f"an integer of at most {upper}"
        return "an integer"
    if kind == "string":
        if "pattern" in field:
            return f"a string matching {field['pattern']}"
        lower, upper = field.get("minLength"), field.get("maxLength")
        if lower is not None and upper is not None:
            return f"a string with {lower} to {upper} characters"
        if lower is not None:
            return f"a string with at least {lower} characters"
        if upper is not None:
            return f"a string with at most {upper} characters"
        return "a string"
    return "null" if kind == "null" else "a value allowed by the tool schema"


def argument_feedback(model, error):
    schema = model.model_json_schema()
    properties = schema["properties"]
    notes = []
    # Use validator locations only to select fields from the registered schema.
    # Unknown field names and supplied values never enter the feedback.
    for item in error.errors(include_url=False, include_context=False, include_input=False)[:4]:
        path = item["loc"]
        if not path:
            note = "arguments must be a JSON object"
        elif item["type"] == "extra_forbidden" or path[0] not in properties:
            note = "remove unsupported fields; allowed fields are " + ", ".join(properties)
        else:
            name = path[0]
            prefix = "required; expected " if item["type"] == "missing" else "expected "
            note = f"{name}: {prefix}{argument_expectation(properties[name])}"
        if note not in notes:
            notes.append(note)
    return "Arguments failed the schema: " + "; ".join(notes) + "."


def validate_call(name: str, arguments: Any):
    if name not in TOOLS:
        return failure("unknown_tool", "Use one of the registered read-only tools.")
    request = TOOLS[name][0]
    try:
        return request.model_validate(arguments, strict=True)
    except ValidationError as exc:
        return failure("invalid_arguments", argument_feedback(request, exc))


def artifact(ref):
    return Source(source_id=ref["id"], url=ref["url"], title=ref["file"].split("/")[-1],
                  sha256=ref["sha256"], kind="experiment")


def comparison(result):
    data = {k: result[k] for k in ("unit", "condition", "relative_change_percent", "denominator_ms", "protocol_limit")}
    refs = []
    process_fields = ("id", "samples", "gpu_p50_ms", "gpu_p95_ms", "p95_over_p50")
    wall_fields = ("wall_p50_ms", "wall_p95_ms") if has_synchronized_wall(data["condition"]) else ()
    for name in ("baseline", "treatment"):
        group = result[name]
        data[name] = {k: group[k] for k in ("mode", "process_p50_median", "process_p50_ms_range")}
        data[name]["processes"] = [
            {k: p[k] for k in process_fields} | {k: p[k] for k in wall_fields if k in p}
            for p in group["processes"]]
        refs.extend(artifact(p["sources"][1]) for p in group["processes"])
    return data, refs


def dispatch(catalog, corpus, name, argument):
    request = validate_call(name, argument)
    if isinstance(request, ToolResult):
        return request
    try:
        if name == "search_docs":
            return project_docs(search_docs(corpus, None, None, SearchRequest(**request.model_dump(), method="bm25")))
        elif name == "search_code":
            with phase("retrieval.code") as metrics:
                result = search_code(catalog.db_path, catalog, request)
                ranked_fields(metrics, [(hit["id"], None) for hit in result["hits"]])
        elif name == "list_runs":
            filters = request.model_dump(exclude={"limit", "shape"}, exclude_none=True)
            matching = [row for row in catalog.list_runs()
                        if all(row[k] == v for k, v in filters.items()) and
                        (not request.shape or row["case"] == request.shape or row["case"].startswith(request.shape + "-"))]
            if not matching:
                return failure("no_runs", "No registered runs match these filters.")
            rows = [{k: row[k] for k in ("id", "case", "mode", "warmup", "protocol")}
                    for row in matching[:request.limit]]
            return ToolResult(status="ok", data={"matches": len(matching), "runs": rows})
        else:
            result = getattr(catalog, name)(request)
        if name == "search_code":
            if not result["hits"]:
                return failure(result["status"], "No matching evidence in the requested version and scope.")
            refs = []
            data = []
            for hit in result["hits"][:3]:
                refs.append(Source(source_id=hit["id"], url=hit["url"], title=hit["file"] + ":" + hit["symbol"],
                                   sha256=hit["content_sha256"], kind="code"))
                data.append({"commit": hit["commit"], "line_start": hit["line_start"],
                             "line_end": hit["line_end"], "excerpt": hit["context"][:2300]})
        elif name == "compare_runs":
            data, refs = comparison(result)
        elif name == "get_run_config":
            config = result["config"]
            data = {k: config[k] for k in ("source_commit", "model_commit", "timer", "correctness_note") if k in config}
            data["protocol"] = result["run"]["protocol"]
            data["protocol_limit"] = result["protocol_limit"]
            if "device" in result:
                data["device"] = result["device"]
                data["source_dirty"] = config["source_dirty"]
            if "study_context" in result:
                data.update(run_id=request.run_id, study_context=result["study_context"])
                data.update({field: result[field] for field in ("native_timing", "excluded_timing_rounds", "profile_capture")
                             if field in result})
            data["args"] = {k: config["args"][k] for k in ("mode", "scope", "batch", "sequence", "dtype", "warmup", "samples")}
            data["stages"] = [{k: v for k, v in stage.items() if k not in
                               {"started_unix", "finished_unix", "elapsed_seconds"}}
                              for stage in config.get("stages", ())]
            if config.get("stages"):
                data["output_checks"] = {key: config[key] for key in
                                         ("pre_measurement_check", "post_measurement_check") if key in config}
            data["evidence_ids"] = sorted(result["run"]["files"].values())
            refs = [artifact(ref) for ref in (result["source"], *result.get("extra_sources", ()))]
        elif name == "get_evidence":
            ref = artifact(result["source"])
            content = result["content"]
            data = {"format": result["source"]["file"].split(".")[-1], "evidence_id": ref.source_id}
            if isinstance(content, dict):
                data["scalars"] = {k: v for k, v in content.items()
                                   if isinstance(v, (bool, float, int)) or (isinstance(v, str) and len(v) <= 180)}
            refs = [ref]
        elif name == "summarize_trace" and request.view == "window":
            data = result["window_data"]
            refs = [artifact(ref) for ref in result["sources"]]
        else:
            data = {k: result[k] for k in ("status", "unit", "original_trace_sha256")}
            gaps = result["summaries"].get("gaps.json", {})
            data["kernel_events"] = gaps.get("kernel_events", result["summaries"].get("metadata.json", {}).get("kernel_events"))
            data["kernel_union_us"] = gaps.get("kernel_union_us")
            data["gaps_within_kernel_span_us"] = gaps.get("gaps_within_kernel_span_us")
            data["kernel_duration_sum_us"] = result["summaries"].get("kernels.json", {}).get("total_kernel_us")
            data["notes"] = "Kernel interval/union statistics are distinct from end-to-end latency."
            if "study_context" in result:
                data["study_context"] = result["study_context"]
            refs = [artifact(x) for x in result["sources"].values()]
        return ToolResult(status="ok", data=data, sources=refs)
    except EvidenceError as exc:
        return failure(exc.code, str(exc)[:240])


def serve_stream(catalog, corpus, timing, incoming, outgoing):
    """Handle bounded, sequential frames and exit on a framing error."""
    while raw := incoming.readline(MAX_TOOL_REQUEST + 1):
        if len(raw) > MAX_TOOL_REQUEST or not raw.endswith(b"\n"):
            return 2
        try:
            request = WorkerRequest.model_validate_json(raw)
        except ValidationError:
            return 2
        if timing:
            with collect_worker_stages() as stages:
                result = dispatch(catalog, corpus, request.name, request.arguments)
        else:
            result = dispatch(catalog, corpus, request.name, request.arguments)
            stages = []
        reply = WorkerReply(result=result, stages=stages).model_dump_json().encode("utf-8") + b"\n"
        if len(reply) > MAX_TOOL_REPLY:
            return 2
        outgoing.write(reply)
        outgoing.flush()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--stream", action="store_true")
    paths = parser.parse_args()
    catalog = EvidenceCatalog(paths.root, paths.db)
    if paths.stream:
        return serve_stream(catalog, paths.corpus, paths.timing, sys.stdin.buffer, sys.stdout.buffer)
    payload = json.load(sys.stdin)
    if paths.timing:
        with collect_worker_stages() as phases:
            response = dispatch(catalog, paths.corpus, payload["name"], payload["arguments"])
        print("PROFILER_STAGES " + json.dumps(phases, ensure_ascii=True), file=sys.stderr)
    else:
        response = dispatch(catalog, paths.corpus, payload["name"], payload["arguments"])
    print(response.model_dump_json())


if __name__ == "__main__":
    raise SystemExit(main())
