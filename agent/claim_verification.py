"""Claim contracts for P07. Recompute what can be checked and mark its limits."""

from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .corpus import profiler_26_registration, profiler_upstream_registration
from .evidence import (
    LAPTOP_COHORT, LAPTOP_DEVICE, LAPTOP_LIMIT, LAPTOP_PROTOCOL, NATIVE_LAPTOP, NATIVE_PROTOCOLS, NATIVE_TRACE_COHORTS, NATIVE_WINDOWS, NATIVE_WSL,
    has_synchronized_wall,
)
from .native_baseline import NATIVE_TRACE_ARTIFACTS, NATIVE_TRACE_METRICS, native_context
from .trace_window_evidence import ANNOTATION_PATTERN, expected_sources, matches_projection, registry

LEGACY = "3090-round02-20261201-01"
CONTROLLED = "3090-p00-20261202-02"
WINDOWS_PROFILE_RUN = f"{NATIVE_WINDOWS}/024-ffn-b1-s128-fp32-profile-w10-p0"
GRAPH_DOC = "https://docs.pytorch.org/docs/2.7/notes/cuda.html"
GRAPH_TEXT = "PyTorch 2.7 文档说明，CUDA Graph 用一次 cudaGraphLaunch 提交图，可减少主机侧逐次提交开销。"
TRACE_METRICS = {
    "kernel_events": ("Kernel 事件数", "count"),
    "kernel_duration_sum_us": ("Kernel 持续时间之和", "us"),
    "kernel_union_us": ("Kernel 区间并集", "us"),
    "gaps_within_kernel_span_us": ("首尾 Kernel 时间窗内的空档", "us"),
}
TRACE_ARTIFACTS = ("gaps.json", "kernels.json", "metadata.json")
TIMING_PERCENTILES = ("p50", "p95")
GPU_EVENT = "gpu_event"
SYNCHRONIZED_WALL = "synchronized_wall"
TimingBasis = Literal["gpu_event", "synchronized_wall"]
TimingPercentile = Literal["p50", "p95"]
TimingField = Literal["baseline_p50", "treatment_p50", "relative_change_percent",
                      "baseline_p95", "treatment_p95", "relative_p95_change_percent"]
SCHEMA = """Return only compact JSON {"status":"answered","claims":[...]}, or
{"status":"insufficient_evidence","claims":[]}. Never put prose or URLs in the JSON.
Use these claim shapes, each with citations of relevant E IDs only:
{"kind":"measurement","receipt":"T3","cohort":"exact cohort","case":"case from condition","warmup":100,"field":"baseline_p50|treatment_p50|relative_change_percent|baseline_p95|treatment_p95|relative_p95_change_percent","unit":"ms or %","display":"2.57","denominator_ms":null,"reading":"observed_only","citations":["E1"]}
For relative_change_percent use unit "%" and set denominator_ms to the eager baseline median as
a decimal string. For each measurement use decimal strings rounded to 2-6 places.
For relative_p95_change_percent use the eager process P95 median as denominator. GPU Event percentiles
are medians across per-process percentiles. They cannot establish end-to-end or host latency.
Set "basis":"synchronized_wall" for the verified wall_ms sample clock. Use the same clock and percentile
for both modes and the denominator. Omit basis for GPU Event. Neither clock measures end-to-end requests.
Choose one option when the examples use "or" or "|". Those are not literal option values.
For an eager/Graph comparison that asks for medians and relative difference, prefer this one shape:
{"kind":"timing_summary","receipt":"T3","cohort":"exact cohort","case":"case from condition","warmup":100,"citations":["E1","E4"]}
Cite at least one CSV from each mode. The controller fills the numbers, denominator and protocol limit.
For P95 use "percentiles":["p95"]; for both use "percentiles":["p50","p95"]. Omit for P50 only.
For a native RTX 3090 baseline use the registered get_run_config result:
{"kind":"native_timing","receipt":"T2","run_id":"exact registered run ID","basis":"gpu_event","percentiles":["p95"],"citations":["E1","E2","E3"]}
Cite its metadata, raw.csv and summary.csv. Select synchronized_wall for the wall clock; optionally set round to 0 or 1.
The controller renders each requested round separately. A native eager baseline has no matched treatment.
For registered profiler traces use
{"kind":"trace_summary","receipt":"T2","run_id":"exact registered run ID","citations":["E1","E2","E4"]}
Cite kernels.json and metadata.json plus gaps.json or the native WSL trace-manifest.json from that run.
The controller renders interval units and limits.
For capture boundaries and host-marker linkage, use summarize_trace with view=window:
{"kind":"trace_window","receipt":"T2","run_id":"exact registered run ID","citations":["E1","E2"]}
Use the same annotation if selected. Cite the audited window and original manifest from this receipt.
Do not add a protocol claim just to state the comparison limit. A protocol claim requires separate
code and run evidence for a question about preparation or sampling order.
{"kind":"documentation","fact":"cuda_graph_launch","version":"2.7","citations":["E1"]}
Use a registered documentation fact ID. Cite the source that directly states that fact, not related examples.
{"kind":"protocol","fact":"legacy_sequence or controlled_sequence","cohort":"exact cohort","citations":["E1","E2"]}
For legacy_sequence cite the code containing extra replay warmup, the code containing interleaved
CSV/output checks, and a legacy timing CSV or metadata. For controlled_sequence cite both modes'
metadata and timing_protocol.py measure. Do not include unrelated citations.
{"kind":"hypothesis","topic":"host_submission or background_gpu_activity","citations":["E1"]}
{"kind":"next_experiment","topic":"matched_warmup or capture_timing_followup","citations":["E1"]}
Provide whichever claims the question needs, at most six. Timing comparisons must reuse compare_runs
receipt values. A receipt identifies verified tool output, not a citation; keep both. The controller
renders factual prose after checks. If a check fails, fix it using existing evidence or get a missing source."""


class ClaimError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class ScopedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    citations: list[str] = Field(min_length=1, max_length=12)


Rounded = Annotated[str, Field(pattern=r"^-?(?:0|[1-9][0-9]{0,9})\.[0-9]{2,6}$")]


class Measurement(ScopedClaim):
    kind: Literal["measurement"]
    receipt: str = Field(pattern=r"^T[1-8]$")
    cohort: str = Field(min_length=1, max_length=80)
    case: str = Field(min_length=1, max_length=80)
    warmup: int = Field(ge=1)
    field: TimingField
    unit: str = Field(max_length=8)
    display: Rounded
    denominator_ms: Rounded | None = None
    reading: Literal["observed_only", "causal_gain"] = "observed_only"
    basis: TimingBasis | None = None


class TimingSummary(ScopedClaim):
    kind: Literal["timing_summary"]
    receipt: str = Field(pattern=r"^T[1-8]$")
    cohort: str = Field(min_length=1, max_length=80)
    case: str = Field(min_length=1, max_length=80)
    warmup: int = Field(ge=1)
    percentiles: list[TimingPercentile] | None = Field(default=None, min_length=1, max_length=2)
    basis: TimingBasis | None = None


class NativeTiming(ScopedClaim):
    kind: Literal["native_timing"]
    receipt: str = Field(pattern=r"^T[1-8]$")
    run_id: str = Field(min_length=1, max_length=160)
    basis: TimingBasis
    percentiles: list[TimingPercentile] = Field(min_length=1, max_length=2)
    round: int | None = Field(default=None, ge=0, le=1)


class Official(ScopedClaim):
    kind: Literal["documentation"]
    fact: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    version: str = Field(min_length=1, max_length=25)


class TraceSummary(ScopedClaim):
    kind: Literal["trace_summary"]
    receipt: str = Field(pattern=r"^T[1-8]$")
    run_id: str = Field(min_length=1, max_length=160)


class TraceWindow(ScopedClaim):
    kind: Literal["trace_window"]
    receipt: str = Field(pattern=r"^T[1-8]$")
    run_id: str = Field(min_length=1, max_length=160)
    annotation: str | None = Field(default=None, pattern=ANNOTATION_PATTERN)


class ProfileCapture(ScopedClaim):
    kind: Literal["profile_capture"]
    receipt: str = Field(pattern=r"^T[1-8]$")
    run_id: Literal[WINDOWS_PROFILE_RUN]


class Protocol(ScopedClaim):
    kind: Literal["protocol"]
    fact: Literal["legacy_sequence", "controlled_sequence"]
    cohort: str = Field(min_length=1, max_length=80)


class Hypothesis(ScopedClaim):
    kind: Literal["hypothesis"]
    topic: Literal["host_submission", "background_gpu_activity"]


class NextExperiment(ScopedClaim):
    kind: Literal["next_experiment"]
    topic: Literal["matched_warmup", "capture_timing_followup"]


Claim = Annotated[Measurement | TimingSummary | NativeTiming | TraceSummary | TraceWindow | ProfileCapture | Official | Protocol | Hypothesis | NextExperiment,
                  Field(discriminator="kind")]


class ProposedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["answered", "insufficient_evidence"]
    claims: list[Claim] = Field(max_length=6)


def require(condition, code, message):
    if not condition:
        raise ClaimError(code, message)


def rounded(value, display):
    number = Decimal(display)
    return Decimal(str(value)).quantize(Decimal(1).scaleb(number.as_tuple().exponent),
                                        rounding=ROUND_HALF_UP) == number


def snapshot_digests():
    documents = json.loads(Path(__file__).with_name("corpus-observed.json").read_bytes())["documents"]
    return {d["url"]: (d["version"], d["source_digest"]) for d in documents if d["active"]}


def official_facts(version="2.7"):
    base = Path(__file__).parent
    graphs = {"description": "single cudaGraphLaunch and repeated host submissions (Why CUDA Graphs)",
              "version": "2.7", "text": GRAPH_TEXT,
              "proofs": json.loads((base / "official-claim-proofs.json").read_bytes())}
    profilers = json.loads((base / "official-profiler-facts.json").read_bytes())
    diagnostics = json.loads((base / "official-diagnostic-facts.json").read_bytes())
    facts = {"cuda_graph_launch": graphs, **profilers, **diagnostics}
    if version == "2.7":
        return facts
    if registration := profiler_upstream_registration(version):
        return registration["facts"]
    if version != "2.6":
        return {}
    registration = profiler_26_registration()
    restricted = {}
    for name in registration["equivalent_facts"]:
        fact = facts[name]
        restricted[name] = {**fact, "version": version, "text": fact["text"].replace("PyTorch 2.7", "PyTorch 2.6", 1),
                            "proofs": [profiler_26_proof(proof, registration["article"]) for proof in fact["proofs"]]}
    return restricted


def profiler_26_proof(proof, article):
    # The other release must contain the same hashed excerpt at the registered section and ordinal.
    return {**proof, "id": article["revision_id"] + ":" + proof["id"].rsplit(":", 1)[1],
            "url": article["url"] + "#" + proof["url"].split("#", 1)[1], "source_digest": article["source_digest"]}


def official_document_sections():
    return json.loads(Path(__file__).with_name("official-document-sections.json").read_bytes())


def document_prompt(version=None):
    return "\nRegistered documentation facts (exact ID and evidence scope):\n" + "\n".join(
        f"- {key} ({item['version']}): {item['description']}" for key, item in official_facts(version or "2.7").items()
    )


def legacy_signals(excerpt):
    return (["extra_replay_warmup"] if "for _ in range(a.warmup):graph.replay()" in excerpt else []) + (
        ["interleaved_csv_and_check"] if "writer.writerow" in excerpt and "assert_close" in excerpt else [])


def timing_basis(value):
    return value or GPU_EVENT


def trace_measurements(data):
    trace_hash = data.get("original_trace_sha256")
    require(data.get("unit") == "microseconds" and isinstance(trace_hash, str)
            and re.fullmatch(r"[a-f0-9]{64}", trace_hash), "trace_identity_missing",
            "A registered trace SHA-256 and microsecond unit are required")
    metrics = []
    native = data.get("study_context", {}).get("protocol") in {NATIVE_PROTOCOLS[cohort] for cohort in NATIVE_TRACE_COHORTS}
    for field, (_, unit) in TRACE_METRICS.items():
        value = data.get(field)
        if native and field not in NATIVE_TRACE_METRICS:
            require(value is None, "trace_identity_missing", "Native WSL summaries do not publish interval boundaries")
            continue
        require(type(value) in ({int} if unit == "count" else {int, float}) and math.isfinite(value) and value >= 0,
                "trace_metric_unavailable", "The registered trace lacks a required interval metric")
        metrics.append({"field": field, "value": value, "unit": unit})
    return metrics, trace_hash


def trace_artifacts(run_id):
    return NATIVE_TRACE_ARTIFACTS if run_id.split("/", 1)[0] in NATIVE_TRACE_COHORTS else TRACE_ARTIFACTS


def trace_summary_text(metrics):
    text = []
    for row in metrics:
        value = row["value"]
        shown = f"{value} 个" if row["unit"] == "count" else f"{value:.3f} us"
        text.append(f"{TRACE_METRICS[row['field']][0]}为 {shown}。")
    fields = {row["field"] for row in metrics}
    if fields == TRACE_METRICS.keys():
        text.append("时长总和可重复累计重叠区间，并集只计一次重叠，空档仅在首尾 Kernel 的时间窗内。"
                    "这些指标无法单独证明端到端延迟或空档原因。")
    else:
        if "kernel_duration_sum_us" in fields:
            text.append("时长总和可重复累计重叠区间。")
        if "kernel_union_us" in fields:
            text.append("区间并集只计一次重叠。")
        if fields.intersection({"kernel_duration_sum_us", "kernel_union_us"}):
            text.append("这些记录无法单独确定端到端延迟。")
        if "gaps_within_kernel_span_us" in fields:
            text.append("空档仅在首尾 Kernel 的时间窗内，单凭这项记录无法归因。")
    return "".join(text)


def process_percentile_median(group, basis, percentile):
    if basis == GPU_EVENT and percentile == "p50":
        return group["process_p50_median"]
    column = f"{'wall' if basis == SYNCHRONIZED_WALL else 'gpu'}_{percentile}_ms"
    values = [row.get(column) for row in group["processes"]]
    if values and all(type(value) in {int, float} and math.isfinite(value) and value > 0 for value in values):
        return median(values)
    return None


def compact_receipt(name, data, refs):
    """Keep evidence IDs adjacent to the facts they support in the model context."""
    if name == "compare_runs":
        base = len(data["baseline"]["processes"])
        groups = {}
        for key, items in (("baseline", refs[:base]), ("treatment", refs[base:])):
            groups[key] = {k: data[key][k] for k in ("mode", "process_p50_median")}
            groups[key]["citation_ids"] = [item["id"] for item in items]
            if (tail := process_percentile_median(data[key], GPU_EVENT, "p95")) is not None:
                groups[key]["process_p95_median"] = tail
            if has_synchronized_wall(data["condition"]):
                groups[key][SYNCHRONIZED_WALL] = {metric: value for metric in TIMING_PERCENTILES
                    if (value := process_percentile_median(data[key], SYNCHRONIZED_WALL, metric)) is not None}
        compact = {k: data[k] for k in ("unit", "condition", "denominator_ms", "relative_change_percent",
                                      "protocol_limit")} | groups
        baseline, treatment = (group.get("process_p95_median") for group in groups.values())
        if baseline is not None and treatment is not None:
            compact.update(p95_denominator_ms=baseline, relative_p95_change_percent=100 * (treatment - baseline) / baseline)
        if has_synchronized_wall(data["condition"]):
            wall = [group[SYNCHRONIZED_WALL] for group in groups.values()]
            compact[SYNCHRONIZED_WALL] = {metric: {"denominator_ms": wall[0][metric],
                "relative_change_percent": 100 * (wall[1][metric] - wall[0][metric]) / wall[0][metric]}
                for metric in TIMING_PERCENTILES if all(metric in side for side in wall)}
        return compact
    if name in {"search_docs", "search_code"}:
        compact = []
        for ref, row in zip(refs, data):
            fields = {k: v for k, v in row.items() if k != "excerpt"}
            excerpt = row["excerpt"]
            fields["citation_id"] = ref["id"]
            fields["section_or_symbol"] = ref["title"]
            fields["excerpt"] = excerpt[:450]
            if name == "search_code":
                markers = legacy_signals(excerpt)
                if all(word in excerpt for word in ("formal_warmup", "sampling",
                                                     "post_measurement_check", "write_csv")):
                    markers.append("controlled_timing_stages")
                fields["protocol_markers"] = markers
            compact.append(fields)
        return compact
    return data


class VerifyClaims:
    def __init__(self, evidence, trace, *, cohort=None, docs_version=None, trace_projection=None):
        self.evidence = evidence
        self.cohort = cohort
        self.docs_version = docs_version
        self.trace_projection = trace_projection
        self.receipts = {}
        self.proofs = {}
        self.snapshots = snapshot_digests()
        article = profiler_26_registration()["article"]
        self.snapshots[article["url"]] = (article["version"], article["source_digest"])
        for version in ("2.5.1", "1.11.0"):
            for entry in profiler_upstream_registration(version)["documents"]:
                article = entry["article"]
                self.snapshots[article["url"]] = (article["version"], article["source_digest"])
        for event in trace:
            if event.get("event") != "tool" or event["result"]["status"] != "ok":
                continue
            if event.get("receipt"):
                self.receipts[event["receipt"]] = event
            for index, label in enumerate(event.get("reference_ids", [])):
                self.proofs.setdefault(label, []).append((event, index))

    def sources(self, citations):
        require(len(citations) == len(set(citations)), "duplicate_citation", "Citations must be distinct")
        refs = {}
        for label in citations:
            source = self.evidence.get(label)
            result_sources = [e["result"]["sources"][i] for e, i in self.proofs.get(label, [])]
            require(source is not None and source in result_sources, "citation_unregistered",
                    f"{label} was not issued with successful evidence")
            require(bool(re.fullmatch(r"[a-f0-9]{64}", source.get("sha256") or "")),
                    "source_hash_missing", f"{label} has no valid source hash")
            if source["kind"] in {"official_docs", "experiment_report", "review_case"}:
                page = source["url"].split("#", 1)[0]
                snapshot = self.snapshots.get(page)
                require(snapshot and snapshot[1] == source["sha256"], "source_hash_mismatch",
                        f"{label} does not match the pinned document snapshot")
                if source["kind"] == "official_docs" and self.docs_version:
                    require(self.docs_version == snapshot[0], "document_version_conflict",
                            f"{label} is outside requested version {self.docs_version}")
            if source["kind"] == "experiment" and self.cohort:
                require(source["source_id"].startswith(self.cohort + "/"), "cohort_conflict",
                        f"{label} belongs to a different run cohort")
            if source["kind"] == "code" and self.cohort:
                require(all(self.args(e).get("run_id", "").startswith(self.cohort + "/")
                            for e, _ in self.proofs[label] if e["name"] == "search_code"),
                        "cohort_conflict", f"{label} came from code in a different cohort")
            refs[label] = source
        return refs

    @staticmethod
    def args(event):
        return event.get("effective_arguments", event["arguments"])

    def measurement(self, claim, refs):
        require(claim.reading == "observed_only", "causal_inference_unsupported",
                "An observed Graph/eager comparison cannot establish causal gains")
        receipt = self.receipts.get(claim.receipt)
        require(receipt and receipt["name"] == "compare_runs", "measurement_receipt_missing",
                "Use a successful compare_runs receipt")
        data = receipt["result"]["data"]
        condition = data["condition"]
        require(claim.cohort == condition["cohort"] and claim.case == condition["case"]
                and claim.warmup == condition["warmup"]
                and (not self.cohort or claim.cohort == self.cohort),
                "comparison_scope_conflict", "Cohort, case or warmup differs from the receipt")
        groups = [data["baseline"], data["treatment"]]
        labels = receipt["reference_ids"]
        left = labels[:len(groups[0]["processes"])]
        right = labels[len(left):]
        basis = timing_basis(claim.basis)
        wall = basis == SYNCHRONIZED_WALL
        if wall:
            require(has_synchronized_wall(condition), "timing_basis_unavailable", "No registered synchronized wall sample boundary")
        selected_percentile = "p95" if "p95" in claim.field else "p50"
        detailed = wall or selected_percentile == "p95"
        relative = claim.field.endswith("_percent")
        right_mode = claim.field.startswith("treatment_")
        allowed = labels if relative else right if right_mode else left
        require(set(refs).issubset(allowed), "irrelevant_citation",
                f"For {claim.field}, cite only these CSV IDs: {', '.join(allowed)}")
        percentile = selected_percentile.upper()
        clock = "同步墙钟" if wall else "GPU Event"
        if detailed or relative:
            require(groups[0]["mode"] == "eager" and groups[1]["mode"] == "graph", "comparison_direction_conflict",
                    "Use eager as baseline and Graph as treatment")
        if detailed:
            run_ids = [row.get("id") for group in groups for row in group["processes"]]
            require(all(run_ids) and len(run_ids) == len(set(run_ids)) == len(labels)
                    and [self.evidence[label]["source_id"] for label in labels if label in self.evidence]
                    == [f"{run_id}/raw.csv" for run_id in run_ids], "timing_percentile_unavailable",
                    "Each contributing process needs its registered timing CSV")
        if relative:
            require(set(refs).intersection(left) and set(refs).intersection(right), "missing_comparison_citation",
                    f"Relative change needs at least one baseline ID ({', '.join(left)}) "
                    f"and one treatment ID ({', '.join(right)})")
            require(claim.unit == "%", "measurement_unit_conflict", "Relative change uses %")
            if detailed:
                baseline, treatment = (process_percentile_median(group, basis, selected_percentile) for group in groups)
                require(baseline is not None and treatment is not None, "timing_percentile_unavailable",
                        "A process lacks the requested clock and percentile")
                denominator, value = baseline, 100 * (treatment - baseline) / baseline
            else:
                denominator, value = data["denominator_ms"], data["relative_change_percent"]
            require(claim.denominator_ms and rounded(denominator, claim.denominator_ms),
                    "denominator_conflict", "The denominator must be the receipt's baseline median in ms")
            description = (f"{clock} {percentile} 相对变化 {claim.display}%，"
                           f"分母为 eager 同口径的进程中位数 {claim.denominator_ms} ms")
        else:
            require(claim.unit == "ms", "measurement_unit_conflict", "Timing latency uses ms")
            require(claim.denominator_ms is None, "unexpected_denominator", "Absolute latency needs no denominator")
            group = groups[right_mode]
            value = process_percentile_median(group, basis, selected_percentile)
            require(value is not None, "timing_percentile_unavailable", "A process lacks the requested clock and percentile")
            denominator = None
            description = f"{group['mode']} 的进程 {clock} {percentile} 中位数为 {claim.display} ms"
        require(rounded(value, claim.display), "measurement_value_conflict", "The displayed number differs from the receipt")
        return {"text": description + "。", "citations": list(allowed),
                "comparison_condition": condition, "protocol_limit": data["protocol_limit"],
                "raw_value": value, "raw_denominator_ms": denominator}

    def timing_summary(self, claim, refs):
        receipt = self.receipts.get(claim.receipt)
        require(receipt and receipt["name"] == "compare_runs", "measurement_receipt_missing",
                "Use a successful compare_runs receipt")
        data = receipt["result"]["data"]
        basis = timing_basis(claim.basis)
        wall = basis == SYNCHRONIZED_WALL
        if wall:
            require(has_synchronized_wall(data["condition"]), "timing_basis_unavailable", "No registered synchronized wall sample boundary")
        require(data["baseline"]["mode"] == "eager" and data["treatment"]["mode"] == "graph",
                "comparison_direction_conflict", "Compare with eager as baseline and Graph as treatment")
        split = len(data["baseline"]["processes"])
        left, right = receipt["reference_ids"][:split], receipt["reference_ids"][split:]
        require(set(refs).issubset([*left, *right]) and set(refs).intersection(left) and set(refs).intersection(right),
                "missing_comparison_citation", "Cite only the comparison CSVs and include both modes")
        percentiles = claim.percentiles or ["p50"]
        require(len(percentiles) == len(set(percentiles)), "invalid_claim_set", "Percentiles must be distinct")
        fields = []
        for percentile in TIMING_PERCENTILES:
            if percentile not in percentiles:
                continue
            base, treatment = (process_percentile_median(data[key], basis, percentile) for key in ("baseline", "treatment"))
            require(base is not None and treatment is not None, "timing_percentile_unavailable",
                    "A process lacks the requested clock and percentile")
            ratio_field = "relative_p95_change_percent" if percentile == "p95" else "relative_change_percent"
            ratio = 100 * (treatment - base) / base if wall or percentile == "p95" else data["relative_change_percent"]
            fields.extend(((f"baseline_{percentile}", base, None, left),
                           (f"treatment_{percentile}", treatment, None, right),
                           (ratio_field, ratio, base, [*left, *right])))

        def display(number):
            return format(Decimal(str(number)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP), "f")

        condition = data["condition"]
        values, text = [], []
        scope = {"encoder": "完整编码器", "ffn": "FFN"}.get(condition.get("scope"))
        if scope and {"batch", "sequence", "dtype"} <= condition.keys():
            text.append(f"{scope} B{condition['batch']}/S{condition['sequence']}（{condition['dtype']}，"
                        f"{condition['warmup']} 次预热）。")
        for field, value, denominator, allowed in fields:
            selected = [label for label in allowed if label in refs]
            part = Measurement(kind="measurement", receipt=claim.receipt, cohort=claim.cohort, case=claim.case,
                               warmup=claim.warmup, field=field, unit="%" if denominator is not None else "ms",
                               display=display(value), denominator_ms=display(denominator) if denominator is not None else None,
                               citations=selected, basis=claim.basis)
            checked = self.measurement(part, {label: refs[label] for label in selected})
            values.append(part.model_dump(exclude={"basis"} if part.basis is None else None))
            text.append(checked["text"])
        if wall:
            text.append("墙钟从记录起始 CUDA Event 前开始，到结束 Event 同步返回为止，覆盖一次基准调用。")
        text.append("旧协议的 Graph 另有 replay 预热，采样间穿插检查和写入。差异用于探索。" if claim.cohort == LEGACY
                    else "两种模式的准备和执行路径不同。该差异是计时观察结果。")
        return {"text": "".join(text), "citations": [*left, *right], "measurements": values,
                "comparison_condition": condition, "protocol_limit": data["protocol_limit"]}

    def trace_summary(self, claim, refs):
        receipt = self.receipts.get(claim.receipt)
        require(receipt and receipt["name"] == "summarize_trace"
                and self.args(receipt)["run_id"] == claim.run_id and self.args(receipt).get("view") is None,
                "trace_receipt_mismatch",
                "Use a successful summarize_trace receipt from the requested run")
        expected = {f"{claim.run_id}/{filename}" for filename in trace_artifacts(claim.run_id)}
        require({ref["source_id"] for ref in refs.values()} == expected
                and set(refs) <= set(receipt["reference_ids"]) and all(ref["kind"] == "experiment" for ref in refs.values()),
                "trace_citation_mismatch", "Cite the registered gaps, kernels and metadata from this trace receipt")
        data = receipt["result"]["data"]
        metrics, trace_hash = trace_measurements(data)
        if self.trace_projection:
            run_id, fields = self.trace_projection
            require(claim.run_id == run_id, "trace_projection_run_mismatch", "Use the exact run requested for these trace metrics")
            metrics = [row for row in metrics if row["field"] in fields]
        verified = {"text": trace_summary_text(metrics), "citations": list(refs), "trace_metrics": metrics,
                    "original_trace_sha256": trace_hash}
        if claim.run_id.startswith(LAPTOP_COHORT + "/"):
            study = {"device": LAPTOP_DEVICE, "protocol": LAPTOP_PROTOCOL, "protocol_limit": LAPTOP_LIMIT}
            require(data.get("study_context") == study, "trace_identity_missing",
                    "The diagnostic trace needs the pinned device and study limits")
            verified["study_context"] = study
        cohort = claim.run_id.split("/", 1)[0]
        if cohort in NATIVE_TRACE_COHORTS:
            study = native_context(cohort)
            require(data.get("study_context") == study, "trace_identity_missing", "Missing pinned WSL profiler context")
            verified["study_context"] = study
        return verified

    def trace_window(self, claim, refs):
        receipt = self.receipts.get(claim.receipt)
        expected = {"run_id": claim.run_id, "view": "window"}
        if claim.annotation is not None:
            expected["annotation"] = claim.annotation
        require(receipt and receipt["name"] == "summarize_trace" and self.args(receipt) == expected,
                "trace_receipt_mismatch", "Use the window receipt for the exact profile run and annotation")
        pins = registry()
        data = receipt["result"]["data"]
        require(matches_projection(data, claim.run_id, claim.annotation, pins),
                "trace_identity_missing", "Window data differs from the registered projection")
        bound = {row["source_id"]: (row["sha256"], row["url"]) for row in refs.values()}
        require(set(refs) <= set(receipt["reference_ids"]) and all(row["kind"] == "experiment" for row in refs.values())
                and bound == expected_sources(claim.run_id, pins),
                "trace_citation_mismatch", "Cite both the audited window and original manifest from this receipt")
        host = data["host_range"]
        capture = data["capture_window"]
        events = data["recorded_events"]
        text = [f"{claim.run_id} 的采集窗口持续 {capture['duration_us']} µs。"]
        if not events["kernels"]:
            text.append(f"这份失败采集记录了 {events['cpu_ops']} 个 CPU 算子事件和 0 个 GPU kernel 事件，"
                        "没有可核对的 GPU 执行窗口。Windows 采集结果无法判定实际执行了多少 GPU kernel。")
        else:
            text.append(f"`{host['name']}` 的 {host['instances']} 次主机标记共关联 "
                        f"{host['linked_kernels']} 个 kernel，其中 "
                        f"{host['linked_kernel_intervals_overlapping_host_range']} 个与对应主机标记重叠，"
                        f"{host['linked_kernels_starting_at_or_after_host_range_end']} 个在对应标记结束时或之后启动。")
            if all(capture[field] == 0 for field in ("kernels_ending_at_or_before_start",
                    "kernel_intervals_crossing_start", "kernel_intervals_crossing_end", "kernels_starting_at_or_after_end")):
                text.append(f"该 Trace 记录的 {events['kernels']} 个 kernel 均在采集窗口内。")
            text.append(f"最后一个已记录 kernel 在采集起点后 "
                        f"{capture['kernel_window']['last_end_from_capture_start_us']} µs 结束。")
        return {"text": "".join(text), "citations": list(refs), "trace_window": data}

    def native_timing(self, claim, refs):
        receipt = self.receipts.get(claim.receipt)
        require(receipt and receipt["name"] == "get_run_config" and self.args(receipt)["run_id"] == claim.run_id,
                "measurement_receipt_missing", "Use the registered config receipt from this native run")
        cohort = claim.run_id.split("/",1)[0]
        data = receipt["result"]["data"]
        require(cohort in NATIVE_PROTOCOLS and (not self.cohort or self.cohort == cohort) and data.get("run_id") == claim.run_id
                and data.get("study_context") == native_context(cohort), "comparison_scope_conflict", "Native timing scope differs")
        expected = {f"{claim.run_id}/{name}" for name in ("metadata.json","raw.csv","summary.csv")}
        require({ref["source_id"] for ref in refs.values()} == expected and all(ref["kind"] == "experiment" for ref in refs.values())
                and set(refs) <= set(receipt["reference_ids"]), "irrelevant_citation", "Cite all three sources from the native timing receipt")
        rows = data.get("native_timing", [])
        excluded = data.get("excluded_timing_rounds", [])
        if excluded:
            require(cohort == NATIVE_LAPTOP and len(excluded) == 1 and len(rows) == 1 and excluded[0].get("round") in {0, 1}
                    and claim.round == 1 - excluded[0]["round"] and rows[0].get("round") == claim.round,
                    "timing_round_excluded", "The requested set contains an excluded clock-order observation")
        else:
            require([row.get("round") for row in rows] == [0, 1],
                    "timing_percentile_unavailable", "Both baseline rounds must be identified")
        require(len(set(claim.percentiles)) == len(claim.percentiles),
                "timing_percentile_unavailable", "Both baseline rounds must be identified")
        prefix = "wall" if claim.basis == SYNCHRONIZED_WALL else "gpu"
        label = "同步墙钟" if prefix == "wall" else "GPU Event"
        config = data["args"]
        study = data["study_context"]
        text = [f"{study['platform']}，{study['device']}，{config['scope']} B{config['batch']}/S{config['sequence']}，{config['dtype']}。"]
        values = []
        for row in rows:
            if claim.round is not None and row["round"] != claim.round:
                continue
            for percentile in claim.percentiles:
                value = row.get(f"{prefix}_{percentile}_ms")
                require(type(value) in {int,float} and math.isfinite(value) and value > 0 and row["samples"] == 50,
                        "timing_percentile_unavailable", "Missing measured baseline percentile")
                values.append({"round":row["round"],"basis":claim.basis,"percentile":percentile,"unit":"ms","value":value})
                text.append(f"第 {row['round']+1} 轮（50 条）{label} {percentile.upper()} 为 {value:.4f} ms。")
        text.append("两轮来自同一 eager 进程。计时覆盖一次基准调用，未测端到端服务延迟。")
        if excluded:
            text.append(f"第 {excluded[0]['round']+1} 轮因时钟顺序异常未纳入计时结论。")
        if study["source_dirty"]:
            text.append("采样元数据记录了工作树改动。")
        return {"text":"".join(text),"citations":list(refs),"native_metrics":values,"study_context":study}

    def profile_capture(self, claim, refs):
        receipt = self.receipts.get(claim.receipt)
        require(receipt and receipt["name"] == "get_run_config" and self.args(receipt).get("run_id") == claim.run_id,
                "capture_receipt_missing", "Use the registered Windows profile configuration receipt")
        data = receipt["result"]["data"]
        scope = data["args"]
        require(data.get("run_id") == claim.run_id and data.get("study_context") == native_context(NATIVE_WINDOWS)
                and (scope["mode"], scope["scope"], scope["batch"], scope["sequence"], scope["dtype"], scope["warmup"])
                == ("profile", "ffn", 1, 128, "float32", 10), "capture_scope_conflict", "Capture metadata differs from the registered run")
        proof = {f"{claim.run_id}/{name}" for name in ("metadata.json", "trace-manifest.json")}
        require(all(row["kind"] == "experiment" for row in refs.values())
                and set(refs) <= set(receipt["reference_ids"])
                and {row["source_id"] for row in refs.values()} == proof,
                "irrelevant_citation", "Cite both capture metadata and trace manifest for the registered run")
        capture = data.get("profile_capture", {})
        require(capture.get("status") == "failed" and type(capture.get("cuda_kernel_events")) is int
                and capture["cuda_kernel_events"] == 0 and type(capture.get("cpu_op_events")) is int
                and capture["cpu_op_events"] > 0, "capture_scope_conflict", "The failure receipt must record CPU events and zero CUDA kernel events")
        return {"text":f"RTX 3090 的 Windows 运行使用 PyTorch {data['study_context']['pytorch']}。"
                       f"已登记的 FP32 FFN 采集有 {capture['cpu_op_events']} 个 CPU 算子事件、0 个 CUDA kernel 事件，采集状态为失败。",
                "citations":list(refs), "capture":capture}

    def documentation(self, claim, refs):
        fact = official_facts(claim.version).get(claim.fact)
        if not fact:
            require(claim.fact not in official_facts(), "document_version_conflict",
                    "The fact is registered for a different document version")
            raise ClaimError("unsupported_document_fact", "Use a registered documentation fact ID")
        require(not self.docs_version or self.docs_version == claim.version, "document_version_conflict",
                "The fact is registered for a different document version")
        proofs = {row["id"]: row for row in fact["proofs"]}
        anchors = {row["url"] for row in fact["proofs"]}
        for label, source in refs.items():
            require(source["kind"] == "official_docs" and source["url"] in anchors,
                    "irrelevant_citation", f"{label} is outside the section registered for this documentation fact")
            expected = proofs.get(source["source_id"])
            excerpts = [e["result"]["data"][i]["excerpt"] for e, i in self.proofs[label]
                        if e["name"] == "search_docs" and e["result"]["data"][i].get("version") == claim.version]
            require(expected and source["sha256"] == expected["source_digest"]
                    and any(hashlib.sha256(text.encode()).hexdigest() == expected["excerpt_sha256"]
                            for text in excerpts),
                    "mechanism_evidence_missing", f"{label} is outside the pinned fact paragraph")
        return {"text": fact["text"], "citations": list(refs)}

    def protocol(self, claim, refs):
        expected = LEGACY if claim.fact == "legacy_sequence" else CONTROLLED
        require(claim.cohort == expected and (not self.cohort or claim.cohort == self.cohort),
                "comparison_scope_conflict", "This protocol claim does not describe the selected cohort")
        code, configs = [], []
        timing_evidence = False
        for label, ref in refs.items():
            related = []
            for e, i in self.proofs[label]:
                args = self.args(e)
                if e["name"] == "search_code" and args["run_id"].startswith(expected + "/"):
                    row = e["result"]["data"][i]
                    excerpt = row["excerpt"]
                    filename = "round2_probe.py:run" if expected == LEGACY else "timing_protocol.py:measure"
                    if ref["title"].endswith(filename):
                        if expected == LEGACY and not legacy_signals(excerpt):
                            continue
                        related.append(row)
                        code.append(row)
                elif ref["kind"] == "experiment" and ref["source_id"].startswith(expected + "/"):
                    if e["name"] == "get_run_config":
                        configs.append(e["result"]["data"])
                        timing_evidence = True
                        related.append(e)
                    elif e["name"] == "compare_runs" and expected == LEGACY:
                        timing_evidence = True
                        related.append(e)
            require(related, "irrelevant_citation", f"{label} does not support this cohort's protocol claim")
        if expected == LEGACY:
            markers = {item for row in code for item in legacy_signals(row["excerpt"])}
            require(timing_evidence and markers == {"extra_replay_warmup", "interleaved_csv_and_check"},
                    "protocol_evidence_missing", "Legacy claim needs timing evidence and both relevant old code excerpts")
            text = "旧协议的 Graph 路径在公共预热后额外 replay 预热；采样间执行了输出检查和 CSV 写入。该差异只作探索性观察。"
        else:
            pairs = {row["args"]["mode"]: row for row in configs if row["protocol"] == "p00-controlled-v1"}
            require(len(configs) == 2 and set(pairs) == {"eager", "graph"},
                    "protocol_evidence_missing", "Cite one controlled metadata record for each mode")
            a, b = pairs["eager"], pairs["graph"]
            comparable = ("scope", "batch", "sequence", "dtype", "warmup", "samples")
            require(all(a["args"][k] == b["args"][k] for k in comparable) and
                    all(row["commit"] == a["source_commit"] == b["source_commit"] for row in code),
                    "comparison_scope_conflict", "Controlled source and measurements differ in configuration or version")
            require(code and any(all(stage in row["excerpt"] for stage in
                        ("formal_warmup", "sampling", "post_measurement_check", "write_csv")) for row in code),
                    "protocol_evidence_missing", "Retrieve the controlled measure implementation")
            phases = ("mode_setup", "formal_warmup", "sampling", "post_measurement_check", "write_csv")
            for row, captures in ((a, 0), (b, 1)):
                stages = row["stages"]
                require([s["name"] for s in stages[-5:]] == list(phases)
                        and all(s["status"] == "completed" for s in stages[-5:])
                        and stages[-5]["graph_captures"] == captures
                        and stages[-4]["invocations"] == row["args"]["warmup"]
                        and {"pre_measurement_check", "post_measurement_check"} <= set(row.get("output_checks", {})),
                        "protocol_evidence_missing", "Controlled stage order, warmups or checks cannot be confirmed")
            text = (f"这两条 P00 路径各正式预热 {a['args']['warmup']} 次。Graph 模式准备额外执行一次捕获，"
                    "后验输出检查和 CSV 写入均在整段采样之后。")
        return {"text": text, "citations": list(refs)}

    def review(self, proposal):
        require((proposal.status == "answered") == bool(proposal.claims), "invalid_claim_set",
                "Answered requires claims; insufficient evidence permits none")
        claims = []
        issues = []
        for index, claim in enumerate(proposal.claims, 1):
            try:
                refs = self.sources(claim.citations)
                if isinstance(claim, Measurement):
                    output = self.measurement(claim, refs)
                elif isinstance(claim, TimingSummary):
                    output = self.timing_summary(claim, refs)
                elif isinstance(claim, NativeTiming):
                    output = self.native_timing(claim, refs)
                elif isinstance(claim, TraceSummary):
                    output = self.trace_summary(claim, refs)
                elif isinstance(claim, TraceWindow):
                    output = self.trace_window(claim, refs)
                elif isinstance(claim, ProfileCapture):
                    output = self.profile_capture(claim, refs)
                elif isinstance(claim, Official):
                    output = self.documentation(claim, refs)
                elif isinstance(claim, Protocol):
                    output = self.protocol(claim, refs)
                else:
                    text = {
                        "host_submission": "主机提交路径可能参与形成观测差异，仍需要受控对照。",
                        "background_gpu_activity": "背景 GPU 活动可能影响尾延迟，目前缺少归因证据。",
                        "matched_warmup": "在相同输入与预热条件下重复独立进程对照，保留准备阶段和尾延迟记录。",
                        "capture_timing_followup": "将启动事件、GPU kernel 区间与更细粒度的设备状态对应，再验证假设。",
                    }[claim.topic]
                    output = {"text": text, "citations": list(refs)}
                state = "deterministic_checks_passed" if claim.kind in {
                    "measurement", "timing_summary", "native_timing", "trace_summary", "trace_window",
                    "profile_capture", "documentation", "protocol"} else "proposal_only"
                claim_data = claim.model_dump(exclude_none=isinstance(claim, (TimingSummary, TraceWindow)),
                    exclude={"basis"} if isinstance(claim, Measurement) and claim.basis is None else None)
                claims.append({"claim": claim_data, "check_status": state, **output,
                               "semantic_review": "pending_human_review"})
            except ClaimError as error:
                issues.append({"claim": index, "code": error.code, "message": str(error)})
        return claims, issues


def unfence(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        return text.partition("\n")[2].rsplit("```", 1)[0].strip()
    return text


def render(status, claims):
    labels = {"measurement": "测量事实", "timing_summary": "测量事实", "native_timing": "基线记录", "trace_summary": "Profiler 记录",
              "trace_window": "Profiler 采集窗口",
              "profile_capture": "采集记录", "documentation": "文档事实", "protocol": "协议事实",
              "hypothesis": "假设", "next_experiment": "建议实验"}
    text = "\n".join(f"{labels[row['claim']['kind']]}：{row['text']}" for row in claims)
    if any(row.get("study_context", {}).get("protocol") == LAPTOP_PROTOCOL
           or row.get("comparison_condition", {}).get("protocol") == LAPTOP_PROTOCOL for row in claims):
        text += "\nRTX 4070 Laptop 诊断记录存在背景负载和进程间波动。这些数值只描述这批观测，不能据此认定优化收益或波动原因。"
    if any(row["claim"]["kind"] == "trace_summary" and row.get("study_context", {}).get("protocol") == NATIVE_PROTOCOLS[NATIVE_WSL]
           for row in claims):
        text += "\nWSL 只公开了 Trace 摘要和原始 Trace 哈希。采集元数据记录了工作树改动。"
    if any(row["claim"]["kind"] == "trace_summary" and row.get("study_context", {}).get("protocol") == NATIVE_PROTOCOLS[NATIVE_LAPTOP]
           for row in claims):
        text += "\nRTX 4070 Laptop WSL 发布保留了 Trace 摘要和原始 Trace 哈希。Kernel 时间为事件累计时间。"
    if not text:
        text = "本次证据不足，无法给出可核对的结论。"
    return {"status": status, "answer": text, "claims": claims,
            "citations": list(dict.fromkeys(label for row in claims for label in row["citations"]))}
