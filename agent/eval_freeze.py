"""Create or verify a public commitment to a reviewer-held evaluation split."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Annotated, Literal
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, ValidationError, model_validator

from .claim_verification import CONTROLLED, LEGACY, TimingBasis, TimingField, TimingPercentile, official_document_sections, official_facts, timing_basis
from .comparison_attribution import AttributionTopic, TimingBasis as RequestedTimingBasis
from .evidence import NATIVE_PROTOCOLS, NATIVE_TRACE_COHORTS
from .eval_overlap import evidence_keys
from .trace_requests import MEASUREMENTS, PARTIAL_ANSWER

CaseId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")]
Group = Annotated[str, StringConstraints(pattern=r"^(template|experiment|document):[a-z0-9][a-z0-9._-]{0,79}$")]
SOURCE_KIND = Literal["official_docs", "experiment", "experiment_report", "code", "review_case"]


class Case(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: CaseId
    question: str = Field(min_length=1, max_length=1500, pattern=r"\S")
    leakage_groups: list[Group] = Field(min_length=2, max_length=8)
    cohort: str | None = Field(default=None, pattern=r"^[a-z0-9-]{1,80}$")
    docs_version: str | None = Field(default=None, pattern=r"^[0-9]+\.[0-9]+(?:\.[0-9]+)?$", max_length=24)
    required_sources: list[SOURCE_KIND] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def group_types(self):
        types = {group.split(":", 1)[0] for group in self.leakage_groups}
        if "template" not in types or not types & {"experiment", "document"}:
            raise ValueError("Every case needs a template group and a document or experiment group")
        if len(set(self.leakage_groups)) != len(self.leakage_groups):
            raise ValueError("Leakage groups must be unique within a case")
        return self


class NumberTarget(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    field: TimingField
    cohort: str
    case: str
    warmup: int = Field(ge=1)
    value: str = Field(pattern=r"^-?[0-9]+\.[0-9]{6,16}$")
    unit: Literal["ms", "%"]
    denominator_ms: str | None = Field(default=None, pattern=r"^[0-9]+\.[0-9]{6,16}$")
    basis: TimingBasis | None = None

    @model_validator(mode="after")
    def measured_units(self):
        if self.field.endswith("_percent"):
            if self.unit != "%" or self.denominator_ms is None:
                raise ValueError("Relative change needs percent and the baseline denominator")
        elif self.unit != "ms" or self.denominator_ms is not None:
            raise ValueError("A latency target needs milliseconds")
        return self


class TraceTarget(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    run_id: str = Field(min_length=1, max_length=160)
    field: Literal["kernel_events", "kernel_duration_sum_us", "kernel_union_us", "gaps_within_kernel_span_us"]
    unit: Literal["us", "count"]
    value: int | float = Field(ge=0)

    @model_validator(mode="after")
    def unit_matches_metric(self):
        expected = "count" if self.field == "kernel_events" else "us"
        if self.unit != expected or (expected == "count" and type(self.value) is not int):
            raise ValueError("A trace target requires the registered unit and an integer event count")
        return self


class NativeTimingTarget(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    run_id: str = Field(min_length=1,max_length=160)
    basis: TimingBasis
    percentile: TimingPercentile
    round: int = Field(ge=0,le=1)
    unit: Literal["ms"]
    value: float = Field(gt=0)

    @model_validator(mode="after")
    def registered_cohort(self):
        if self.run_id.split("/",1)[0] not in NATIVE_PROTOCOLS:
            raise ValueError("Native timing requires a registered native cohort")
        return self


class RefusalReceipt(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    tool: Literal["compare_runs", "list_runs", "search_docs", "summarize_trace"]
    error: Literal["config_conflict", "no_runs", "source_version_missing", "evidence_unavailable", "unknown_run"] | None = None
    modes: list[Literal["eager", "graph"]] = Field(default_factory=list, max_length=2)
    arguments: dict[str, list[str | int]] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def receipt_shape(self):
        if bool(self.error) == bool(self.modes) or (self.modes and self.tool != "list_runs"):
            raise ValueError("Specify a tool error or the modes in a complete run roster")
        if not all(self.arguments.values()):
            raise ValueError("Supply at least one acceptable value for each bound argument")
        return self


class TraceRefusalTarget(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    run_id: str = Field(min_length=1, max_length=160)
    missing_metrics: list[str] = Field(min_length=1, max_length=len(MEASUREMENTS) + 2)
    original_trace_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def known_fields(self):
        fields = set(self.missing_metrics)
        known = set(MEASUREMENTS)
        if self.run_id.split("/", 1)[0] in NATIVE_TRACE_COHORTS:
            known.update({"kernel_union_us", "gaps_within_kernel_span_us"})
        if len(fields) != len(self.missing_metrics) or not fields <= known:
            raise ValueError("Use distinct registered missing trace measurement fields")
        return self


class ComparisonMetricGap(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    basis: RequestedTimingBasis
    percentile: str = Field(pattern=r"^p(?:0|[1-9][0-9]{0,2})(?:\.[0-9]{0,5}[1-9])?$")


class TraceReceiptError(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    run_id: str = Field(min_length=1, max_length=160)
    error: Literal["evidence_unavailable", "unknown_run"]


class TimingReceiptGap(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    baseline_id: str = Field(min_length=1, max_length=160)
    treatment_id: str = Field(min_length=1, max_length=160)
    error: Literal["config_conflict", "unknown_run"] | None = None
    metrics: list[ComparisonMetricGap] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def distinct_gap(self):
        if (self.baseline_id == self.treatment_id or bool(self.error) == bool(self.metrics)
                or len({(row.basis, row.percentile) for row in self.metrics}) != len(self.metrics)):
            raise ValueError("Give distinct timing run IDs and either an error or distinct missing metrics")
        return self


class DocumentationReceiptGap(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    fact: str = Field(pattern=r"^[a-z][a-z0-9_]{1,80}$")
    version: str = Field(pattern=r"^\d+\.\d+(?:\.\d+)?$", max_length=24)


class TraceTimingGapTarget(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    trace: TraceRefusalTarget | TraceReceiptError | None = None
    timing: TimingReceiptGap | None = None
    documentation: list[DocumentationReceiptGap] = Field(default_factory=list, max_length=2)

    @model_validator(mode="after")
    def has_gap(self):
        if not (self.trace or self.timing or self.documentation):
            raise ValueError("A compound partial answer requires at least one registered evidence gap")
        if len({row.fact for row in self.documentation}) != len(self.documentation):
            raise ValueError("A compound answer requires distinct missing documentation facts")
        return self


class WithinProtocolGap(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    cohort: str
    code: Literal["no_runs", "incomplete_mode_pair", "requested_comparison_metric_unavailable"]
    missing_metrics: list[ComparisonMetricGap] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def registered_gap(self):
        metrics = {(row.basis, row.percentile) for row in self.missing_metrics}
        if (self.cohort not in {LEGACY, CONTROLLED} or len(metrics) != len(self.missing_metrics)
            or any(basis not in {"gpu_event", "synchronized_wall"} for basis, _ in metrics)
            or bool(metrics) != (self.code == "requested_comparison_metric_unavailable")):
            raise ValueError("A protocol gap requires a registered cohort and a matching missing metric or roster")
        return self


class Label(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: CaseId
    outcome: Literal["answered", "insufficient_evidence", PARTIAL_ANSWER]
    source_ids: list[str] = Field(default_factory=list, max_length=30)
    evidence_groups: list[list[str]] = Field(default_factory=list, max_length=12)
    retrieval_ids: list[str] = Field(default_factory=list, max_length=20)
    numbers: list[NumberTarget] = Field(default_factory=list, max_length=12)
    trace_numbers: list[TraceTarget] = Field(default_factory=list, max_length=8)
    native_timings: list[NativeTimingTarget] = Field(default_factory=list,max_length=8)
    exact_native_fields: bool = False
    exact_trace_fields: bool = False
    trace_refusal: TraceRefusalTarget | None = None
    trace_pair_gaps: list[TraceRefusalTarget | TraceReceiptError] = Field(default_factory=list, max_length=2)
    trace_timing_gap: TraceTimingGapTarget | None = None
    attribution_gap: list[AttributionTopic] = Field(default_factory=list, max_length=3)
    comparison_metric_gaps: list[ComparisonMetricGap] = Field(default_factory=list, max_length=12)
    within_protocol_gaps: list[WithinProtocolGap] = Field(default_factory=list, max_length=2)
    refusal_receipts: list[RefusalReceipt] = Field(default_factory=list, max_length=4)
    facts: list[str] = Field(default_factory=list, max_length=6)
    reviewer_checks: list[str] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def required_evidence(self):
        if self.outcome in {"answered", PARTIAL_ANSWER} and not self.source_ids:
            raise ValueError("Complete and partial answers require acceptable evidence IDs")
        if any(not entry.strip() for entry in [*self.source_ids, *self.retrieval_ids, *self.facts, *self.reviewer_checks]):
            raise ValueError("Evidence IDs and reviewer checks must contain text")
        if any(not group or not set(group).issubset(self.source_ids) for group in self.evidence_groups):
            raise ValueError("Evidence groups must be nonempty and use acceptable source IDs")
        if (self.outcome == "answered" and (self.refusal_receipts or self.trace_refusal is not None)
            or self.outcome == "insufficient_evidence" and self.trace_numbers):
            raise ValueError("Receipt and trace targets must match the expected decision")
        trace_runs = {target.run_id for target in self.trace_numbers}
        if self.exact_trace_fields and (not 1 <= len(trace_runs) <= 2
            or len({(target.run_id, target.field) for target in self.trace_numbers}) != len(self.trace_numbers)):
            raise ValueError("An exact Trace answer requires distinct metrics for each of up to two registered runs")
        partial_comparison = self.attribution_gap or self.comparison_metric_gaps
        if self.trace_pair_gaps:
            gap_runs = {row.run_id for row in self.trace_pair_gaps}
            expected = PARTIAL_ANSWER if self.trace_numbers else "insufficient_evidence"
            if (self.outcome != expected or (self.trace_numbers and not self.exact_trace_fields)
                    or len(gap_runs) != len(self.trace_pair_gaps) or len(gap_runs | trace_runs) != 2
                    or self.trace_refusal or self.trace_timing_gap or partial_comparison or self.refusal_receipts
                    or self.numbers or self.native_timings or self.facts):
                raise ValueError("Paired Trace gaps require one outcome scoped to both requested runs")
        if gap := self.trace_timing_gap:
            outputs = bool(self.numbers or self.trace_numbers or self.facts)
            expected = PARTIAL_ANSWER if outputs else "insufficient_evidence"
            if (self.outcome != expected or (not outputs and not (gap.trace and gap.timing and gap.documentation))
                    or (self.trace_numbers and not self.exact_trace_fields) or self.trace_refusal
                    or partial_comparison or self.refusal_receipts or self.native_timings
                    or {row.fact for row in gap.documentation} & set(self.facts)):
                raise ValueError("A compound label binds its available claims and missing evidence to the requested scopes")
        if partial_comparison and (self.outcome != PARTIAL_ANSWER or not self.numbers or self.trace_refusal
            or self.trace_numbers or self.refusal_receipts or len(set(self.attribution_gap)) != len(self.attribution_gap)
            or len({(gap.basis, gap.percentile) for gap in self.comparison_metric_gaps}) != len(self.comparison_metric_gaps)):
            raise ValueError("A partial comparison requires timing targets and distinct evidence gaps")
        if self.within_protocol_gaps:
            timed_cohorts = {row.cohort for row in self.numbers}
            gap_cohorts = {gap.cohort for gap in self.within_protocol_gaps}
            conditions = {(row.case, row.warmup) for row in self.numbers}
            measured = {(row.cohort, timing_basis(row.basis), "p95" if "p95" in row.field else "p50") for row in self.numbers}
            absent_metrics = {(gap.cohort, row.basis, row.percentile) for gap in self.within_protocol_gaps
                              for row in gap.missing_metrics}
            if (self.outcome != PARTIAL_ANSWER or len(conditions) != 1 or len(gap_cohorts) != len(self.within_protocol_gaps)
                or timed_cohorts | gap_cohorts != {LEGACY, CONTROLLED} or measured & absent_metrics
                or any((gap.cohort in timed_cohorts) for gap in self.within_protocol_gaps if not gap.missing_metrics)
                or self.trace_numbers or self.native_timings or self.trace_refusal or self.trace_timing_gap
                or self.trace_pair_gaps or partial_comparison or self.refusal_receipts or self.facts):
                raise ValueError("A partial protocol comparison requires timing targets and gaps for the two registered cohorts")
        if self.outcome == PARTIAL_ANSWER and not (partial_comparison or self.trace_timing_gap or self.trace_pair_gaps
                                                  or self.within_protocol_gaps) and (not self.exact_trace_fields
            or self.trace_refusal is None or self.trace_refusal.run_id != self.trace_numbers[0].run_id or self.refusal_receipts):
            raise ValueError("A partial Trace answer requires exact metrics and a missing-field proof for the same run")
        if self.native_timings and (self.outcome != "answered" or len({(row.run_id,row.basis,row.percentile,row.round)
            for row in self.native_timings}) != len(self.native_timings)):
            raise ValueError("Native timing targets require a complete answer with distinct timing observations")
        if self.exact_native_fields and not self.native_timings:
            raise ValueError("An exact native timing answer requires at least one timing target")
        return self


class FreezeError(ValueError):
    pass


def hash_bytes(raw):
    return sha256(raw).hexdigest()


def normalized_question(question):
    return "".join(char for char in unicodedata.normalize("NFKC", question).casefold() if char.isalnum())


def read_bundle(questions, labels, split):
    return parse_bundle(questions.read_bytes(), labels.read_bytes(), split)


def parse_bundle(question_data, label_data, split):
    try:
        cases = TypeAdapter(list[Case]).validate_json(question_data)
        gold = TypeAdapter(list[Label]).validate_json(label_data)
    except ValidationError:
        # Leave the reviewer-held question and answer contents out of logs.
        raise FreezeError(f"Invalid question or label schema in {split} split") from None
    ids = {item.id for item in cases}
    if not ids or len(ids) != len(cases) or len(ids) != len(gold) or ids != {item.id for item in gold}:
        raise FreezeError(f"Question and label IDs must be nonempty, unique and matching in {split} split")
    groups = {group for item in cases for group in item.leakage_groups}
    normalized = [normalized_question(item.question) for item in cases]
    if any(not value for value in normalized) or len(set(normalized)) != len(normalized):
        raise FreezeError(f"Empty or exact normalized duplicate questions in {split} split")
    summary = {"count": len(ids), "group_count": len(groups), "questions_sha256": hash_bytes(question_data),
               "labels_sha256": hash_bytes(label_data)}
    by_id = {label.id: label for label in gold}
    document_facts = official_facts()
    document_sections = official_document_sections()
    keyed = {case.id: evidence_keys(case, by_id[case.id], document_facts, document_sections) for case in cases}
    return summary, ids, groups, set(normalized), keyed


def commitment(dev_questions, dev_labels, holdout_questions, holdout_labels, config, rubric):
    return build_commitment(read_bundle(dev_questions, dev_labels, "development"),
                            read_bundle(holdout_questions, holdout_labels, "holdout"),
                            config.read_bytes(), rubric.read_bytes())


def build_commitment(development_bundle, held_bundle, config_bytes, rubric_bytes):
    development, dev_ids, dev_groups, dev_text, dev_evidence = development_bundle
    holdout, held_ids, held_groups, held_text, held_evidence = held_bundle
    if dev_ids & held_ids or dev_groups & held_groups or dev_text & held_text:
        raise FreezeError("Development and holdout share a case ID, leakage group or exact normalized question")
    if set().union(*dev_evidence.values()) & set().union(*held_evidence.values()):
        raise FreezeError("Development and holdout reuse a registered evidence identity; inspect the pairs in the private overlap report")
    if not config_bytes.strip() or not rubric_bytes.strip():
        raise FreezeError("Model configuration and rubric must be nonempty")
    return {"format": "profiler-agent-evaluation-freeze/1", "configuration_sha256": hash_bytes(config_bytes),
            "rubric_sha256": hash_bytes(rubric_bytes), "development": development, "holdout": holdout}


def verify_commitment(raw, expected):
    saved = json.loads(raw)
    timestamp = saved.pop("frozen_utc", None) if isinstance(saved, dict) else None
    try:
        frozen = datetime.fromisoformat(timestamp) if isinstance(timestamp, str) else None
    except ValueError:
        frozen = None
    if frozen is None or frozen.tzinfo is None or saved != expected:
        raise FreezeError("Saved commitment does not match the current files")


def write_commitment(path, payload):
    record = {**payload, "frozen_utc": datetime.now(timezone.utc).isoformat()}
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(record, output, indent=2)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "verify"))
    for name in ("dev-questions", "dev-labels", "holdout-questions", "holdout-labels", "config", "rubric", "manifest"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    try:
        payload = commitment(args.dev_questions, args.dev_labels, args.holdout_questions, args.holdout_labels,
                             args.config, args.rubric)
        if args.action == "freeze":
            write_commitment(args.manifest, payload)
        else:
            verify_commitment(args.manifest.read_bytes(), payload)
    except FreezeError as exc:
        parser.exit(2, f"{exc}\n")
    except (OSError, ValueError):
        parser.exit(2, "Unable to read the evaluation files or create the manifest\n")


if __name__ == "__main__":
    main()
