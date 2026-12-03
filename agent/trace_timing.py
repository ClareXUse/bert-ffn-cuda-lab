"""Answer a scoped trace request and a separate scoped timing comparison."""

from dataclasses import dataclass
import re

from .claim_verification import TRACE_METRICS, VerifyClaims, render
from .comparison_attribution import PartialComparison, partial_comparison
from .comparison_refusals import DISPLAY, ComparisonGap, NEGATION, comparison_gap
from .joint_evidence import arguments
from .scoped_evidence import (ORIGIN, OTHER_SOURCE_REQUEST, ExactComparison, ScopedExperiment, exact_comparison,
                              named_timing_cohort, scoped_experiment)
from .runtime_tools import TOOLS
from .trace_requests import MEASUREMENTS, PARTIAL_ANSWER, TraceRequest, trace_request


VERIFIED = "trace_timing_verified"
LEGACY_UNAVAILABLE = "trace_timing_unavailable"
UNAVAILABLE = "trace_timing_unverified"
PARTIAL = "trace_timing_partial"
MARKERS = {"answered": VERIFIED, PARTIAL_ANSWER: PARTIAL, "insufficient_evidence": UNAVAILABLE}
SEPARATOR = re.compile(
    r"[;!?。；！？\n]+|\.(?!\d)|\band\s+(?=(?:compare|for\s+(?:the\s+)?(?:trace|cohort))\b)"
    r"|(?:同时|另外|并|再)(?=比较|对比|在批次)", re.I)
INFERENCE = re.compile(r"\b(?:why|caus\w*|prove|explain|infer|attribut\w*)\b|为什么|归因|导致|证明|推断|解释", re.I)


@dataclass(frozen=True)
class TraceTiming:
    trace: TraceRequest
    timing: ExactComparison | ScopedExperiment
    timing_gap: ComparisonGap | None = None
    timing_partial: PartialComparison | None = None

    def start(self):
        return self.trace.scope.start()

    def followups(self, result, trace=()):
        return self.timing.followups(result, trace) if isinstance(self.timing, ScopedExperiment) else []

    def trace_gap(self, events, verifier, metrics):
        if self.trace.unavailable and (metrics or not self.trace.available):
            gap = self.trace.resolve_gap(events, verifier)
            if gap and gap["refusal_evidence"]["missing_metrics"] == sorted(self.trace.unavailable):
                names = "、".join(MEASUREMENTS[key][1] if key in MEASUREMENTS else TRACE_METRICS[key][0]
                                  for key in self.trace.unavailable)
                return gap["refusal_evidence"], f"指定 Profiler Trace 缺少登记的{names}。"
        run_id = self.trace.scope.run_id
        for index, event in enumerate(events):
            if event.get("name") != "summarize_trace" or arguments(event).get("run_id") != run_id:
                continue
            error = event["result"].get("error")
            if error and error["code"] in {"unknown_run", "evidence_unavailable"}:
                proof = {"trace_index": index, "tool": "summarize_trace", "run_id": run_id, "code": error["code"]}
                return proof, "指定运行缺少已登记的 Profiler Trace 摘要。"
        return None, ""

    def answer(self, events, verifier, *, allow_partial=True):
        # Fixed prefetch uses the same registered arguments without adding a tool origin.
        trace = [{**row, "origin": ORIGIN} if row["event"] == "tool" else row for row in events]
        metrics = self.trace.scope.options(trace, verifier) if self.trace.projection and (allow_partial or not self.trace.unavailable) else []
        fields = {row["field"] for claim in metrics for row in claim["trace_metrics"]}
        if fields != set(self.trace.available):
            metrics = []
        timing = self.timing.options(trace, verifier) if not (self.timing_gap or self.timing_partial) else []
        if len(timing) != len(self.timing.basis_requests):
            timing = []
        trace_missing = not metrics or bool(self.trace.unavailable)
        timing_missing = not timing
        if not trace_missing and not timing_missing:
            return render("answered", [*metrics, *timing])

        gap = self.timing_gap.resolve(trace) if self.timing_gap else None
        if allow_partial:
            trace_proof, trace_message = self.trace_gap(trace, verifier, metrics) if trace_missing else (None, "")
            timing_message = gap["answer"] if gap else ""
            if self.timing_partial and (resolved := self.timing_partial.resolve(trace, verifier)):
                timing = resolved["claims"]
                gap = resolved
                names = "、".join(DISPLAY[row["basis"]] + " " + row["percentile"].upper()
                                  for row in gap["refusal_evidence"]["missing_metrics"])
                timing_message = f"该对照未登记 {names}。"
            if timing_missing and not gap and isinstance(self.timing, ExactComparison):
                gap = self.timing.refusal(trace)
                timing_message = gap["answer"] if gap else ""
            if (metrics or timing) and (not trace_missing or trace_proof) and (not timing_missing or gap):
                answer = render(PARTIAL_ANSWER, [*metrics, *timing])
                answer["answer"] += "\n" + trace_message + timing_message
                proof = {"code": PARTIAL}
                if trace_proof:
                    proof["trace_gap"] = trace_proof
                if gap:
                    proof["timing_gap"] = gap["refusal_evidence"]
                answer["refusal_evidence"] = proof
                return answer

        missing = []
        if trace_missing:
            missing.append("所请求的 Profiler Trace 指标")
        if timing_missing:
            missing.append("所请求的历史计时对照")
        answer = render("insufficient_evidence", [])
        answer["answer"] = "未取得可核验的" + "和".join(missing) + "，无法完成联合回答。"
        if self.timing_gap and gap:
            answer["answer"] += gap["answer"]
        return answer


def trace_timing(question, cohort, sources, budget, allowed, *, allow_partial=True):
    sources = set(sources)
    if (sources - {"experiment"} or budget < 2 or not {"summarize_trace", "compare_runs"} <= allowed
            or OTHER_SOURCE_REQUEST.search(question) or INFERENCE.search(question) or NEGATION.search(question)):
        return None
    parts = [part.strip() for part in SEPARATOR.split(question) if part.strip()]
    if len(parts) != 2:
        return None
    for position, part in enumerate(parts):
        request = trace_request(part, cohort, sources, allowed)
        if not request:
            continue
        timing_text = parts[1 - position]
        named = named_timing_cohort(timing_text)
        if cohort and named and cohort != named:
            return None
        timing_cohort = cohort or named
        gap = comparison_gap(timing_text, timing_cohort, sources, budget - 1, allowed)
        partial = partial_comparison(timing_text, timing_cohort, sources, budget - 1, allowed) if allow_partial else None
        timing = partial.route if partial else gap.route if gap else (
            exact_comparison(timing_text, timing_cohort, sources, allowed)
            or scoped_experiment(timing_text, timing_cohort, sources, budget - 1, allowed, named=bool(named)))
        if timing:
            return TraceTiming(request, timing, gap, partial)
    return None


def replay_trace_timing(result, sources, marker):
    allow_partial = marker != LEGACY_UNAVAILABLE
    route = trace_timing(result["question"], result["cohort"], result["required_sources"],
                         result["budget"]["max_tools"], set(TOOLS), allow_partial=allow_partial)
    if route is None or result.get("claim_verification") is not True:
        return False
    evidence = {key: {field: value for field, value in row.items() if field != "id"} for key, row in sources.items()}
    verifier = VerifyClaims(evidence, result["trace"], cohort=result["cohort"], trace_projection=route.trace.projection)
    expected = route.answer(result["trace"], verifier, allow_partial=allow_partial)
    expected_marker = (LEGACY_UNAVAILABLE if not allow_partial and expected["status"] == "insufficient_evidence"
                       else MARKERS[expected["status"]])
    return (marker == expected_marker and result["stop_reason"] == expected["status"]
            and expected == {key: value for key, value in result["answer"].items() if key != "references"})
