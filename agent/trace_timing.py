"""Answer a scoped trace request and a separate scoped timing comparison."""

from dataclasses import dataclass
import re

from .claim_verification import VerifyClaims, render
from .comparison_refusals import ComparisonGap, NEGATION, comparison_gap
from .scoped_evidence import (ORIGIN, OTHER_SOURCE_REQUEST, ExactComparison, ScopedExperiment, exact_comparison,
                              named_timing_cohort, scoped_experiment)
from .runtime_tools import TOOLS
from .trace_requests import TraceRequest, trace_request


VERIFIED = "trace_timing_verified"
UNAVAILABLE = "trace_timing_unavailable"
SEPARATOR = re.compile(
    r"[;!?。；！？\n]+|\.(?!\d)|\band\s+(?=(?:compare|for\s+(?:the\s+)?(?:trace|cohort))\b)"
    r"|(?:同时|另外|并|再)(?=比较|对比|在批次)", re.I)
INFERENCE = re.compile(r"\b(?:why|caus\w*|prove|explain|infer|attribut\w*)\b|为什么|归因|导致|证明|推断|解释", re.I)


@dataclass(frozen=True)
class TraceTiming:
    trace: TraceRequest
    timing: ExactComparison | ScopedExperiment
    timing_gap: ComparisonGap | None = None

    def start(self):
        return self.trace.scope.start()

    def followups(self, result, trace=()):
        return self.timing.followups(result, trace) if isinstance(self.timing, ScopedExperiment) else []

    def answer(self, events, verifier):
        # Fixed prefetch uses the same registered arguments without adding a tool origin.
        tools = [{**row, "origin": ORIGIN} for row in events if row["event"] == "tool"]
        metrics = self.trace.scope.options(tools, verifier) if self.trace.projection and not self.trace.unavailable else []
        fields = {row["field"] for claim in metrics for row in claim["trace_metrics"]}
        timing = self.timing.options(tools, verifier) if not self.timing_gap else []
        missing = []
        if not metrics or fields != set(self.trace.available):
            missing.append("所请求的 Profiler Trace 指标")
        if not timing or len(timing) != len(self.timing.basis_requests):
            missing.append("所请求的历史计时对照")
        if not missing:
            return render("answered", [*metrics, *timing])
        answer = render("insufficient_evidence", [])
        answer["answer"] = "未取得可核验的" + "和".join(missing) + "，无法完成联合回答。"
        if self.timing_gap and (gap := self.timing_gap.resolve(tools)):
            answer["answer"] += gap["answer"]
        return answer


def trace_timing(question, cohort, sources, budget, allowed):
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
        timing = gap.route if gap else (
            exact_comparison(timing_text, timing_cohort, sources, allowed)
            or scoped_experiment(timing_text, timing_cohort, sources, budget - 1, allowed, named=bool(named)))
        if timing:
            return TraceTiming(request, timing, gap)
    return None


def replay_trace_timing(result, sources, marker):
    route = trace_timing(result["question"], result["cohort"], result["required_sources"],
                         result["budget"]["max_tools"], set(TOOLS))
    if route is None or result.get("claim_verification") is not True:
        return False
    evidence = {key: {field: value for field, value in row.items() if field != "id"} for key, row in sources.items()}
    verifier = VerifyClaims(evidence, result["trace"], cohort=result["cohort"], trace_projection=route.trace.projection)
    expected = route.answer(result["trace"], verifier)
    expected_marker = VERIFIED if expected["status"] == "answered" else UNAVAILABLE
    return (marker == expected_marker and result["stop_reason"] == expected["status"]
            and expected == {key: value for key, value in result["answer"].items() if key != "references"})
