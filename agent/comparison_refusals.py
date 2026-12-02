"""Explain unavailable benchmark metrics from a matched comparison receipt."""

from dataclasses import dataclass
import math
import re

from .claim_verification import GPU_EVENT, SYNCHRONIZED_WALL, TIMING_PERCENTILES, render
from .evidence import has_synchronized_wall
from .joint_evidence import arguments
from .scoped_evidence import (
    GPU_BASIS, OTHER_TIMING_BASIS, WALL_BASIS, ExactComparison, ScopedExperiment, exact_comparison, explicit_percentiles,
    named_timing_cohort, scoped_experiment,
)


CODE = "requested_comparison_metric_unavailable"
REQUEST_LATENCY = re.compile(
    r"\b(?:end[ -]to[ -]end(?: request)?|(?:request|service|http)[ -]latency)\b|(?:请求|端到端)延迟", re.I)
NEGATION = re.compile(r"\b(?:exclude|excluding|without|except|ignore|instead|rather than|do not|don't)\b|排除|不含|不要|而非", re.I)
DISPLAY = {GPU_EVENT: "GPU Event", SYNCHRONIZED_WALL: "同步墙钟", "request_latency": "端到端请求延迟"}


@dataclass(frozen=True)
class ComparisonGap:
    route: ExactComparison | ScopedExperiment
    basis: str
    percentile: str

    def resolve(self, trace):
        route = self.route
        events = route.receipts(trace, scoped=False) if isinstance(route, ExactComparison) else route.timing_receipts(trace)
        for index, event in events:
            result = event["result"]
            if result["status"] != "ok" or "receipt" not in event:
                continue
            data = result["data"]
            pair = {role: arguments(event)[role] for role in ("baseline_id", "treatment_id")}
            groups = data["baseline"], data["treatment"]
            rows = [row for group in groups for row in group["processes"]]
            if (event.get("reference_ids") and data["unit"] == "ms"
                and tuple(group["mode"] for group in groups) == ("eager", "graph")
                and all(run_id in {row["id"] for row in group["processes"]}
                        for run_id, group in zip(pair.values(), groups))):
                available = {}
                for basis, column in ((GPU_EVENT, "gpu"), (SYNCHRONIZED_WALL, "wall")):
                    if basis == SYNCHRONIZED_WALL and not has_synchronized_wall(data["condition"]):
                        continue
                    metrics = [value for value in TIMING_PERCENTILES
                               if all(type(ms) in (int, float) and math.isfinite(ms) and ms > 0
                                      for ms in (row.get(f"{column}_{value}_ms") for row in rows))]
                    if metrics:
                        available[basis] = metrics
                if not available or self.percentile in available.get(self.basis, ()):
                    continue
                description = "、".join(DISPLAY[basis] + " " + "/".join(value.upper() for value in metrics)
                                       for basis, metrics in available.items())
                answer = render("insufficient_evidence", [])
                answer["answer"] = (f"指定 eager/Graph 对照未登记 {DISPLAY[self.basis]} {self.percentile.upper()}。"
                                    f"这份回执提供 {description}。")
                answer["refusal_evidence"] = {"trace_index": index, "tool": "compare_runs", "code": CODE,
                    **pair, "requested_basis": self.basis, "requested_percentile": self.percentile,
                    "available_metrics": available}
                return answer
        return None


def comparison_gap(question, cohort, sources, budget, allowed):
    detected = explicit_percentiles(question)
    if len(detected) != 1 or sources - {"experiment"} or NEGATION.search(question):
        return None
    percentile, = detected
    gpu, wall, latency = (bool(pattern.search(question)) for pattern in (GPU_BASIS, WALL_BASIS, REQUEST_LATENCY))
    if (sum((gpu, wall, latency)) > 1 or (not latency and OTHER_TIMING_BASIS.search(question))
        or (not latency and percentile in TIMING_PERCENTILES)):
        return None
    named = named_timing_cohort(question)
    available = {"allow_unregistered_metrics": True}
    route = (exact_comparison(question, cohort, sources, allowed, **available)
             or scoped_experiment(question, cohort, sources, budget, allowed, named=bool(named), **available))
    if route:
        return ComparisonGap(route, "request_latency" if latency else SYNCHRONIZED_WALL if wall else GPU_EVENT,
                             percentile)
    return None


def replay_comparison_gap(result):
    gap = comparison_gap(result["question"], result["cohort"], set(result["required_sources"]),
                         result["budget"]["max_tools"], {"list_runs", "compare_runs"})
    expected = gap.resolve(result["trace"]) if gap else None
    answer = result["answer"]
    return (expected is not None and result.get("claim_verification") is True
            and result["stop_reason"] == "insufficient_evidence"
            and expected == {key: value for key, value in answer.items() if key != "references"})
