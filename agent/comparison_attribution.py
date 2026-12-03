"""Answer a registered timing request while recording its unresolved attribution."""

from dataclasses import dataclass
import re
from typing import Literal

from .claim_verification import GPU_EVENT, VerifyClaims, render
from .joint_evidence import arguments, timing_claims, verified_options
from .scoped_evidence import (
    COHORT_ID, RUN_ID, ExactComparison, ScopedExperiment, exact_comparison, experiment_shape,
    explicit_percentiles, named_timing_cohort, scoped_experiment,
)
from .trace_requests import PARTIAL_ANSWER


CODE = "comparison_attribution_unisolated"
AttributionTopic = Literal["background_gpu_activity", "host_submission", "warmup_history"]
TOPICS = {
    "background_gpu_activity": re.compile(r"\b(?:background|other) (?:gpu )?(?:process(?:es)?|load|activity)\b|后台|背景负载", re.I),
    "host_submission": re.compile(r"\b(?:host|cpu)[ -](?:side )?(?:submission|launch)\b|主机提交|CPU 提交", re.I),
    "warmup_history": re.compile(r"\b(?:warm[- ]?up|warm[- ]?ups|preheat)\b|预热", re.I),
}
LIMITS = {
    "background_gpu_activity": "缺少隔离背景 GPU 活动的对照与进程归因证据。",
    "host_submission": "缺少将主机提交从准备和设备执行中单独隔离的测量。",
    "warmup_history": "缺少单独改变预热历史、同时保持其他条件一致的对照。",
}
CLAUSE = re.compile(r"[!?。！？;；\n]+|\.(?!\d)|\band\s+(?=(?:can|could|does|did|why|which|prove|confirm)\b)", re.I)
ATTRIBUTION = re.compile(
    r"\b(?:caus\w*|responsible|prove|attribut\w*|due to)\b|归因|造成|导致|引起|证明", re.I)
ASK = re.compile(r"^\s*(?:can|could|does|do|did|was|is|which|what|why|prove|confirm|identify)\b|能否|是否|哪[个一]|请|证明", re.I)
EXCLUDE = re.compile(r"\b(?:do not|don't|never|without|no need to|cannot|can't)\b|无需|不要|不必|不能", re.I)


@dataclass(frozen=True)
class ComparisonAttribution:
    route: ExactComparison | ScopedExperiment
    topics: tuple[str, ...]

    def resolve(self, trace, verifier):
        route = self.route
        receipts = route.receipts(trace, scoped=False) if isinstance(route, ExactComparison) else route.timing_receipts(trace)
        requests = route.basis_requests or ((GPU_EVENT, route.percentiles),)
        for index, event in receipts:
            if event["result"]["status"] != "ok" or not event.get("receipt"):
                continue
            proposed = timing_claims(event, requests)
            claims = verified_options(proposed, verifier) if proposed else []
            if len(claims) != len(requests):
                continue
            answer = render(PARTIAL_ANSWER, claims)
            answer["answer"] += "\n归因证据不足。" + "".join(LIMITS[topic] for topic in self.topics)
            args = arguments(event)
            answer["refusal_evidence"] = {"trace_index": index, "tool": "compare_runs", "code": CODE,
                                          "baseline_id": args["baseline_id"], "treatment_id": args["treatment_id"],
                                          "topics": list(self.topics)}
            return answer
        return None


def comparison_attribution(question, cohort, sources, budget, allowed):
    if sources - {"experiment"} or budget < 1 or "compare_runs" not in allowed:
        return None
    clauses = [part.strip() for part in CLAUSE.split(question) if part.strip()]
    timing, topics = [], set()
    for part in clauses:
        subjects = {topic for topic, pattern in TOPICS.items() if pattern.search(part)}
        if subjects and ASK.search(part) and ATTRIBUTION.search(part) and not EXCLUDE.search(part):
            topics.update(subjects)
        else:
            timing.append(part)
    if not topics or not timing:
        return None
    measurements = ". ".join(timing)
    whole, kept = question.casefold(), measurements.casefold()
    if (explicit_percentiles(whole) != explicit_percentiles(kept)
        or any(set(pattern.findall(whole)) != set(pattern.findall(kept)) for pattern in (RUN_ID, COHORT_ID))
        or experiment_shape(whole) != experiment_shape(kept)):
        return None
    exact = exact_comparison(measurements, cohort, sources or {"experiment"}, allowed)
    named = named_timing_cohort(measurements)
    route = exact or scoped_experiment(measurements, cohort or named, sources, budget, allowed, named=bool(named))
    return ComparisonAttribution(route, tuple(sorted(topics))) if route else None


def replay_attribution(result, sources):
    scope = comparison_attribution(result["question"], result["cohort"], set(result["required_sources"]),
                                   result["budget"]["max_tools"], {"list_runs", "compare_runs"})
    if not scope or result.get("claim_verification") is not True or result["stop_reason"] != PARTIAL_ANSWER:
        return False
    evidence = {key: {name: value for name, value in row.items() if name != "id"} for key, row in sources.items()}
    verifier = VerifyClaims(evidence, result["trace"], cohort=result["cohort"], docs_version=result["document_version"])
    answer = scope.resolve(result["trace"], verifier)
    return answer is not None and answer == {key: value for key, value in result["answer"].items() if key != "references"}
