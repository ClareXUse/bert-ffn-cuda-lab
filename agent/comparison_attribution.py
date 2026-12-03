"""Project a registered comparison onto verified measurements and requested evidence gaps."""

from dataclasses import dataclass, replace
import re
from typing import Literal

from .claim_verification import GPU_EVENT, SYNCHRONIZED_WALL, TIMING_PERCENTILES, VerifyClaims, render
from .comparison_refusals import DISPLAY, NEGATION, REQUEST_LATENCY, available_comparison_metrics
from .joint_evidence import arguments, timing_claims, verified_options
from .scoped_evidence import (
    COHORT_ID, GPU_BASIS, OTHER_TIMING_BASIS, RUN_ID, TIMING_CLAUSE, WALL_BASIS,
    ExactComparison, ScopedExperiment, exact_comparison, experiment_shape,
    explicit_percentiles, named_timing_cohort, scoped_experiment,
)
from .trace_requests import PARTIAL_ANSWER


CODE = "comparison_attribution_unisolated"
METRIC_PARTIAL = "partial_comparison_metrics"
AttributionTopic = Literal["background_gpu_activity", "host_submission", "warmup_history"]
TimingBasis = Literal["gpu_event", "synchronized_wall", "request_latency"]
BASES = ((GPU_EVENT, GPU_BASIS), (SYNCHRONIZED_WALL, WALL_BASIS), ("request_latency", REQUEST_LATENCY))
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
CLAUSE = re.compile(r"[!?。！？;；\n]+|\.(?!\d)|\band\s+(?=(?:can|could|does|did|why|which|prove|confirm)\b)"
                    r"|[,，]\s*(?=(?:can|could|does|did|why|which|prove|confirm)\b|能否|是否)", re.I)
ATTRIBUTION = re.compile(
    r"\b(?:caus\w*|responsible|prove|attribut\w*|due to)\b|归因|造成|导致|引起|证明", re.I)
ASK = re.compile(r"^\s*(?:can|could|does|do|did|was|is|which|what|why|prove|confirm|identify)\b|能否|是否|哪[个一]|请|证明", re.I)
EXCLUDE = re.compile(r"\b(?:do not|don't|never|without|no need to|cannot|can't)\b|无需|不要|不必|不能", re.I)


@dataclass(frozen=True)
class PartialComparison:
    route: ExactComparison | ScopedExperiment
    topics: tuple[str, ...]
    metric_requests: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def resolve(self, trace, verifier):
        route = self.route
        receipts = route.receipts(trace, scoped=False) if isinstance(route, ExactComparison) else route.timing_receipts(trace)
        for index, event in receipts:
            if event["result"]["status"] != "ok" or not event.get("receipt"):
                continue
            requests = route.basis_requests or ((GPU_EVENT, route.percentiles),)
            missing = []
            available = {}
            if self.metric_requests:
                available = available_comparison_metrics(event)
                if not available:
                    continue
                requests = []
                for basis, fields in self.metric_requests:
                    known = available.get(basis, ())
                    kept = tuple(field for field in fields if field in known)
                    if kept:
                        requests.append((basis, kept))
                    missing.extend({"basis": basis, "percentile": field} for field in fields if field not in known)
            if not requests or not (missing or self.topics):
                continue
            proposed = timing_claims(event, requests)
            claims = verified_options(proposed, verifier) if proposed else []
            if len(claims) != len(requests):
                continue
            answer = render(PARTIAL_ANSWER, claims)
            args = arguments(event)
            proof = {"trace_index": index, "tool": "compare_runs", "code": METRIC_PARTIAL if missing else CODE,
                     "baseline_id": args["baseline_id"], "treatment_id": args["treatment_id"]}
            if missing:
                description = "、".join(DISPLAY[row["basis"]] + " " + row["percentile"].upper() for row in missing)
                answer["answer"] += f"\n该对照未登记 {description}。"
                proof.update(missing_metrics=missing, available_metrics=available)
            if self.topics:
                answer["answer"] += "\n归因证据不足。" + "".join(LIMITS[topic] for topic in self.topics)
                proof["topics"] = list(self.topics)
            answer["refusal_evidence"] = proof
            return answer
        return None


def explicit_metric_requests(text):
    """Require an explicit clock for each percentile when a comparison mentions several clocks."""
    if NEGATION.search(text) or OTHER_TIMING_BASIS.search(REQUEST_LATENCY.sub("", text)):
        return ()
    requests = {}
    mentioned = set()
    current = None
    for clause in TIMING_CLAUSE.split(RUN_ID.sub("", text)):
        bases = [basis for basis, pattern in BASES if pattern.search(clause)]
        if len(bases) > 1:
            return ()
        if bases:
            current = bases[0]
            mentioned.add(current)
        if fields := explicit_percentiles(clause):
            if current is None:
                return ()
            requests.setdefault(current, set()).update(fields)
    if mentioned != requests.keys() or sum(map(len, requests.values())) < 2:
        return ()
    return tuple((basis, tuple(sorted(requests[basis]))) for basis, _ in BASES if basis in requests)


def partial_comparison(question, cohort, sources, budget, allowed):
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
    if not timing:
        return None
    # With no causal clause removed, retain the original punctuation and selectors.
    measurements = question if not topics else ". ".join(timing)
    whole, kept = question.casefold(), measurements.casefold()
    if (explicit_percentiles(whole) != explicit_percentiles(kept)
        or any(set(pattern.findall(whole)) != set(pattern.findall(kept)) for pattern in (RUN_ID, COHORT_ID))
        or experiment_shape(whole) != experiment_shape(kept)
        or any(bool(pattern.search(whole)) != bool(pattern.search(kept)) for _, pattern in BASES)):
        return None
    requests = explicit_metric_requests(kept)
    named = named_timing_cohort(measurements)
    effective_cohort = cohort or named
    mixed = any(basis == "request_latency" or set(fields) - set(TIMING_PERCENTILES) for basis, fields in requests)
    if not topics and not mixed:
        return None
    exact = exact_comparison(measurements, cohort, sources or {"experiment"}, allowed,
                             allow_unregistered_metrics=bool(mixed))
    route = exact or scoped_experiment(measurements, effective_cohort, sources, budget, allowed,
                                       named=bool(named), allow_unregistered_metrics=bool(mixed))
    if route and mixed:
        route = replace(route, basis_requests=requests)
    return PartialComparison(route, tuple(sorted(topics)), requests if mixed else ()) if route else None


def replay_partial_comparison(result, sources):
    scope = partial_comparison(result["question"], result["cohort"], set(result["required_sources"]),
                               result["budget"]["max_tools"], {"list_runs", "compare_runs"})
    if not scope or result.get("claim_verification") is not True or result["stop_reason"] != PARTIAL_ANSWER:
        return False
    evidence = {key: {name: value for name, value in row.items() if name != "id"} for key, row in sources.items()}
    verifier = VerifyClaims(evidence, result["trace"], cohort=result["cohort"], docs_version=result["document_version"])
    answer = scope.resolve(result["trace"], verifier)
    return answer is not None and answer == {key: value for key, value in result["answer"].items() if key != "references"}
