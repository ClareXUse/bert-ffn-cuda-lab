"""Compare eager and Graph independently inside each registered timing protocol."""

from dataclasses import dataclass, replace
import re

from .claim_verification import CONTROLLED, LEGACY, TIMING_PERCENTILES, VerifyClaims, render
from .comparison_refusals import CODE as METRIC_UNAVAILABLE, DISPLAY, available_comparison_metrics
from .scoped_evidence import (
    COHORT_EXCLUSION, COHORT_ID, OTHER_SOURCE_REQUEST, OTHER_TIMING_BASIS, RUN_ID, TIMING_ALIAS,
    TIMING_COMPARISON, TIMING_DEVICE, TIMING_PLATFORM, ComparisonRosters, ScopedExperiment, experiment_shape,
    requested_timing_modes, timing_basis_requests, timing_request_percentiles,
)
from .trace_requests import PARTIAL_ANSWER


VERIFIED = "within_protocol_comparisons_verified"
MISSING = "within_protocol_comparison_unavailable"
PARTIAL = "within_protocol_comparisons_partial"
MARKERS = {"answered": VERIFIED, PARTIAL_ANSWER: PARTIAL, "insufficient_evidence": MISSING}
BATCH_NAMES = {LEGACY: "旧协议", CONTROLLED: "P00"}
SEPARATE = re.compile(r"\b(?:for each of|within each|in each of)\b|分别在[^。！？；]{0,60}(?:内|中)", re.ASCII)
REQUEST_AVAILABLE = re.compile(
    r"\b(?:report|return|show|keep) (?:the )?(?:available|verified) (?:results|measurements|comparisons)\b"
    r"|(?:保留|给出|返回)(?:其他|其余)?(?:已核验|可核验|有证据)的(?:结果|指标|对照)", re.ASCII)
NEGATE_AVAILABLE = re.compile(r"(?:\b(?:do not|don't|never)|不要|不必|无需)\s*$", re.ASCII)
UNSUPPORTED_INTENT = re.compile(
    r"\b(?:why|caus\w*|proves?|pool\w*|combine\w*|cross[- ]protocol|across (?:both |the )?(?:batches|protocols)"
    r"|attribut\w*|which (?:batch|protocol)|(?:do not|don't|never) compare|without comparing)\b"
    r"|归因|证明|合并|跨协议|哪个(?:批次|协议)|不要比较|无需比较", re.ASCII)


@dataclass(frozen=True)
class WithinProtocolComparison(ComparisonRosters):
    allow_partial: bool = False

    @property
    def measurement_counts(self):
        return (1, 2) if self.allow_partial else (2,)

    def answer(self, trace, verifier):
        rosters = self.rosters(trace)
        if not rosters:
            return None
        unavailable = []
        for plan, index, pair in rosters:
            if pair:
                continue
            roster = trace[index]["result"]
            reason = roster["error"]["code"] if roster["status"] == "error" else "incomplete_mode_pair"
            unavailable.append({"cohort": plan.cohort, "trace_index": index, "tool": "list_runs", "code": reason})
        if unavailable and not self.allow_partial:
            cohorts = "、".join(f"{BATCH_NAMES[row['cohort']]}（{row['cohort']}）" for row in unavailable)
            return render("insufficient_evidence", []) | {
                "answer": f"{cohorts} 缺少所请求条件下的完整 eager/Graph 登记配对，无法同时给出两套组内对照。",
                "refusal_evidence": {"code": MISSING, "unavailable": unavailable},
            }

        sections, claims = [], []
        for plan, _, pair in rosters:
            if not pair:
                continue
            requests = plan.basis_requests
            if self.allow_partial:
                receipts = list(plan.timing_receipts(trace))
                if len(receipts) != 1:
                    return None
                index, event = receipts[0]
                available = available_comparison_metrics(event)
                if not available:
                    return None
                missing = [{"basis": basis, "percentile": percentile} for basis, fields in requests
                           for percentile in fields if percentile not in available.get(basis, ())]
                if missing:
                    unavailable.append({"cohort": plan.cohort, "trace_index": index, "tool": "compare_runs",
                                        "code": METRIC_UNAVAILABLE, "missing_metrics": missing})
                requests = tuple((basis, kept) for basis, fields in requests
                                 if (kept := tuple(field for field in fields if field in available.get(basis, ()))))
            if not requests:
                continue
            verified = replace(plan, basis_requests=requests).options(trace, verifier)
            if len(verified) != len(requests):
                return None
            sections.append(f"{BATCH_NAMES[plan.cohort]}（{plan.cohort}）\n" +
                            "\n".join(claim["text"] for claim in verified))
            claims.extend(verified)
        if unavailable:
            answer = render(PARTIAL_ANSWER if claims else "insufficient_evidence", claims)
            for row in unavailable:
                name = BATCH_NAMES[row["cohort"]]
                missing = row.get("missing_metrics")
                if missing:
                    fields = "、".join(f"{DISPLAY[field['basis']]} {field['percentile'].upper()}" for field in missing)
                    sections.append(f"{name}（{row['cohort']}）未登记所请求的 {fields}。")
                else:
                    sections.append(f"{name}（{row['cohort']}）缺少所请求条件下的完整 eager/Graph 登记配对。")
            if claims:
                sections.append("相对变化以所属批次的 eager 为分母。")
            answer["answer"] = "\n\n".join(sections)
            answer["refusal_evidence"] = {"code": MARKERS[answer["status"]], "unavailable": unavailable}
            return answer
        answer = render("answered", claims)
        answer["answer"] = "\n\n".join(sections) + "\n\n每组相对变化以本批次的 eager 为分母。两组结果按各自的采样协议解读。"
        return answer


def within_protocol_comparison(question, cohort, sources, budget, allowed):
    text = question.casefold()
    if (cohort or sources - {"experiment"} or budget < 1 or not {"list_runs", "compare_runs"} <= allowed
        or not SEPARATE.search(text) or not TIMING_COMPARISON.search(text) or len(requested_timing_modes(text)) != 2
        or RUN_ID.search(text) or COHORT_ID.search(text) or TIMING_PLATFORM.search(text)
        or any((match[1] or match[2]) != "3090" or COHORT_EXCLUSION.search(text[:match.start()])
               for match in TIMING_DEVICE.finditer(text))
        or OTHER_SOURCE_REQUEST.search(text) or OTHER_TIMING_BASIS.search(text) or UNSUPPORTED_INTENT.search(text)):
        return None
    aliases = list(TIMING_ALIAS.finditer(text))
    if ({match.lastgroup for match in aliases} != {"legacy", "controlled"}
        or any(COHORT_EXCLUSION.search(text[:match.start()]) for match in aliases)):
        return None
    shape = experiment_shape(text)
    percentiles = timing_request_percentiles(text)
    allow_partial = any(not (NEGATE_AVAILABLE.search(text[:match.start()]) or COHORT_EXCLUSION.search(text[:match.start()]))
                        for match in REQUEST_AVAILABLE.finditer(text))
    if (not shape or shape[-2] is None or shape[-1] is None or not percentiles
        or (not allow_partial and set(percentiles) - set(TIMING_PERCENTILES))):
        return None
    bases = timing_basis_requests(text, percentiles)
    if not bases:
        return None
    legacy, p00 = (ScopedExperiment(batch, *shape, protocol_only=False, percentiles=percentiles, basis_requests=bases)
                   for batch in (LEGACY, CONTROLLED))
    return WithinProtocolComparison((legacy, p00), allow_partial=allow_partial)


def replay_within_protocol_comparison(result, sources, marker):
    route = within_protocol_comparison(result["question"], result["cohort"], set(result["required_sources"]),
                                       result["budget"]["max_tools"], {"list_runs", "compare_runs"})
    if not route or result.get("claim_verification") is not True:
        return False
    evidence = {key: {name: value for name, value in row.items() if name != "id"} for key, row in sources.items()}
    trace = result["trace"]
    expected = route.answer(trace, VerifyClaims(evidence, trace, docs_version=result["document_version"]))
    return (expected is not None and result["stop_reason"] == expected["status"]
            and marker == MARKERS[expected["status"]]
            and expected == {key: value for key, value in result["answer"].items() if key != "references"})
