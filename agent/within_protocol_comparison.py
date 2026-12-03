"""Compare eager and Graph independently inside each registered timing protocol."""

import re

from .claim_verification import CONTROLLED, LEGACY, TIMING_PERCENTILES, VerifyClaims, render
from .scoped_evidence import (
    COHORT_EXCLUSION, COHORT_ID, OTHER_SOURCE_REQUEST, OTHER_TIMING_BASIS, RUN_ID, TIMING_ALIAS,
    TIMING_COMPARISON, TIMING_DEVICE, TIMING_PLATFORM, ComparisonRosters, ScopedExperiment, experiment_shape,
    requested_timing_modes, timing_basis_requests, timing_request_percentiles,
)


VERIFIED = "within_protocol_comparisons_verified"
MISSING = "within_protocol_comparison_unavailable"
BATCH_NAMES = {LEGACY: "旧协议", CONTROLLED: "P00"}
SEPARATE = re.compile(r"\b(?:for each of|within each|in each of)\b|分别在[^。！？；]{0,60}(?:内|中)", re.ASCII)
UNSUPPORTED_INTENT = re.compile(
    r"\b(?:why|caus\w*|proves?|pool\w*|combine\w*|cross[- ]protocol|across (?:both |the )?(?:batches|protocols)"
    r"|attribut\w*|which (?:batch|protocol)|(?:do not|don't|never) compare|without comparing)\b"
    r"|归因|证明|合并|跨协议|哪个(?:批次|协议)|不要比较|无需比较", re.ASCII)


class WithinProtocolComparison(ComparisonRosters):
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
        if unavailable:
            cohorts = "、".join(f"{BATCH_NAMES[row['cohort']]}（{row['cohort']}）" for row in unavailable)
            return render("insufficient_evidence", []) | {
                "answer": f"{cohorts} 缺少所请求条件下的完整 eager/Graph 登记配对，无法同时给出两套组内对照。",
                "refusal_evidence": {"code": MISSING, "unavailable": unavailable},
            }

        sections, claims = [], []
        for plan, _, _ in rosters:
            verified = plan.options(trace, verifier)
            if len(verified) != len(plan.basis_requests):
                return None
            sections.append(f"{BATCH_NAMES[plan.cohort]}（{plan.cohort}）\n" +
                            "\n".join(claim["text"] for claim in verified))
            claims.extend(verified)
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
    if not shape or shape[-2] is None or shape[-1] is None or not percentiles or set(percentiles) - set(TIMING_PERCENTILES):
        return None
    bases = timing_basis_requests(text, percentiles)
    legacy, p00 = (ScopedExperiment(batch, *shape, protocol_only=False, percentiles=percentiles, basis_requests=bases)
                   for batch in (LEGACY, CONTROLLED))
    return WithinProtocolComparison((legacy, p00))


def replay_within_protocol_comparison(result, sources, marker):
    route = within_protocol_comparison(result["question"], result["cohort"], set(result["required_sources"]),
                                       result["budget"]["max_tools"], {"list_runs", "compare_runs"})
    if not route or result.get("claim_verification") is not True:
        return False
    evidence = {key: {name: value for name, value in row.items() if name != "id"} for key, row in sources.items()}
    trace = result["trace"]
    expected = route.answer(trace, VerifyClaims(evidence, trace, docs_version=result["document_version"]))
    return (expected is not None and result["stop_reason"] == expected["status"]
            and marker == (VERIFIED if expected["status"] == "answered" else MISSING)
            and expected == {key: value for key, value in result["answer"].items() if key != "references"})
