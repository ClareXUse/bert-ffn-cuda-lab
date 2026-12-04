"""Model-independent retrieval plans for the evaluation baselines."""

import re

from .claim_verification import CONTROLLED, TIMING_PERCENTILES
from .comparison_attribution import partial_comparison
from .comparison_refusals import comparison_gap
from .joint_evidence import (
    GRAPH_QUERY, checked_options, comparison_in, protocol_queries, starting_call, verified_options,
)
from .runtime_tools import TOOLS
from .scoped_evidence import (
    ORIGIN, CrossComparison, ExactComparison, NativeTimingScope, ProfileTrace, ScopedExperiment,
    cross_comparison, exact_comparison, named_timing_cohort, native_timing_scope, profile_trace, scoped_experiment, timing_basis_requests,
    timing_request_percentiles,
)
from .trace_documents import ProfileDocumentation, documentation_matches, profile_documentation
from .trace_requests import TracePair, trace_pair
from .trace_timing import TraceTiming, trace_timing
from .within_protocol_comparison import WithinProtocolComparison, within_protocol_comparison


def fixed_workflow(case, with_experiment):
    if not with_experiment or "official_docs" in case.required_sources or not case.required_sources:
        docs = {"query": case.question[:500], "kind": "official_docs", "limit": 3}
        if case.docs_version:
            docs["version"] = case.docs_version
        yield "search_docs", docs
    if not with_experiment or "experiment" not in case.required_sources:
        return
    question = case.question.lower()
    explicit = list(dict.fromkeys(re.findall(r"[a-z0-9-]+/[0-9]{3}-[a-z0-9-]+", question)))
    comparisons = re.search(r"compare|difference|relative|denominator|对比|比较|相对|分母", question)
    if explicit:
        if comparisons and len(explicit) == 2:
            eager = next((rid for rid in explicit if "-eager-" in rid), None)
            graph = next((rid for rid in explicit if "-graph-" in rid), None)
            if eager and graph:
                yield "compare_runs", {"baseline_id": eager, "treatment_id": graph}
                return
        for rid in explicit[:2]:
            yield "get_run_config", {"run_id": rid}
        return
    scope = re.search(r"\b(encoder|ffn)\b", question)
    shape = re.search(r"\bb(\d+)\s*[/ -]\s*s(\d+)\b", question)
    warmup = re.search(r"(\d+)\s*次(?:正式)?预热|warmup[ =-]*(\d+)|\bw(\d+)\b", question)
    if not (case.cohort and scope and shape):
        return
    config = f"{scope[1]}-b{shape[1]}-s{shape[2]}"
    if "fp16" in question:
        config += "-fp16"
    selectors = {"cohort": case.cohort, "case": config}
    if warmup:
        selectors["warmup"] = int(next(value for value in warmup.groups() if value))
    listing = yield "list_runs", selectors
    if listing.status != "ok":
        return
    rows = listing.data["runs"]
    for eager in (row for row in rows if row["mode"] == "eager"):
        graph = next((row for row in rows if row["mode"] == "graph" and row["warmup"] == eager["warmup"]), None)
        if graph:
            if comparisons:
                yield "compare_runs", {"baseline_id": eager["id"], "treatment_id": graph["id"]}
            else:
                yield "get_run_config", {"run_id": eager["id"]}
                yield "get_run_config", {"run_id": graph["id"]}
            return
    if rows:
        yield "get_run_config", {"run_id": rows[0]["id"]}


def tool_call(plan):
    fn = plan["function"]
    return fn["name"], fn["arguments"]


def scoped_route(case, max_tools):
    question, cohort, version = case.question, case.cohort, case.docs_version
    named = named_timing_cohort(question)
    cohort = cohort or named
    sources, allowed = set(case.required_sources), set(TOOLS)
    if paired := trace_pair(question, cohort, sources, max_tools, allowed):
        return paired
    compound = trace_timing(question, cohort, sources, max_tools, allowed, docs_version=version)
    if compound:
        return compound
    partial = partial_comparison(question, cohort, sources, max_tools, allowed)
    return ((partial.route if partial else None)
            or profile_documentation(question, cohort, version, sources, max_tools, allowed)
            or exact_comparison(question, cohort, sources, allowed)
            or native_timing_scope(question, cohort, sources, allowed)
            or profile_trace(question, cohort, sources, allowed)
            or cross_comparison(question, cohort, sources, max_tools, allowed)
            or within_protocol_comparison(question, cohort, sources, max_tools, allowed)
            or scoped_experiment(question, cohort, sources, max_tools, allowed, named=bool(named)))


def registered_candidates(case, max_tools):
    """Prepare checked claims using the same scoped routes as the fixed prefetch."""
    route = scoped_route(case, max_tools)
    sources = set(case.required_sources)
    facts = [fact for fact, _ in documentation_matches(case.question)]

    def candidates(trace, verifier):
        tool_events = [event for event in trace if event["event"] == "tool"]
        if isinstance(route, (ExactComparison, NativeTimingScope, ProfileTrace, ScopedExperiment)):
            return route.options([{**event, "origin": ORIGIN} for event in tool_events], verifier)
        comparison = comparison_in(tool_events, case.cohort, case.docs_version, sources, case.question)
        if comparison:
            requested = timing_request_percentiles(case.question)
            if requested and set(requested) <= set(TIMING_PERCENTILES):
                bases = timing_basis_requests(case.question, requested)
                return checked_options(comparison, verifier, bases) if bases else []
            return checked_options(comparison, verifier)
        if sources == {"official_docs"} and len(facts) == 1 and case.docs_version:
            for ref, evidence in verifier.evidence.items():
                if evidence["kind"] == "official_docs":
                    checked = verified_options([{"kind": "documentation", "fact": facts[0],
                                                "version": case.docs_version, "citations": [ref]}], verifier)
                    if checked:
                        return checked
        return []

    return candidates


def registered_workflow(case, max_tools):
    """Collect registered receipts using case scope and explicit IDs before any model invocation."""
    question, cohort, version = case.question, case.cohort, case.docs_version
    sources = set(case.required_sources)
    route = scoped_route(case, max_tools)
    if route is None:
        gap = comparison_gap(question, cohort or named_timing_cohort(question), sources, max_tools, set(TOOLS))
        route = gap.route if gap else None
    if isinstance(route, TracePair):
        for call in route.calls():
            yield tool_call(call)
        return
    if isinstance(route, TraceTiming):
        yield tool_call(route.start())
        result = yield tool_call(route.timing.start())
        for step in route.followups(result.model_dump(mode="json")):
            yield tool_call(step)
        if route.documentation:
            for step in route.documentation.lookups():
                yield tool_call(step)
        return
    if isinstance(route, ProfileDocumentation):
        trace = yield tool_call(route.start())
        for step in route.followups(trace):
            result = yield tool_call(step)
            if result.status == "error" and result.error.code == "source_version_missing":
                return
        return
    if isinstance(route, NativeTimingScope):
        result = yield tool_call(route.start())
        if not route.run_id:
            for step in route.followups(result.model_dump(mode="json")):
                yield tool_call(step)
        return
    if isinstance(route, (ExactComparison, ProfileTrace)):
        yield tool_call(route.start())
        return
    if isinstance(route, (CrossComparison, WithinProtocolComparison)):
        receipts = []
        pending = [route.start()]
        while pending:
            name, args = tool_call(pending.pop(0))
            output = yield name, args
            if name == "list_runs":
                result = output.model_dump(mode="json")
                receipts.append({"origin": ORIGIN, "name": name, "arguments": args, "result": result})
                pending.extend(route.followups(result, receipts))
        return
    joint = starting_call(question, cohort, version, sources, max_tools)
    if joint:
        listing = yield tool_call(joint[0])
        pair = ScopedExperiment.pair(listing.model_dump(mode="json"))
        if pair:
            eager, graph = (pair[mode]["id"] for mode in ("eager", "graph"))
            comparison = yield "compare_runs", {"baseline_id": eager, "treatment_id": graph}
            if comparison.status == "ok":
                yield "search_docs", {"query": GRAPH_QUERY, "kind": "official_docs", "version": version, "limit": 2}
                for _, args in protocol_queries(cohort, graph):
                    yield "search_code", args
                if cohort == CONTROLLED:
                    for run_id in (eager, graph):
                        yield "get_run_config", {"run_id": run_id}
        return
    if isinstance(route, ScopedExperiment):
        listing = yield tool_call(route.start())
        for step in route.followups(listing.model_dump(mode="json")):
            yield tool_call(step)
        return
    if sources == {"official_docs"} and version:
        matches = documentation_matches(question)
        if len(matches) == 1:
            yield "search_docs", {"query": matches[0][1], "kind": "official_docs", "version": version, "limit": 3}
            return
    yield from fixed_workflow(case, True)
