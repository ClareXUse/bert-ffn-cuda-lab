"""Model-independent retrieval plans for the evaluation baselines."""

import re

from .claim_verification import CONTROLLED
from .joint_evidence import GRAPH_QUERY, protocol_queries, starting_call
from .runtime_tools import TOOLS
from .scoped_evidence import ORIGIN, ScopedExperiment, cross_comparison, exact_comparison, profile_trace, scoped_experiment
from .trace_documents import profile_documentation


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


def registered_workflow(case, max_tools):
    """Collect registered receipts using case scope and explicit IDs before any model invocation."""
    question, cohort, version = case.question, case.cohort, case.docs_version
    sources, allowed = set(case.required_sources), set(TOOLS)
    trace_docs = profile_documentation(question, cohort, version, sources, max_tools, allowed)
    if trace_docs:
        trace = yield tool_call(trace_docs.start())
        for step in trace_docs.followups(trace):
            yield tool_call(step)
        return
    exact = exact_comparison(question, cohort, sources, allowed)
    if exact:
        yield tool_call(exact.start())
        return
    trace = profile_trace(question, cohort, sources, allowed)
    if trace:
        yield tool_call(trace.start())
        return
    cross = cross_comparison(question, cohort, sources, max_tools, allowed)
    if cross:
        step = cross.start()
        receipts = []
        while step:
            name, args = tool_call(step)
            output = yield name, args
            if name != "list_runs":
                break
            result = output.model_dump(mode="json")
            receipts.append({"origin": ORIGIN, "name": name, "arguments": args, "result": result})
            step = next(iter(cross.followups(result, receipts)), None)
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
    scoped = scoped_experiment(question, cohort, sources, max_tools, allowed)
    if scoped:
        listing = yield tool_call(scoped.start())
        for step in scoped.followups(listing.model_dump(mode="json")):
            yield tool_call(step)
        return
    yield from fixed_workflow(case, True)
