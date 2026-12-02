"""Complete the evidence set for scoped CUDA Graph protocol comparisons."""

import re

from .claim_verification import CONTROLLED, LEGACY, ProposedAnswer, legacy_signals, official_facts

REQUIRED = {"experiment", "code", "official_docs"}
GRAPH_QUERY = "Why CUDA Graphs cudaGraphLaunch CPU overhead"


def allows_completion(question, cohort, version, required):
    return (cohort in {LEGACY, CONTROLLED} and version == "2.7" and required == REQUIRED
            and re.search(r"(?i)(cuda\s*graph|graph\s*replay|cudaGraphLaunch|图重放)", question))


def requested_condition(question):
    prompt = question.lower()
    scopes = set(re.findall(r"\b(encoder|ffn)\b", prompt))
    shapes = set(re.findall(r"\bb(\d+)\s*[/ -]\s*s(\d+)\b", prompt))
    warmups = {int(next(value for value in parts if value)) for parts in
               re.findall(r"(\d+)\s*次(?:正式)?预热|warmup[ =-]*(\d+)|\bw(\d+)\b", prompt)}
    if len(scopes) == len(shapes) == len(warmups) == 1:
        scope, (batch, length), warmup = scopes.pop(), shapes.pop(), warmups.pop()
        if 1 <= warmup <= 1000:
            return (f"{scope}-b{batch}-s{length}" + ("-fp16" if "fp16" in prompt else ""), warmup)
    return None


def planned_call(name, args):
    return {"function": {"name": name, "arguments": args}, "origin": "required_source_completion"}


def starting_call(question, cohort, version, required, slots):
    if (not allows_completion(question, cohort, version, required)
        or not re.search(r"(?i)(compar|相对|对比|比较)", question)
        or slots < (5 if cohort == LEGACY else 6)):
        return []
    requested = requested_condition(question)
    if requested is None:
        return []
    case, warmup = requested
    return [planned_call("list_runs", {"cohort": cohort, "case": case, "warmup": warmup})]


def comparison_call(listing):
    if listing.status != "ok":
        return []
    runs = listing.data["runs"]
    ids = {mode: next((row["id"] for row in runs if row["mode"] == mode), None) for mode in ("eager", "graph")}
    if not all(ids.values()):
        return []
    return [planned_call("compare_runs", {"baseline_id": ids["eager"], "treatment_id": ids["graph"]})]


def comparison_in(trace, cohort, version, required, question):
    if not allows_completion(question, cohort, version, required):
        return None
    comparisons = [event for event in trace if event.get("name") == "compare_runs" and event.get("receipt")
                   and event["result"]["status"] == "ok"]
    if not comparisons:
        return None
    data = comparisons[-1]["result"]["data"]
    expected = ("cohort", "case", "warmup")
    condition = data["condition"]
    if condition["cohort"] != cohort or any(
        any(event["result"]["data"]["condition"][key] != condition[key] for key in expected)
        for event in comparisons
    ):
        return None
    if requested_condition(question) == (condition["case"], condition["warmup"]):
        return comparisons[-1]
    ids = set(re.findall(r"[a-z0-9-]+/[0-9]{3}-[a-z0-9-]+", question.lower()))
    chosen = arguments(comparisons[-1])
    if ids != {chosen["baseline_id"], chosen["treatment_id"]}:
        return None
    return comparisons[-1]


def arguments(event):
    return event.get("effective_arguments", event["arguments"])


def proof_parts(comparison, verifier):
    chosen = arguments(comparison)
    eager_id, graph_id = chosen["baseline_id"], chosen["treatment_id"]
    cohort = comparison["result"]["data"]["condition"]["cohort"]
    wanted_ids = {eager_id, graph_id}
    code, configs, graph_docs = {}, {}, []
    complete_warmup = False
    proof_ids = {item["id"] for item in official_facts()["cuda_graph_launch"]["proofs"]}
    for label, ref in verifier.evidence.items():
        if ref["kind"] == "official_docs" and ref["source_id"] in proof_ids:
            graph_docs.append(label)
        for event, index in verifier.proofs.get(label, ()):
            if event["name"] == "get_run_config" and arguments(event)["run_id"] in wanted_ids:
                configs[arguments(event)["run_id"]] = label
            if event["name"] != "search_code" or not arguments(event)["run_id"].startswith(cohort + "/"):
                continue
            excerpt = event["result"]["data"][index]["excerpt"]
            if cohort == LEGACY and ref["title"] == "scripts/round2_probe.py:run":
                for signal in legacy_signals(excerpt):
                    shows_common_warmup = (signal == "extra_replay_warmup"
                                           and "for _ in range(a.warmup):fn()" in excerpt)
                    if signal not in code or (shows_common_warmup and not complete_warmup):
                        code[signal] = label
                    complete_warmup |= shows_common_warmup
            if (cohort == CONTROLLED and ref["title"] == "scripts/timing_protocol.py:measure" and all(
                signal in excerpt for signal in ("formal_warmup", "sampling", "post_measurement_check", "write_csv")
            )):
                code["controlled_sequence"] = label
    return code, configs, graph_docs


def supplemental_calls(comparison, verifier, trace, slots):
    """Plan only missing lookups tied to the model's successful comparison."""
    code, configs, graph_docs = proof_parts(comparison, verifier)
    chosen = arguments(comparison)
    graph_id = chosen["treatment_id"]
    cohort = comparison["result"]["data"]["condition"]["cohort"]
    calls = []
    if not graph_docs:
        calls.append(("search_docs", {"query": GRAPH_QUERY, "version": "2.7", "kind": "official_docs", "limit": 2}))
    if cohort == LEGACY:
        for signal, query in (("extra_replay_warmup", "graph.replay warmup"),
                              ("interleaved_csv_and_check", "writer.writerow assert_close")):
            if signal not in code:
                calls.append(("search_code", {"run_id": graph_id, "query": query, "file": "scripts/round2_probe.py",
                                              "symbol": "run", "limit": 3}))
    else:
        if "controlled_sequence" not in code:
            calls.append(("search_code", {"run_id": graph_id,
                                          "query": "formal_warmup sampling post_measurement_check write_csv",
                                          "file": "scripts/timing_protocol.py", "symbol": "measure", "limit": 3}))
        for run_id in (chosen["baseline_id"], graph_id):
            if run_id not in configs:
                calls.append(("get_run_config", {"run_id": run_id}))
    # Allow for prior model behavior, including unsuccessful identical searches.
    calls = [(name, args) for name, args in calls if not any(
        event.get("name") == name and all(arguments(event).get(key) == value for key, value in args.items())
        for event in trace if event.get("event") == "tool" and isinstance(arguments(event), dict)
    )]
    return [planned_call(name, args) for name, args in calls[:max(0, slots)]]


def checked_options(comparison, verifier):
    code, configs, graph_docs = proof_parts(comparison, verifier)
    data, ids = comparison["result"]["data"], comparison["reference_ids"]
    condition = data["condition"]
    midpoint = len(data["baseline"]["processes"])
    if not graph_docs or not 0 < midpoint < len(ids):
        return []
    timing = {"kind": "timing_summary", "receipt": comparison["receipt"],
              **{key: condition[key] for key in ("cohort", "case", "warmup")},
              "citations": [ids[0], ids[midpoint]]}
    cohort = condition["cohort"]
    if cohort == LEGACY:
        if not {"extra_replay_warmup", "interleaved_csv_and_check"} <= set(code):
            return []
        sequence = [ids[0], *code.values()]
        fact = "legacy_sequence"
    else:
        if "controlled_sequence" not in code or len(configs) != 2:
            return []
        sequence = [code["controlled_sequence"], *configs.values()]
        fact = "controlled_sequence"
    claims = [timing, {"kind": "protocol", "fact": fact, "cohort": cohort, "citations": list(dict.fromkeys(sequence))},
              {"kind": "documentation", "fact": "cuda_graph_launch", "version": "2.7", "citations": graph_docs[:1]}]
    checked, issues = verifier.review(ProposedAnswer.model_validate({"status": "answered", "claims": claims}))
    return checked if not issues else []
