"""Execute, score and resume bounded profiler question answering comparisons."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
import re
from statistics import fmean, median

from pydantic import TypeAdapter

from .claim_verification import CONTROLLED, LEGACY, rounded
from .eval_freeze import Case, FreezeError, Label, build_commitment, hash_bytes, parse_bundle, verify_commitment
from .evaluation_results import FILE as RESULT_MANIFEST, result_manifest, verify_results
from .observability import replay
from .ollama_local import Ollama
from .review_cases import DEFAULT_CASES, CaseLibrary
from .runtime import Budget, ToolTransport, run
from .runtime_tools import TOOLS
from .tasks import source_snapshot

BASE_ARMS = ("rag", "workflow", "agent")
HYBRID_METHOD = {"agent_rrf": "rrf", "agent_rrf_rerank": "rerank"}
GROUNDED_ARMS = {"agent_grounded", "agent_docs_recovery", "agent_bound_comparisons", "agent_trace_documents"}
LOCAL_ARMS = (*BASE_ARMS, "agent_no_code", "agent_case_memory", "agent_guided", "agent_release", "agent_scoped",
              "agent_grounded", "agent_docs_recovery", "agent_bound_comparisons", "agent_trace_documents", *HYBRID_METHOD)
BUDGET = Budget(max_tools=8, total_seconds=85, tool_timeout=12, model_timeout=40, model_retries=1)
SOURCE_ROOT = Path(__file__).parent
EVAL_VERSION = 4


def dump(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8", newline="\n")
    pending.replace(path)


def model_and_config(root, db, corpus, arms, retrieval=None):
    model = Ollama(output_tokens=850)
    if any(name != model.model for name in model.resident()):
        raise RuntimeError("Another local model is resident")
    details = model.describe()
    files = [SOURCE_ROOT / name for name in (
        "evaluate_answers.py", "eval_freeze.py", "observability.py", "reviewed_cases.json", "review_cases.py",
        "runtime.py", "runtime_tools.py", "runtime-requirements.lock", "service-requirements.lock",
        "hybrid_documents.py", "audit_eval_numbers.py", "joint_evidence.py", "scoped_evidence.py", "trace_documents.py",
        "evaluation_snapshot.py", "evaluation_results.py", "review_evaluation.py")]
    config = {"evaluator_version": EVAL_VERSION, "arms": arms, "model": details, "budget": vars(BUDGET),
              "source_snapshot": source_snapshot(root, db, corpus, portable=True),
              "source_snapshot_scheme": "portable-index/1",
              "implementation": {path.name: hash_bytes(path.read_bytes().replace(b"\r\n", b"\n")) for path in files}}
    if retrieval:
        command, fingerprints = retrieval
        config["hybrid"] = {"launcher_sha256": hash_bytes(json.dumps(command, ensure_ascii=True).encode()),
                            "corpus": fingerprints[0], "vectors": fingerprints[1], "models_manifest": fingerprints[2]}
    return model, config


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


def run_case(case, arm, model, transport, library):
    guided = arm == "agent_guided"
    workflow = fixed_workflow(case, arm != "rag") if arm in ("rag", "workflow", "agent_guided") else None
    hints = ()
    if arm == "agent_case_memory" and case.cohort in {LEGACY, CONTROLLED}:
        protocol = "round02-legacy" if case.cohort == LEGACY else "p00-controlled-v1"
        hints = library.hints(case.cohort, protocol)
    return run(case.question, model, transport, budget=BUDGET, required_sources=case.required_sources,
               cohort=case.cohort, docs_version=case.docs_version, verify_claims=True,
               case_hints=hints, tool_names=set(TOOLS) - {"search_code"} if arm == "agent_no_code" else None,
               workflow=workflow, guided=guided, complete_sources=arm in (GROUNDED_ARMS | {"agent_release", "agent_scoped"}),
               scoped_experiments=arm in (GROUNDED_ARMS | {"agent_scoped"}), grounded_diagnostics=arm in GROUNDED_ARMS,
               recover_docs=arm in {"agent_docs_recovery", "agent_bound_comparisons", "agent_trace_documents"},
               bind_explicit_runs=arm in {"agent_bound_comparisons", "agent_trace_documents"},
               bind_trace_docs=arm == "agent_trace_documents")


class HybridTransport:
    def __init__(self, transport, retrieval, method):
        self.local = transport
        argv, fingerprints = retrieval
        self.command = [*argv, "--method", method, "--fingerprints", ",".join(fingerprints)]

    def invoke(self, name, arguments, timeout):
        if name != "search_docs":
            return self.local.invoke(name, arguments, timeout)
        return ToolTransport._execute(self.command, {"name": name, "arguments": arguments}, timeout)


def matched_number(target, items):
    for item in items:
        if all(item[key] == getattr(target, key) for key in ("field", "cohort", "case", "warmup")):
            value = rounded(Decimal(target.value), item["display"])
            unit = item["unit"] == target.unit
            denominator = (item["denominator_ms"] is None if target.denominator_ms is None else
                           bool(item["denominator_ms"]) and rounded(Decimal(target.denominator_ms), item["denominator_ms"]))
            return {"field": target.field, "value": value, "unit": unit, "denominator": denominator}
    return {"field": target.field, "value": False, "unit": False, "denominator": False}


def matches_refusal(target, trace):
    for event in trace:
        if event["event"] != "tool" or event["name"] != target.tool:
            continue
        args = event.get("effective_arguments", event.get("arguments"))
        if not isinstance(args, dict) or not all(args.get(key) in values for key, values in target.arguments.items()):
            continue
        result = event["result"]
        if target.error and result["status"] == "error" and result["error"]["code"] == target.error:
            return True
        if target.modes and result["status"] == "ok" and args.get("mode") is None:
            data = result["data"]
            runs = data.get("runs") if isinstance(data, dict) else None
            if (isinstance(runs, list) and data.get("matches") == len(runs)
                and all(isinstance(row, dict) and row.get("mode") in target.modes for row in runs)
                and set(target.modes) == {row["mode"] for row in runs}):
                return True
    return False


def score(label, result):
    answer = result["answer"]
    metrics = replay(result)
    refs = {entry["source_id"] for entry in answer["references"]}
    required_answer = label.outcome == "answered"
    cited = (bool(refs) and refs.issubset(label.source_ids) and
             all(refs.intersection(group) for group in label.evidence_groups)) if required_answer else not refs
    checked = [item for item in answer.get("claims", ()) if item["check_status"] == "deterministic_checks_passed"]
    checks = [item["claim"] for item in checked]
    measurements = [item for item in checks if item["kind"] == "measurement"]
    measurements.extend(row for item in checked for row in item.get("measurements", ()))
    numbers = [matched_number(target, measurements) for target in label.numbers]
    traces = [{"field": target.field, "passed": any(
        claim["claim"].get("run_id") == target.run_id and item["field"] == target.field
        and item["unit"] == target.unit and item["value"] == target.value
        for claim in checked for item in claim.get("trace_metrics", ())
    )} for target in label.trace_numbers]
    refusal = any(matches_refusal(target, result["trace"]) for target in label.refusal_receipts)
    facts = set(label.facts).issubset({item.get("fact") for item in checks})
    ranking = list(dict.fromkeys(source["source_id"] for event in result["trace"]
                                  if event["event"] == "tool" and event["name"] == "search_docs"
                                  for source in event["result"]["sources"]))[:5]
    ir = None
    if label.retrieval_ids:
        expected = set(label.retrieval_ids)
        positions = [rank for rank, source_id in enumerate(ranking, start=1) if source_id in expected]
        ir = {"recall_at_5": len(positions) / len(expected), "reciprocal_rank": 1 / min(positions) if positions else 0,
              "returned_source_ids": ranking}
    outcome = label.outcome == answer["status"]
    numeric_ok = all(item["value"] and item["unit"] and item["denominator"] for item in numbers)
    result = {"answer_status": answer["status"], "expected_status": label.outcome, "answer_or_refusal": outcome,
            "citation_identity": cited, "fact_ids": facts, "numeric_checks": numbers,
            "deterministic_gate": all((outcome, cited, facts, numeric_ok)), "doc_retrieval": ir,
            "failure_category": metrics["outcome"]["failure_category"], **metrics["metrics"]}
    if traces:
        result["trace_checks"] = traces
        result["deterministic_gate"] &= all(item["passed"] for item in traces)
    if label.refusal_receipts:
        result["refusal_evidence"] = refusal
        result["deterministic_gate"] &= refusal
    return result


def fraction(values):
    return {"passed": sum(values), "total": len(values)}


def summarize(rows):
    latencies = sorted(row["duration_ms"] for row in rows)
    docs = [row["doc_retrieval"] for row in rows if row["doc_retrieval"] is not None]
    numbers = [item for row in rows for item in row["numeric_checks"]]
    refusal = [row["answer_or_refusal"] for row in rows if row["expected_status"] == "insufficient_evidence"]
    result = {"questions": len(rows),
            "deterministic_gate": fraction([row["deterministic_gate"] for row in rows]),
            "citation_identity": fraction([row["citation_identity"] for row in rows]),
            "status_decision": fraction([row["answer_or_refusal"] for row in rows]),
            "expected_refusal": fraction(refusal),
            "numbers": {key: fraction([item[key] for item in numbers]) for key in ("value", "unit", "denominator")},
            "retrieval": {"questions": len(docs),
                          "mean_recall_at_5": fmean(r["recall_at_5"] for r in docs) if docs else None,
                          "mrr": fmean(r["reciprocal_rank"] for r in docs) if docs else None},
            "failure_categories": dict(Counter(row["failure_category"] for row in rows)),
            "latency_ms": {"p50": median(latencies), "p95_nearest_rank": latencies[math.ceil(len(latencies) * .95) - 1]},
            "totals": {key: sum(row[key] for row in rows) for key in ("tool_calls", "model_calls", "input_tokens", "output_tokens")},
            "independent_review_count": 0}
    trace_checks = [item["passed"] for row in rows for item in row.get("trace_checks", ())]
    refusals = [row["refusal_evidence"] for row in rows if "refusal_evidence" in row]
    if trace_checks:
        result["trace_values_and_units"] = fraction(trace_checks)
    if refusals:
        result["refusal_evidence"] = fraction(refusals)
    return result


def evaluate(args, model, config, retrieval):
    from .audit_eval_numbers import audit, audit_traces
    from .evidence import EvidenceCatalog

    workspace_args = (args.root, args.db, args.corpus)
    byte_snapshot = source_snapshot(*workspace_args)
    if source_snapshot(*workspace_args, portable=True) != config["source_snapshot"]:
        raise ValueError("Evidence differs from the evaluation configuration")
    inputs = {path: path.read_bytes() for path in (args.questions, args.labels)}
    held_bundle = parse_bundle(inputs[args.questions], inputs[args.labels], args.split)
    split = held_bundle[0]
    config_bytes = (json.dumps(config, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if args.split == "holdout":
        required = (args.manifest, args.rubric, args.dev_questions, args.dev_labels)
        if any(path is None for path in required):
            raise ValueError("A frozen manifest, rubric and both public development files are required for a holdout run")
        inputs.update({path: path.read_bytes() for path in required})
        development = parse_bundle(inputs[args.dev_questions], inputs[args.dev_labels], "development")
        expected = build_commitment(development, held_bundle, config_bytes, inputs[args.rubric])
        verify_commitment(inputs[args.manifest], expected)
    elif args.manifest:
        inputs[args.manifest] = args.manifest.read_bytes()
    cases = TypeAdapter(list[Case]).validate_json(inputs[args.questions])
    labels = {item.id: item for item in TypeAdapter(list[Label]).validate_json(inputs[args.labels])}
    catalog = EvidenceCatalog(args.root, args.db)
    discrepancies, _ = audit(catalog, labels.values())
    if discrepancies:
        raise ValueError("Numeric targets disagree with registered raw timing data. Audit the labels before running.")
    audit_traces(catalog, labels.values())
    arms = tuple(args.arms)
    if len(set(arms)) != len(arms):
        raise ValueError("Each arm may be selected once")
    identity = {"split": args.split, "bundle": split, "arms": list(arms), "configuration": config,
                "result_manifest_required": True}
    if args.manifest:
        identity["freeze_sha256"] = hash_bytes(inputs[args.manifest])
    args.output.mkdir(parents=True, exist_ok=True)
    index = args.output / "run.json"
    if index.exists():
        if json.loads(index.read_bytes()) != identity:
            raise ValueError("Evaluation output belongs to a different run")
    else:
        if any(args.output.iterdir()):
            raise ValueError("Use a fresh output directory for a new evaluation")
        dump(index, identity)
    index_bytes = index.read_bytes()
    manifest = args.output / RESULT_MANIFEST
    if manifest.exists():
        verify_results(args.output, index_bytes)
        return
    library = CaseLibrary.read(DEFAULT_CASES)
    transport = ToolTransport(args.root, args.db, args.corpus)
    transports = {arm: HybridTransport(transport, retrieval, HYBRID_METHOD[arm]) if arm in HYBRID_METHOD
                  else transport for arm in arms}
    summaries = {arm: [] for arm in arms}
    cells = {}
    for position, case in enumerate(cases):
        # Rotate the execution order so one arm does not always have the cold first request.
        offset = position % len(arms)
        for arm in arms[offset:] + arms[:offset]:
            out = args.output / f"{case.id}.{arm}.json"
            previous = out.read_bytes() if out.exists() else None
            cached = json.loads(previous) if previous is not None else None
            result = cached["result"] if cached is not None else run_case(case, arm, model, transports[arm], library)
            metric = score(labels[case.id], result)
            cell = {"case_id": case.id, "arm": arm, "score": metric, "result": result}
            if cached is not None:
                if cached != cell or result["question"] != case.question:
                    raise ValueError("Saved evaluation cell does not match the verified case and score")
                raw = previous
            else:
                dump(out, cell)
                raw = out.read_bytes()
                if args.split == "development":
                    print(case.id, arm, result["stop_reason"], flush=True)
            cells[(case.id, arm)] = hash_bytes(raw)
            summaries[arm].append(metric)
        if args.split == "holdout" and ((position + 1) % 10 == 0 or position + 1 == len(cases)):
            print(f"Completed {position + 1}/{len(cases)} planned cases.", flush=True)
    if (model.describe() != config["model"] or source_snapshot(*workspace_args) != byte_snapshot
        or source_snapshot(*workspace_args, portable=True) != config["source_snapshot"]):
        raise ValueError("Model or evidence changed while the evaluation ran")
    if any(path.read_bytes() != raw for path, raw in inputs.items()) or index.read_bytes() != index_bytes:
        raise ValueError("Evaluation input or run identity changed during execution")
    results = {arm: summarize(scores) for arm, scores in summaries.items()}
    summary = args.output / "summary.json"
    dump(summary, {"split": args.split, "verified_utc": datetime.now(timezone.utc).isoformat(), "arms": results})
    dump(manifest, result_manifest(index_bytes, summary.read_bytes(), cells))
    verify_results(args.output, index_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "db", "corpus"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("questions", "labels", "output", "manifest", "rubric", "write-config", "dev-questions", "dev-labels"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--retrieval-command", type=Path, help="Operator-owned JSON argv for the hybrid worker")
    parser.add_argument("--vector-db", type=Path)
    parser.add_argument("--retrieval-models", type=Path)
    parser.add_argument("--arms", choices=LOCAL_ARMS, nargs="+", default=list(BASE_ARMS))
    parser.add_argument("--split", choices=("development", "holdout"), default="development")
    args = parser.parse_args()
    if args.write_config is None and not (args.questions and args.labels and args.output):
        parser.error("--questions, --labels and --output are required when running an evaluation")
    retrieval = None
    if any(arm in HYBRID_METHOD for arm in args.arms):
        if not (args.retrieval_command and args.vector_db and args.retrieval_models):
            parser.error("Hybrid arms require --retrieval-command, --vector-db, and --retrieval-models")
        argv = json.loads(args.retrieval_command.read_bytes())
        if not isinstance(argv, list) or not argv or any(not isinstance(item, str) or not item for item in argv):
            parser.error("Expected a nonempty array of argument strings for the hybrid launcher")
        fingerprints = tuple(hash_bytes(path.read_bytes()) for path in (
            args.corpus, args.vector_db, args.retrieval_models / "manifest.json"))
        retrieval = argv, fingerprints
    model, config = model_and_config(args.root, args.db, args.corpus, args.arms, retrieval)
    if args.write_config:
        dump(args.write_config, config)
    else:
        try:
            evaluate(args, model, config, retrieval)
        except FreezeError as exc:
            parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
