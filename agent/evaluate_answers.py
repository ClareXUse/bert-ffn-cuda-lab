"""Execute, score and resume bounded profiler question answering comparisons."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
from statistics import fmean, median

from pydantic import TypeAdapter, ValidationError

from .claim_verification import CONTROLLED, LEGACY, ProposedAnswer, VerifyClaims, render, rounded, timing_basis
from .comparison_attribution import CODE as ATTRIBUTION_GAP, METRIC_PARTIAL
from .eval_freeze import Case, FreezeError, Label, build_commitment, hash_bytes, parse_bundle, verify_commitment
from .evaluation_results import FILE as RESULT_MANIFEST, result_manifest, verify_results
from .evaluation_snapshot import PORTABLE_INDEX_SCHEME
from .frozen_receipts import FrozenTransport, load_receipts, tool_rows
from .observability import replay
from .ollama_local import Ollama
from .review_cases import DEFAULT_CASES, CaseLibrary
from .registered_workflow import fixed_workflow, registered_candidates, registered_workflow
from .runtime import Budget, ToolTransport, run
from .runtime_tools import TOOLS
from .tasks import source_snapshot
from .trace_requests import PAIR_MARKERS, PARTIAL_ANSWER, checked_trace_gap, checked_trace_refusal
from .trace_timing import PARTIAL as TRACE_TIMING_PARTIAL
from .trace_timing import UNAVAILABLE as TRACE_TIMING_UNAVAILABLE
from .within_protocol_comparison import PARTIAL as WITHIN_PROTOCOL_PARTIAL

BASE_ARMS = ("rag", "workflow", "agent")
RELEASE_AGENT = "agent_trace_documents"
RELEASE_NO_CODE = RELEASE_AGENT + "_no_code"
RELEASE_CASE_MEMORY = RELEASE_AGENT + "_case_memory"
RELEASE_RETRIEVAL = {RELEASE_AGENT + "_rrf": "rrf", RELEASE_AGENT + "_rrf_rerank": "rerank"}
RELEASE_VARIANTS = (RELEASE_NO_CODE, RELEASE_CASE_MEMORY, *RELEASE_RETRIEVAL)
HOLDOUT_ARMS = ("rag", "workflow_registered_candidates", RELEASE_AGENT)
HYBRID_METHOD = {"agent_rrf": "rrf", "agent_rrf_rerank": "rerank", **RELEASE_RETRIEVAL}
GROUNDED_ARMS = {"agent_grounded", "agent_docs_recovery", "agent_bound_comparisons", RELEASE_AGENT}
REGISTERED_ARMS = ("workflow_registered", "workflow_registered_schema", "workflow_registered_candidates")
LOCAL_ARMS = (*BASE_ARMS, *REGISTERED_ARMS, "agent_no_code", "agent_case_memory", "agent_guided", "agent_release", "agent_scoped",
              "agent_grounded", "agent_docs_recovery", "agent_bound_comparisons", RELEASE_AGENT,
              RELEASE_NO_CODE, RELEASE_CASE_MEMORY, *HYBRID_METHOD)
BUDGET = Budget(max_tools=8, total_seconds=85, tool_timeout=12, model_timeout=40, model_retries=1)
SOURCE_ROOT = Path(__file__).parent
EVAL_VERSION = 27
REFUSAL_TERMINAL_VERSION = 22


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
        "evaluate_answers.py", "eval_freeze.py", "eval_overlap.py", "inspect_eval_overlap.py", "reviewer_preflight.py",
        "observability.py", "release_evaluation.py", "release_preflight.py", "registered_receipts.py", "numeric_evidence_audit.py", "reviewed_cases.json", "review_cases.py",
        "runtime.py", "runtime_tools.py", "native_baseline.py", "laptop-native-pins.json", "runtime-requirements.lock", "service-requirements.lock",
        "hybrid_documents.py", "audit_eval_numbers.py", "joint_evidence.py", "scoped_evidence.py", "comparison_refusals.py", "trace_documents.py",
        "trace_timing.py", "within_protocol_comparison.py",
                            "evaluation_snapshot.py", "evaluation_results.py", "review_evaluation.py", "registered_workflow.py",
                            "comparison_attribution.py",
        "claim_verification.py", "official-diagnostic-facts.json", "official-document-sections.json", "profiler-docs-26.json",
        "profiler-docs-251.json", "profiler-docs-111.json", "profile_capture_diagnosis.py", "profile_schedule_diagnosis.py",
        "profile_window_diagnosis.py", "trace_window_evidence.py", "trace-window-pins.json",
        "ollama_local.py", "model_deadline.py", "frozen_receipts.py", "trace_requests.py", "blind_review.py", "blind_review.html")]
    config = {"evaluator_version": EVAL_VERSION, "arms": arms, "model": details, "budget": vars(BUDGET),
              "source_snapshot": source_snapshot(root, db, corpus, portable=True),
              "source_snapshot_scheme": PORTABLE_INDEX_SCHEME,
              "implementation": {path.name: hash_bytes(path.read_bytes().replace(b"\r\n", b"\n")) for path in files}}
    if retrieval:
        command, fingerprints = retrieval
        config["hybrid"] = {"launcher_sha256": hash_bytes(json.dumps(command, ensure_ascii=True).encode()),
                            "corpus": fingerprints[0], "vectors": fingerprints[1], "models_manifest": fingerprints[2]}
    return model, config


def run_case(case, arm, model, transport, library):
    policy = RELEASE_AGENT if arm in RELEASE_VARIANTS else arm
    guided = policy == "agent_guided"
    if policy in REGISTERED_ARMS:
        workflow = registered_workflow(case, BUDGET.max_tools)
    else:
        workflow = fixed_workflow(case, policy != "rag") if policy in ("rag", "workflow", "agent_guided") else None
    hints = ()
    if arm in {"agent_case_memory", RELEASE_CASE_MEMORY} and case.cohort in {LEGACY, CONTROLLED}:
        protocol = "round02-legacy" if case.cohort == LEGACY else "p00-controlled-v1"
        hints = library.hints(case.cohort, protocol)
    tools = set(TOOLS) - {"search_code"} if arm in {"agent_no_code", RELEASE_NO_CODE} else None
    return run(case.question, model, transport, budget=BUDGET, required_sources=case.required_sources,
               cohort=case.cohort, docs_version=case.docs_version, verify_claims=True,
               case_hints=hints, tool_names=tools,
               workflow=workflow, guided=guided, complete_sources=policy in (GROUNDED_ARMS | {"agent_release", "agent_scoped"}),
               scoped_experiments=policy in (GROUNDED_ARMS | {"agent_scoped"}), grounded_diagnostics=policy in GROUNDED_ARMS,
               recover_docs=policy in {"agent_docs_recovery", "agent_bound_comparisons", RELEASE_AGENT},
               bind_explicit_runs=policy in {"agent_bound_comparisons", RELEASE_AGENT},
               bind_trace_docs=policy == RELEASE_AGENT,
               fixed_candidates=registered_candidates(case, BUDGET.max_tools)
               if policy == "workflow_registered_candidates" else None,
               constrain_declarations=policy == "workflow_registered_schema")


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
    basis = timing_basis(target.basis)
    identity = {"field": target.field}
    if target.basis is not None:
        identity["basis"] = basis
    for item in items:
        if (timing_basis(item.get("basis")) == basis
            and all(item[key] == getattr(target, key) for key in ("field", "cohort", "case", "warmup"))):
            value = rounded(Decimal(target.value), item["display"])
            unit = item["unit"] == target.unit
            denominator = (item["denominator_ms"] is None if target.denominator_ms is None else
                           bool(item["denominator_ms"]) and rounded(Decimal(target.denominator_ms), item["denominator_ms"]))
            return {**identity, "value": value, "unit": unit, "denominator": denominator}
    return {**identity, "value": False, "unit": False, "denominator": False}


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


def checked_trace_answer(result, targets):
    answer = result["answer"]
    traces = [row for row in answer["claims"] if row["claim"]["kind"] == "trace_summary"]
    if answer["status"] in {"answered", PARTIAL_ANSWER} and any(
        row.get("code") == PAIR_MARKERS[answer["status"]] for row in result["trace"]
    ):
        # The scorer has already replayed the paired answer against the saved receipts.
        observed = {(row["claim"]["run_id"], item["field"]) for row in traces for item in row["trace_metrics"]}
        return observed == {(target.run_id, target.field) for target in targets}
    if answer["status"] not in {"answered", PARTIAL_ANSWER} or len(traces) != 1:
        return False
    target_run = targets[0].run_id
    target_fields = tuple(target.field for target in targets)
    evidence = {row["id"]: {key: value for key, value in row.items() if key != "id"} for row in answer["references"]}
    verifier = VerifyClaims(evidence, result["trace"], trace_projection=(target_run, target_fields))
    try:
        proposal = ProposedAnswer.model_validate({"status": "answered", "claims": [traces[0]["claim"]]})
    except ValidationError:
        return False
    checked, issues = verifier.review(proposal)
    return (not issues and checked == traces and (answer["status"] == PARTIAL_ANSWER
            or render("answered", answer["claims"])["answer"] == answer["answer"]))


def checked_trace_pair_gaps(answer, targets):
    proof = answer.get("refusal_evidence") or {}
    if answer["status"] not in {PARTIAL_ANSWER, "insufficient_evidence"} or proof.get("code") != PAIR_MARKERS[answer["status"]]:
        return False
    observed = {row["run_id"]: row for row in proof.get("trace_gaps", ())}
    if observed.keys() != {row.run_id for row in targets}:
        return False
    for target in targets:
        row = observed[target.run_id]
        if hasattr(target, "error"):
            if row["code"] != target.error:
                return False
        elif (row.get("original_trace_sha256") != target.original_trace_sha256
              or set(row["missing_metrics"]) != set(target.missing_metrics)):
            return False
    return True


def checked_trace_timing_gap(answer, target):
    proof = answer.get("refusal_evidence") or {}
    expected = TRACE_TIMING_PARTIAL if answer["status"] == PARTIAL_ANSWER else TRACE_TIMING_UNAVAILABLE
    if proof.get("code") != expected:
        return False
    trace, timing = proof.get("trace_gap"), proof.get("timing_gap")
    if bool(trace) != bool(target.trace) or bool(timing) != bool(target.timing):
        return False
    docs = proof.get("documentation_gaps", ())
    if (len(docs) != len(target.documentation) or any(row["code"] != "source_version_missing" for row in docs)
            or {(row["fact"], row["version"]) for row in docs} != {(row.fact, row.version) for row in target.documentation}):
        return False
    if trace:
        wanted = target.trace.model_dump()
        if "error" in wanted:
            if (trace["run_id"], trace["code"]) != (wanted["run_id"], wanted["error"]):
                return False
        elif (trace["run_id"] != wanted["run_id"] or trace.get("original_trace_sha256") != wanted["original_trace_sha256"]
              or set(trace.get("missing_metrics", ())) != set(wanted["missing_metrics"])):
            return False
    if timing:
        wanted = target.timing
        if (timing["baseline_id"], timing["treatment_id"]) != (wanted.baseline_id, wanted.treatment_id):
            return False
        if wanted.error:
            return timing["code"] == wanted.error
        observed = {(row["basis"], row["percentile"]) for row in timing.get("missing_metrics", ())}
        if "requested_percentile" in timing:
            observed.add((timing["requested_basis"], timing["requested_percentile"]))
        return observed == {(row.basis, row.percentile) for row in wanted.metrics}
    return True


def score(label, result, *, evaluator_version=0):
    answer = result["answer"]
    metrics = replay(result, require_references=True)
    refs = {entry["source_id"] for entry in answer["references"]}
    required_answer = label.outcome in {"answered", PARTIAL_ANSWER}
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
    native = [{"round":target.round,"basis":target.basis,"percentile":target.percentile,"passed":any(
        claim["claim"].get("run_id") == target.run_id and item == target.model_dump(exclude={"run_id"})
        for claim in checked for item in claim.get("native_metrics", ())) } for target in label.native_timings]
    refusal = any(matches_refusal(target, result["trace"]) for target in label.refusal_receipts)
    gap_check = checked_trace_gap if label.outcome == PARTIAL_ANSWER else checked_trace_refusal
    trace_refusal = (gap_check(result, target.run_id, target.missing_metrics,
                                           original_trace_sha256=target.original_trace_sha256)
                     if (target := label.trace_refusal) is not None else None)
    trace_field_scope = checked_trace_answer(result, label.trace_numbers) if label.exact_trace_fields else None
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
    status_matches = label.outcome == answer["status"]
    strict_refusal = evaluator_version >= REFUSAL_TERMINAL_VERSION and label.outcome == "insufficient_evidence"
    refusal_failure = (metrics["outcome"]["stop_reason"] if strict_refusal and status_matches
                       and result["stop_reason"] != "insufficient_evidence" else None)
    outcome = status_matches and refusal_failure is None
    numeric_ok = all(item["value"] and item["unit"] and item["denominator"] for item in numbers)
    result = {"answer_status": answer["status"], "expected_status": label.outcome, "answer_or_refusal": outcome,
            "citation_identity": cited, "fact_ids": facts, "numeric_checks": numbers,
            "deterministic_gate": all((outcome, cited, facts, numeric_ok)), "doc_retrieval": ir,
            "failure_category": metrics["outcome"]["failure_category"], **metrics["metrics"]}
    if strict_refusal:
        result.update(refusal_status_match=status_matches, refusal_blocking_terminal=refusal_failure)
    if traces:
        result["trace_checks"] = traces
        result["deterministic_gate"] &= all(item["passed"] for item in traces)
    if native:
        result["native_timing_checks"] = native
        result["deterministic_gate"] &= all(row["passed"] for row in native)
    if label.exact_native_fields:
        measured = [row for claim in checked for row in claim.get("native_metrics", ())]
        exact = (len(measured) == len(native) and all(item["passed"] for item in native)
                 and all(claim["claim"]["kind"] == "native_timing" for claim in checked))
        result["native_timing_scope"] = exact
        result["deterministic_gate"] &= exact
    if trace_field_scope is not None:
        result["trace_field_scope"] = trace_field_scope
        result["deterministic_gate"] &= trace_field_scope
    if label.refusal_receipts:
        result["refusal_evidence"] = refusal
        result["deterministic_gate"] &= refusal
    if trace_refusal is not None:
        result["trace_refusal_evidence"] = trace_refusal
        result["deterministic_gate"] &= trace_refusal
    if label.trace_pair_gaps:
        paired_gaps = checked_trace_pair_gaps(answer, label.trace_pair_gaps)
        result["trace_pair_gaps"] = paired_gaps
        result["deterministic_gate"] &= paired_gaps
    if label.trace_timing_gap:
        compound = checked_trace_timing_gap(answer, label.trace_timing_gap)
        result["trace_timing_gap"] = compound
        result["deterministic_gate"] &= compound
    if label.attribution_gap:
        proof = answer.get("refusal_evidence") or {}
        expected_code = METRIC_PARTIAL if label.comparison_metric_gaps else ATTRIBUTION_GAP
        gap = proof.get("code") == expected_code and proof.get("topics") == sorted(label.attribution_gap)
        result["attribution_gap"] = gap
        result["deterministic_gate"] &= gap
    if label.comparison_metric_gaps:
        proof = answer.get("refusal_evidence") or {}
        proof_rows = proof["missing_metrics"] if proof.get("code") == METRIC_PARTIAL else ()
        observed = {(row["basis"], row["percentile"]) for row in proof_rows}
        expected = {(row.basis, row.percentile) for row in label.comparison_metric_gaps}
        gap = (proof.get("code") == METRIC_PARTIAL and observed == expected
               and proof.get("topics", []) == sorted(label.attribution_gap))
        result["comparison_metric_gaps"] = gap
        result["deterministic_gate"] &= gap
    if label.within_protocol_gaps:
        proof = answer.get("refusal_evidence") or {}
        expected = {(gap.cohort, gap.code, frozenset((row.basis, row.percentile) for row in gap.missing_metrics))
                    for gap in label.within_protocol_gaps}
        observed_rows = proof.get("unavailable", ())
        observed = {(row["cohort"], row["code"], frozenset((field["basis"], field["percentile"])
                     for field in row.get("missing_metrics", ()))) for row in observed_rows}
        expected_scope = Counter((row.cohort, row.case, row.warmup, timing_basis(row.basis), row.field) for row in label.numbers)
        measured_scope = Counter((row["cohort"], row["case"], row["warmup"], timing_basis(row.get("basis")), row["field"])
                                 for row in measurements)
        passed = (proof.get("code") == WITHIN_PROTOCOL_PARTIAL and len(observed_rows) == len(expected)
                  and observed == expected and measured_scope == expected_scope)
        result["within_protocol_gaps"] = passed
        result["deterministic_gate"] &= passed
    return result


def fraction(values):
    return {"passed": sum(values), "total": len(values)}


def summarize_resources(rows):
    latencies = sorted(row["duration_ms"] for row in rows)
    return {"latency_ms": {"p50": median(latencies), "p95_nearest_rank": latencies[math.ceil(len(latencies) * .95) - 1]},
            "totals": {key: sum(row[key] for row in rows) for key in ("tool_calls", "model_calls", "input_tokens", "output_tokens")}}


def summarize(rows):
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
            **summarize_resources(rows),
            "independent_review_count": 0}
    terminals = [row for row in rows if "refusal_status_match" in row]
    if terminals:
        result["expected_refusal_status_only"] = fraction([row["refusal_status_match"] for row in terminals])
        result["refusal_terminal_failures"] = dict(Counter(row["refusal_blocking_terminal"] for row in terminals
                                                          if row["refusal_blocking_terminal"] is not None))
    trace_checks = [item["passed"] for row in rows for item in row.get("trace_checks", ())]
    native_checks = [item["passed"] for row in rows for item in row.get("native_timing_checks", ())]
    refusals = [row["refusal_evidence"] for row in rows if "refusal_evidence" in row]
    trace_refusals = [row["trace_refusal_evidence"] for row in rows if "trace_refusal_evidence" in row]
    compound_gaps = [row["trace_timing_gap"] for row in rows if "trace_timing_gap" in row]
    attribution_gaps = [row["attribution_gap"] for row in rows if "attribution_gap" in row]
    comparison_gaps = [row["comparison_metric_gaps"] for row in rows if "comparison_metric_gaps" in row]
    trace_fields = [row["trace_field_scope"] for row in rows if "trace_field_scope" in row]
    if trace_checks:
        result["trace_values_and_units"] = fraction(trace_checks)
    if native_checks:
        result["native_timing_values_and_units"] = fraction(native_checks)
    if refusals:
        result["refusal_evidence"] = fraction(refusals)
    if trace_refusals:
        result["trace_refusal_evidence"] = fraction(trace_refusals)
    if compound_gaps:
        result["trace_timing_gaps"] = fraction(compound_gaps)
    if attribution_gaps:
        result["attribution_gaps"] = fraction(attribution_gaps)
    if comparison_gaps:
        result["comparison_metric_gaps"] = fraction(comparison_gaps)
    if trace_fields:
        result["trace_field_scope"] = fraction(trace_fields)
    partial = [row["deterministic_gate"] for row in rows if row["expected_status"] == PARTIAL_ANSWER]
    if partial:
        result["partial_answers"] = fraction(partial)
    return result


def evaluate(args, model, config, retrieval):
    from .audit_eval_numbers import audit, audit_native_timings, audit_trace_refusals, audit_traces
    from .evidence import EvidenceCatalog
    from .reviewer_preflight import audit_private, comparison_label_issues

    workspace_args = (args.root, args.db, args.corpus)
    byte_snapshot = source_snapshot(*workspace_args)
    if source_snapshot(*workspace_args, portable=True) != config["source_snapshot"]:
        raise ValueError("Evidence differs from the evaluation configuration")
    inputs = {path: path.read_bytes() for path in (args.questions, args.labels)}
    held_bundle = parse_bundle(inputs[args.questions], inputs[args.labels], args.split)
    split = held_bundle[0]
    config_bytes = (json.dumps(config, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if args.split == "holdout":
        from .release_preflight import MANIFEST, checked_file

        required = (args.manifest, args.rubric, args.dev_questions, args.dev_labels)
        if any(path is None for path in required):
            raise ValueError("A frozen manifest, rubric and both public development files are required for a holdout run")
        inputs.update({path: path.read_bytes() for path in required})
        freeze = json.loads(inputs[args.manifest])
        release = json.loads(MANIFEST.read_bytes())
        published = release["evaluation_config"]
        development = parse_bundle(inputs[args.dev_questions], inputs[args.dev_labels], "development")
        if isinstance(freeze, dict) and freeze.get("configuration_sha256") == published["sha256"]:
            # The commitment binds the published bytes, whose key order can differ from live serialization.
            config_bytes = checked_file(published)
            if json.loads(config_bytes) != config:
                raise FreezeError("The live model, evidence or evaluation settings differ from the frozen release configuration")
            if development[0] != release["development_bundle"] or inputs[args.rubric] != checked_file(release["rubric"]):
                raise FreezeError("The frozen release requires the published development bundle and rubric")
        expected = build_commitment(development, held_bundle, config_bytes, inputs[args.rubric])
        verify_commitment(inputs[args.manifest], expected)
    elif args.manifest:
        inputs[args.manifest] = args.manifest.read_bytes()
    cases = TypeAdapter(list[Case]).validate_json(inputs[args.questions])
    labels = {item.id: item for item in TypeAdapter(list[Label]).validate_json(inputs[args.labels])}
    catalog = EvidenceCatalog(args.root, args.db)
    if args.split == "holdout":
        if any(row["issues"] for row in audit_private(catalog,args.corpus,cases,labels)):
            raise FreezeError("Holdout labels failed evidence checks. Run the private reviewer preflight for case details.")
    else:
        discrepancies, _ = audit(catalog, labels.values())
        if discrepancies:
            raise ValueError("Numeric targets disagree with registered raw timing data. Audit the labels before running.")
        audit_traces(catalog, labels.values())
        audit_native_timings(catalog, labels.values())
        audit_trace_refusals(catalog, labels.values())
        if any(comparison_label_issues(catalog, case, labels[case.id], corpus=args.corpus) for case in cases):
            raise FreezeError("Development comparison labels failed scoped evidence checks.")
    arms = tuple(args.arms)
    if len(set(arms)) != len(arms):
        raise ValueError("Each arm may be selected once")
    identity = {"split": args.split, "bundle": split, "arms": list(arms), "configuration": config,
                "result_manifest_required": True}
    frozen = None
    if getattr(args, "replay_receipts", None):
        if args.split != "development" or not set(arms).issubset(REGISTERED_ARMS):
            raise ValueError("Frozen receipts are only supported for registered development arms")
        identity["receipt_replay"], frozen = load_receipts(args.replay_receipts, split, config)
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
            if cached is not None:
                result = cached["result"]
                if frozen is not None and tool_rows(result) != frozen[case.id]:
                    raise ValueError("Saved evaluation cell differs from the frozen receipt sequence")
            elif frozen is not None:
                transport = FrozenTransport(frozen[case.id])
                result = run_case(case, arm, model, transport, library)
                transport.verify(result)
            else:
                result = run_case(case, arm, model, transports[arm], library)
            metric = score(labels[case.id], result, evaluator_version=config.get("evaluator_version", 0))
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
    parser.add_argument("--replay-receipts", type=Path, help="Sealed public development run for fixed tool replay")
    parser.add_argument("--retrieval-models", type=Path)
    parser.add_argument("--arms", choices=LOCAL_ARMS, nargs="+",
                        help="Select comparison arms. Defaults depend on the evaluation split.")
    parser.add_argument("--split", choices=("development", "holdout"), default="development")
    args = parser.parse_args()
    if args.arms is None:
        args.arms = list(HOLDOUT_ARMS if args.split == "holdout" else BASE_ARMS)
    if args.write_config is None and not (args.questions and args.labels and args.output):
        parser.error("--questions, --labels and --output are required when running an evaluation")
    if args.replay_receipts and args.write_config:
        parser.error("--replay-receipts requires running a development evaluation")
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
