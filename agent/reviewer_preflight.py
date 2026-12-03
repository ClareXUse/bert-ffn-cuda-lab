"""Validate private evaluation inputs before freezing or generating any answers."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from sqlite3 import DatabaseError

from pydantic import TypeAdapter

from .assemble_development import write_json
from .audit_eval_numbers import audit, audit_native_timings, audit_trace_refusals, audit_traces
from .claim_verification import official_facts, timing_basis, trace_artifacts
from .comparison_attribution import partial_comparison
from .corpus import passages
from .eval_freeze import Case, FreezeError, Label, build_commitment, hash_bytes, parse_bundle, write_commitment
from .evaluate_answers import BUDGET, matches_refusal, score
from .evidence import EvidenceCatalog, EvidenceError
from .inspect_eval_overlap import inspect_bytes
from .runtime import run
from .runtime_tools import dispatch
from .scoped_evidence import named_timing_cohort
from .trace_requests import PARTIAL_ANSWER, trace_pair
from .trace_timing import trace_timing
from .within_protocol_comparison import within_protocol_comparison


COMPARISON_TOOLS = {"list_runs", "compare_runs"}
COMPOUND_TOOLS = COMPARISON_TOOLS | {"summarize_trace", "search_docs"}


@dataclass(frozen=True)
class ComparisonTransport:
    catalog: EvidenceCatalog
    corpus: Path | None = None

    def invoke(self, name, arguments, timeout):
        return dispatch(self.catalog, self.corpus, name, arguments)


def comparison_label_issues(catalog, case, label, *, corpus=None):
    """Reproduce a declared or detected partial comparison before holding out its label."""
    named = named_timing_cohort(case.question)
    cohort = case.cohort or named
    protocol = within_protocol_comparison(case.question, cohort, set(case.required_sources),
                                          BUDGET.max_tools, COMPARISON_TOOLS)
    if label.within_protocol_gaps or (protocol and protocol.allow_partial):
        if not protocol or not protocol.allow_partial:
            return {"within_protocol_gap_request_unrecognized"}
        result = run(case.question, None, ComparisonTransport(catalog, corpus), budget=BUDGET,
                     required_sources=case.required_sources, cohort=case.cohort, docs_version=case.docs_version,
                     verify_claims=True, tool_names=COMPARISON_TOOLS, grounded_diagnostics=True)
        if (result["stop_reason"] != label.outcome or (result["stop_reason"] == PARTIAL_ANSWER) != bool(label.within_protocol_gaps)
            or not score(label, result)["deterministic_gate"]):
            return {"within_protocol_evidence_mismatch"}
        return set()
    if trace_pair(case.question, cohort, case.required_sources, BUDGET.max_tools, COMPOUND_TOOLS):
        result = run(case.question, None, ComparisonTransport(catalog, corpus), budget=BUDGET,
                     required_sources=case.required_sources, cohort=case.cohort, verify_claims=True,
                     tool_names={"summarize_trace"}, grounded_diagnostics=True)
        has_claims = bool(result["answer"]["claims"])
        has_gaps = bool(result["answer"].get("refusal_evidence"))
        if (result["stop_reason"] != label.outcome or (has_claims and not label.exact_trace_fields)
                or bool(label.trace_pair_gaps) != has_gaps or not (has_claims or has_gaps)
                or not score(label, result)["deterministic_gate"]):
            return {"trace_pair_evidence_mismatch"}
        return set()
    if label.trace_pair_gaps or (label.exact_trace_fields and len({row.run_id for row in label.trace_numbers}) > 1):
        return {"trace_pair_request_unrecognized"}
    route = trace_timing(case.question, cohort, case.required_sources, BUDGET.max_tools, COMPOUND_TOOLS,
                         docs_version=case.docs_version)
    if route:
        if route.documentation and corpus is None:
            return {"trace_timing_document_corpus_missing"}
        return trace_timing_label_issues(catalog, case, label, corpus=corpus, exact=bool(route.documentation))
    if label.trace_timing_gap:
        return {"trace_timing_request_unrecognized"}
    declared = bool(label.comparison_metric_gaps or label.attribution_gap)
    if not partial_comparison(case.question, cohort, set(case.required_sources), BUDGET.max_tools, COMPARISON_TOOLS):
        return {"comparison_request_unrecognized"} if declared else set()

    result = run(case.question, None, ComparisonTransport(catalog), budget=BUDGET,
                 required_sources=case.required_sources, cohort=case.cohort, docs_version=case.docs_version,
                 verify_claims=True, tool_names=COMPARISON_TOOLS, scoped_experiments=True, bind_explicit_runs=True)
    if result["stop_reason"] != PARTIAL_ANSWER:
        if declared or label.outcome == "answered":
            return {"comparison_partial_unreproduced"}
        return set()
    if label.outcome != PARTIAL_ANSWER or not declared:
        return {"comparison_outcome_mismatch"}

    checked = score(label, result)
    answer = result["answer"]
    proof = answer["refusal_evidence"]
    issues = set()
    if not checked["citation_identity"]:
        issues.add("comparison_citation_scope_mismatch")
    if not checked["fact_ids"]:
        issues.add("comparison_fact_scope_mismatch")
    if not all(row["value"] and row["unit"] and row["denominator"] for row in checked["numeric_checks"]):
        issues.add("comparison_value_mismatch")
    labeled = {(row.cohort, row.case, row.warmup, timing_basis(row.basis), row.field) for row in label.numbers}
    observed = {(row["cohort"], row["case"], row["warmup"], timing_basis(row.get("basis")), row["field"])
                for claim in answer["claims"] for row in claim["measurements"]}
    if labeled != observed or len(labeled) != len(label.numbers):
        issues.add("comparison_numeric_scope_mismatch")
    wanted_gaps = {(row.basis, row.percentile) for row in label.comparison_metric_gaps}
    saved_gaps = {(row["basis"], row["percentile"]) for row in proof.get("missing_metrics", ())}
    if wanted_gaps != saved_gaps:
        issues.add("comparison_metric_gap_mismatch")
    if sorted(label.attribution_gap) != proof.get("topics", []):
        issues.add("comparison_attribution_mismatch")
    return issues


def trace_timing_label_issues(catalog, case, label, *, corpus=None, exact=False):
    result = run(case.question, None, ComparisonTransport(catalog, corpus), budget=BUDGET,
                 required_sources=case.required_sources, cohort=case.cohort, docs_version=case.docs_version,
                 verify_claims=True, tool_names=COMPOUND_TOOLS, bind_explicit_runs=True)
    if not exact and result["stop_reason"] != PARTIAL_ANSWER and not label.trace_timing_gap:
        return set()
    if result["stop_reason"] != label.outcome or (label.outcome == PARTIAL_ANSWER and not label.trace_timing_gap):
        return {"trace_timing_outcome_mismatch"}
    issues = set()
    if not score(label, result)["deterministic_gate"]:
        issues.add("trace_timing_evidence_mismatch")
    claims = result["answer"]["claims"]
    timing = {(row["cohort"], row["case"], row["warmup"], timing_basis(row.get("basis")), row["field"])
              for claim in claims for row in claim.get("measurements", ())}
    trace = {(claim["claim"]["run_id"], row["field"]) for claim in claims for row in claim.get("trace_metrics", ())}
    if timing != {(row.cohort, row.case, row.warmup, timing_basis(row.basis), row.field) for row in label.numbers}:
        issues.add("trace_timing_numeric_scope_mismatch")
    if trace != {(row.run_id, row.field) for row in label.trace_numbers}:
        issues.add("trace_timing_trace_scope_mismatch")
    facts = {claim["claim"]["fact"] for claim in claims if claim["claim"]["kind"] == "documentation"}
    if facts != set(label.facts):
        issues.add("trace_timing_document_scope_mismatch")
    return issues


def source_registry(catalog, corpus, wanted):
    sources = {row["id"]:(row["source"]["kind"],row["source"]["version"])
               for row in passages(corpus) if row["id"] in wanted}
    with closing(catalog._db()) as db:
        for source_id, raw in db.execute("SELECT id,payload FROM code_chunks ORDER BY id"):
            if source_id in wanted:
                code = json.loads(raw)
                if code["id"] == source_id and hash_bytes(code["context"].encode()) == code["content_sha256"]:
                    sources[source_id] = ("code",code["commit"])
    for source_id in sorted(wanted-sources.keys()):
        try:
            catalog._read(source_id)
        except EvidenceError:
            continue
        sources[source_id] = ("experiment",source_id.split("/",1)[0])
    return sources


def refusal_witness(catalog, corpus, case, target):
    names = tuple(target.arguments)
    for values in product(*(target.arguments[key] for key in names)):
        arguments = dict(zip(names,values))
        if target.tool == "search_docs":
            arguments.setdefault("query",case.question[:500])
            if case.docs_version and case.docs_version != arguments.setdefault("version",case.docs_version):
                continue
        if case.cohort:
            if target.tool == "list_runs" and arguments.setdefault("cohort",case.cohort) != case.cohort:
                continue
            run_ids = [arguments[key] for key in ("run_id","baseline_id","treatment_id") if key in arguments]
            if any(not str(run_id).startswith(case.cohort+"/") for run_id in run_ids):
                continue
        if target.modes:
            arguments.setdefault("limit",18)
        result = dispatch(catalog,corpus,target.tool,arguments).model_dump(mode="json")
        event = {"event":"tool","name":target.tool,"arguments":arguments,"result":result}
        if matches_refusal(target,[event]):
            return True
    return False


def audit_private(catalog, corpus, cases, labels):
    wanted = {source for label in labels.values() for source in label.source_ids + label.retrieval_ids}
    sources = source_registry(catalog,corpus,wanted)
    facts = official_facts()
    results = []
    for case in cases:
        label = labels[case.id]
        issues = set()
        known = {source:sources[source] for source in label.source_ids if source in sources}
        if len(known) != len(set(label.source_ids)) or any(source not in sources for source in label.retrieval_ids):
            issues.add("unavailable_reference")
        known_kinds = {kind for kind, _ in known.values()}
        if gap := label.trace_timing_gap:
            if gap.documentation:
                known_kinds.add("official_docs")
            if gap.trace and gap.timing:
                known_kinds.add("experiment")
        if label.outcome != "insufficient_evidence" and set(case.required_sources) - known_kinds:
            issues.add("required_source_not_labeled")
        if any((kind == "official_docs" and case.docs_version and version != case.docs_version)
               or (kind == "experiment" and case.cohort and version != case.cohort) for kind,version in known.values()):
            issues.add("reference_scope_mismatch")
        if case.cohort and any(target.cohort != case.cohort for target in label.numbers):
            issues.add("reference_scope_mismatch")
        for fact in label.facts:
            if fact in facts:
                if not set(known) & {proof["id"] for proof in facts[fact]["proofs"]}:
                    issues.add("fact_proof_not_labeled")
            elif fact not in {"legacy_sequence","controlled_sequence"}:
                issues.add("unknown_fact")
        required = {f"{row.run_id}/{file}" for row in label.native_timings
                    for file in ("metadata.json","raw.csv","summary.csv")}
        required.update(f"{row.run_id}/{file}" for row in label.trace_numbers for file in trace_artifacts(row.run_id))
        if required - known.keys():
            issues.add("numeric_proof_not_labeled")
        try:
            changes, conditions = audit(catalog,[label.model_copy(deep=True)])
            if changes:
                issues.add("comparison_value_mismatch")
            for target in label.numbers:
                comparison = next(row for row in conditions if (row["cohort"],row["case"],row["warmup"],timing_basis(row.get("basis")))
                                  == (target.cohort,target.case,target.warmup,timing_basis(target.basis)))
                modes = ("eager","graph") if target.field.startswith("relative_") else (
                    "eager" if target.field.startswith("baseline_") else "graph",)
                refs = {row["source_id"] for mode in modes for row in comparison["inputs"][mode]}
                if refs - known.keys():
                    issues.add("numeric_proof_not_labeled")
        except (EvidenceError, ValueError, KeyError):
            issues.add("comparison_condition_unavailable")
        for check, reason in ((audit_native_timings,"native_timing_mismatch"), (audit_traces,"trace_value_mismatch"),
                              (audit_trace_refusals,"trace_gap_unverified")):
            try:
                check(catalog,[label])
            except (EvidenceError, ValueError, KeyError):
                issues.add(reason)
        if label.refusal_receipts and not any(refusal_witness(catalog,corpus,case,target) for target in label.refusal_receipts):
            issues.add("refusal_receipt_unreproduced")
        issues.update(comparison_label_issues(catalog, case, label, corpus=corpus))
        results.append({"case_id":case.id,"issues":sorted(issues)})
    return results


def preflight(root, prepared, questions, labels, report, *, freeze=None):
    from .release_preflight import MANIFEST, checked_file, verify_snapshot

    inputs = [prepared/"development/questions.json",prepared/"development/labels.json",questions,labels,
              prepared/"evaluation-config.json",prepared/"rubric.md"]
    outputs = [report] if freeze is None else [report,freeze]
    if len({path.resolve() for path in outputs}) != len(outputs) or set(path.resolve() for path in inputs) & {
        path.resolve() for path in outputs} or any(path.exists() for path in outputs):
        raise FreezeError("Select unused private report and commitment paths")
    dev_q, dev_l, held_q, held_l, config, rubric = (path.read_bytes() for path in inputs)
    manifest = json.loads(MANIFEST.read_bytes())
    public = parse_bundle(dev_q,dev_l,"development")
    private = parse_bundle(held_q,held_l,"holdout")
    if (public[0] != manifest["development_bundle"] or config != checked_file(manifest["evaluation_config"])
        or rubric != checked_file(manifest["rubric"])):
        raise FreezeError("Reviewer preflight requires the published development bundle, config and rubric")
    evidence, database, corpus = verify_snapshot(root,json.loads(config))
    overlap = inspect_bytes(dev_q,dev_l,held_q,held_l)
    cases = TypeAdapter(list[Case]).validate_json(held_q)
    gold = {row.id:row for row in TypeAdapter(list[Label]).validate_json(held_l)}
    checks = audit_private(EvidenceCatalog(evidence,database),corpus,cases,gold)
    blocked_cases = sum(bool(row["issues"]) for row in checks)
    ready = not blocked_cases and not overlap["blocked_pairs"]
    if any(path.read_bytes() != raw for path,raw in zip(inputs,(dev_q, dev_l, held_q, held_l, config, rubric))):
        raise FreezeError("An evaluation input changed during review")
    verify_snapshot(root,json.loads(config))
    output = {"ready":ready,"holdout_cases":len(cases),"blocked_cases":blocked_cases,
              "expected_outcomes":dict(Counter(label.outcome for label in gold.values())),
              "overlap":overlap,"case_checks":checks}
    payload = build_commitment(public,private,config,rubric) if ready and freeze else None
    write_json(report,output)
    if payload:
        write_commitment(freeze,payload)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","prepared","questions","labels","report"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--freeze",type=Path,help="Optional commitment written only after successful validation")
    args = parser.parse_args()
    try:
        result = preflight(args.root,args.prepared,args.questions,args.labels,args.report,freeze=args.freeze)
    except FreezeError as exc:
        parser.exit(2,f"{exc}\n")
    except (DatabaseError,EvidenceError,OSError,ValueError):
        parser.exit(2,"Reviewer preflight could not verify the supplied files or rebuilt evidence\n")
    print(json.dumps({"ready":result["ready"],"case_count":result["holdout_cases"],"blocked_cases":result["blocked_cases"],
                      "expected_outcomes":result["expected_outcomes"],
                      "blocked_pairs":result["overlap"]["blocked_pairs"]}))
    if not result["ready"]:
        parser.exit(2)


if __name__ == "__main__":
    main()
