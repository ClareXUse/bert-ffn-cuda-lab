"""Validate private evaluation inputs before freezing or generating any answers."""

import argparse
from contextlib import closing
from itertools import product
import json
from pathlib import Path
from sqlite3 import DatabaseError

from pydantic import TypeAdapter

from .assemble_development import write_json
from .audit_eval_numbers import audit, audit_native_timings, audit_trace_refusals, audit_traces
from .claim_verification import official_facts, timing_basis, trace_artifacts
from .corpus import passages
from .eval_freeze import Case, FreezeError, Label, build_commitment, hash_bytes, parse_bundle, write_commitment
from .evaluate_answers import matches_refusal
from .evidence import EvidenceCatalog, EvidenceError
from .inspect_eval_overlap import inspect_bytes
from .runtime_tools import dispatch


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
        if label.outcome != "insufficient_evidence" and set(case.required_sources) - {kind for kind,_ in known.values()}:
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
                      "blocked_pairs":result["overlap"]["blocked_pairs"]}))
    if not result["ready"]:
        parser.exit(2)


if __name__ == "__main__":
    main()
