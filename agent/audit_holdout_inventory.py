"""Cross-check the run and documentation inventory against the freeze gate."""

import argparse
import json
from pathlib import Path

from .assemble_development import write_json
from .claim_verification import ProposedAnswer, VerifyClaims, official_facts
from .eval_freeze import Case, FreezeError, build_commitment, hash_bytes, parse_bundle
from .evaluation_snapshot import encode
from .evidence import EvidenceCatalog
from .registered_workflow import registered_candidates, registered_workflow
from .release_preflight import MANIFEST, checked_file, verify_snapshot
from .runtime_tools import dispatch
from .trace_documents import REQUESTS


def can_freeze(development, case_id, label, configuration, rubric):
    question = {"id": case_id, "question": f"Audit fixture {case_id} checks the registered split identity.",
                "leakage_groups": ["template:p75-inventory-fixture", "experiment:p75-inventory-fixture"]}
    label = {"id": case_id, "reviewer_checks": ["Exercise the split gate against an inventory entry."], **label}
    held = parse_bundle(json.dumps([question]).encode(), json.dumps([label]).encode(), "fixture")
    try:
        build_commitment(development, held, configuration, rubric)
    except FreezeError as exc:
        if "reuse a registered evidence identity" not in str(exc):
            raise
        return False
    return True


def audit_document_claims(catalog, corpus, available, facts):
    queries = {fact: query for _, fact, query in REQUESTS}
    receipts = {}
    for fact in sorted(available):
        registered = facts[fact]
        case = Case(id="p77-inventory-query", question=queries[fact], docs_version=registered["version"],
                    required_sources=["official_docs"], leakage_groups=["template:p77-audit", "document:p77-audit"])
        tool, arguments = next(registered_workflow(case, 8))
        if tool != "search_docs" or arguments.get("version") != registered["version"]:
            raise FreezeError(f"Registered workflow omitted the documentation version: {fact}")
        reply = dispatch(catalog, corpus, tool, arguments).model_dump(mode="json")
        labels = [f"E{i}" for i in range(1, len(reply["sources"]) + 1)]
        sources = dict(zip(labels, reply["sources"]))
        expected_ids = {proof["id"] for proof in registered["proofs"]}
        matching = [key for key, source in sources.items() if source["source_id"] in expected_ids]
        if not matching:
            raise FreezeError(f"Registered document fact is missing its proof in the tool results: {fact}")
        event = {"event": "tool", "name": "search_docs", "arguments": arguments, "result": reply,
                 "reference_ids": labels, "receipt": "T1"}
        claim = {"kind": "documentation", "fact": fact, "version": registered["version"], "citations": matching[:1]}
        proposal = ProposedAnswer(status="answered", claims=[claim])
        verifier = VerifyClaims(sources, [event], docs_version=registered["version"])
        verified, issues = verifier.review(proposal)
        if issues or len(verified) != 1 or verified[0]["text"] != registered["text"]:
            raise FreezeError(f"Registered document claim failed exact proof validation: {fact}")
        fixed = registered_candidates(case, 8)([event], verifier)
        if len(fixed) != 1 or fixed[0]["claim"]["fact"] != fact:
            raise FreezeError(f"Fixed workflow did not select the registered document fact: {fact}")
        digest = hash_bytes(encode(reply))
        index = labels.index(matching[0])
        reply["data"][index]["excerpt"] += " "
        _, rejected = VerifyClaims(sources, [event], docs_version=registered["version"]).review(proposal)
        if [issue["code"] for issue in rejected] != ["mechanism_evidence_missing"]:
            raise FreezeError(f"Changed document proof still verified for {fact}")
        unavailable = dispatch(catalog, corpus, tool, arguments | {"version": "2.6"})
        if not unavailable.error or unavailable.error.code != "source_version_missing":
            raise FreezeError(f"An unregistered documentation version was not rejected for {fact}")
        receipts[fact] = {"source_id": sources[matching[0]]["source_id"], "sha256": digest,
                          "changed_excerpt": rejected[0]["code"], "absent_version": unavailable.error.code}
    return receipts


def audit(root, prepared):
    development = parse_bundle((prepared / "development/questions.json").read_bytes(),
                               (prepared / "development/labels.json").read_bytes(), "development")
    preflight = json.loads((prepared / "preflight.json").read_bytes())
    manifest = json.loads(MANIFEST.read_bytes())
    configuration = (prepared / "evaluation-config.json").read_bytes()
    rubric = (prepared / "rubric.md").read_bytes()
    if preflight["development_bundle"] != development[0] or development[0] != manifest["development_bundle"]:
        raise FreezeError("Authoring inventory belongs to a different development bundle")
    if configuration != checked_file(manifest["evaluation_config"]) or rubric != checked_file(manifest["rubric"]):
        raise FreezeError("Authoring inventory requires the published evaluation configuration and rubric")
    evidence, database, corpus = verify_snapshot(root, json.loads(configuration))
    catalog = EvidenceCatalog(evidence, database)
    runs = catalog.list_runs()
    coverage = preflight["holdout_evidence_coverage"]
    listed = [run_id for group in coverage["authoring_groups"] for run_id in group["run_ids"]]
    frozen = set()
    for index, run in enumerate(runs):
        case_id = f"p75-inventory-fixture-{index:03}"
        label = {"outcome": "insufficient_evidence", "retrieval_ids": [run["files"]["metadata.json"]]}
        if can_freeze(development, case_id, label, configuration, rubric):
            frozen.add(run["id"])
    families = sorted({(run["cohort"], run["case"]) for run in runs if run["id"] in frozen})
    if (len(frozen) != len(listed) or frozen != set(listed) or len(frozen) != coverage["runs_outside_development"]
        or len(runs) != coverage["registered_runs"]
        or [list(family) for family in families] != coverage["experiment_families"]["outside_development"]):
        raise FreezeError("Available runs or families differ from the registered freeze gate")
    facts = official_facts()
    available_documents = set()
    for index, (fact, registered) in enumerate(facts.items()):
        label = {"outcome": "answered", "facts": [fact], "source_ids": [registered["proofs"][0]["id"]]}
        if can_freeze(development, f"p77-document-fixture-{index:03}", label, configuration, rubric):
            available_documents.add(fact)
    document_coverage = coverage["documentation_facts"]
    if (available_documents != set(document_coverage["outside_development"])
        or available_documents != {row["fact_id"] for row in document_coverage["authoring_sources"]}):
        raise FreezeError("Available document facts differ from the registered freeze gate")
    docs = audit_document_claims(catalog, corpus, available_documents, facts)
    verify_snapshot(root, json.loads(configuration))
    return {"development_cases": development[0]["count"], "registered_runs_checked": len(runs),
            "eligible_run_fixtures": len(frozen), "blocked_run_fixtures": len(runs) - len(frozen),
            "eligible_experiment_families": len(families), "authoring_groups": len(coverage["authoring_groups"]),
            "registered_document_facts_checked": len(facts), "eligible_document_facts": len(available_documents),
            "document_proof_receipts": docs,
            "real_independent_cases": 0, "new_gpu_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prepared", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    summary = audit(args.root, args.prepared)
    write_json(args.output, summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
