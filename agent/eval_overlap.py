"""Derive split identities from the evidence contract rather than wording."""

import re
from collections import defaultdict

from .scoped_evidence import RUN_ID
from .evidence import NATIVE_PROTOCOLS


RUN_FAMILY = re.compile(r"([a-z0-9-]+)/[0-9]{3}-([a-z0-9-]+)-(?:eager|graph|profile|precision)-w[0-9]+-p[0-9]+")
RECEIPT_RUN_PARAMETERS = ("run_id", "baseline_id", "treatment_id", "evidence_id")


def run_keys(run_id):
    if not isinstance(run_id, str):
        return set()
    # A permitted evidence identifier can have an artifact suffix, for example /raw.csv.
    run = "/".join(run_id.casefold().split("/")[:2])
    if not RUN_ID.fullmatch(run):
        return set()
    keys = {("registered_run", run)}
    if match := RUN_FAMILY.fullmatch(run):
        keys.add(("experiment_family", *match.groups()))
        cohort, case = match.groups()
        if cohort in NATIVE_PROTOCOLS:
            storage = "profile" if "-profile-" in run else case.rsplit("-",1)[-1]
            keys.add(("native_publication_slice", cohort, storage))
    return keys


def document_fact_keys(fact, registered):
    return {("registered_document_fact", fact)} | {
        ("registered_document_section", proof["url"]) for proof in registered["proofs"]
    }


def evidence_keys(case, label, document_facts, document_sections):
    run_ids = {match[1] for match in RUN_ID.finditer(case.question.casefold())}
    run_ids.update(label.source_ids)
    run_ids.update(label.retrieval_ids)
    run_ids.update(target.run_id for target in label.trace_numbers)
    run_ids.update(target.run_id for target in label.native_timings)
    keys = {("experiment_family", target.cohort.casefold(), target.case.casefold()) for target in label.numbers}
    keys.update(("experiment_family", gap.cohort, target.case.casefold())
                for gap in label.within_protocol_gaps for target in label.numbers)
    for fact in label.facts:
        if fact in document_facts:
            keys.update(document_fact_keys(fact, document_facts[fact]))
    documents = set(label.source_ids) | set(label.retrieval_ids)
    keys.update(("registered_document_section", url) for url, chunks in document_sections.items()
                if documents.intersection(chunks))
    if gap := label.trace_refusal:
        run_ids.add(gap.run_id)
        keys.add(("original_trace_digest", gap.original_trace_sha256))
    for gap in label.trace_pair_gaps:
        run_ids.add(gap.run_id)
        if digest := getattr(gap, "original_trace_sha256", None):
            keys.add(("original_trace_digest", digest))
    if compound := label.trace_timing_gap:
        if gap := compound.trace:
            run_ids.add(gap.run_id)
            if digest := getattr(gap, "original_trace_sha256", None):
                keys.add(("original_trace_digest", digest))
        if gap := compound.timing:
            run_ids.update((gap.baseline_id, gap.treatment_id))
    for receipt in label.refusal_receipts:
        for parameter in RECEIPT_RUN_PARAMETERS:
            run_ids.update(receipt.arguments.get(parameter, ()))
        if receipt.tool == "list_runs":
            cohorts, shapes = (receipt.arguments.get(name, ()) for name in ("cohort", "shape"))
            keys.update(("experiment_family", cohort.casefold(), shape.casefold())
                        for cohort in cohorts for shape in shapes if isinstance(cohort, str) and isinstance(shape, str))
    for run in run_ids:
        keys.update(run_keys(run))
    return keys


def registered_coverage(runs, keyed_development, document_facts):
    """Count the registered sources remaining under the held-evidence split rule."""
    used = set().union(*keyed_development.values())
    families, native = set(), set()
    available_families, available_native = set(), set()
    groups = defaultdict(list)
    for run in runs:
        family = ("experiment_family", run["cohort"], run["case"])
        keys = run_keys(run["id"])
        publication = next((key for key in keys if key[0] == "native_publication_slice"), None)
        families.add(family)
        if publication:
            native.add(publication)
        if (keys | {family}) & used:
            continue
        available_families.add(family)
        if publication:
            available_native.add(publication)
        groups[publication or family].append(run)
    available_facts = {fact: registered for fact, registered in document_facts.items()
                       if not document_fact_keys(fact, registered) & used}
    available_runs = sum(len(group) for group in groups.values())
    return {
        "registered_runs": len(runs),
        "runs_outside_development": available_runs,
        "experiment_families": {"total": len(families), "used_in_development": len(families & used),
                                "blocked_by_split": len(families - available_families),
                                "outside_development": [list(key[1:]) for key in sorted(available_families)]},
        "documentation_facts": {"total": len(document_facts),
                                "used_in_development": sum(("registered_document_fact", fact) in used for fact in document_facts),
                                "blocked_by_split": len(document_facts) - len(available_facts),
                                "outside_development": sorted(available_facts),
                                "authoring_sources": [
                                    {"fact_id": fact, "version": registered["version"],
                                     "proofs": [{"id": proof["id"], "url": proof["url"]} for proof in registered["proofs"]]}
                                    for fact, registered in sorted(available_facts.items())
                                ]},
        "native_publication_slices": {"total": len(native), "used_in_development": len(native & used),
                                      "outside_development": [list(key[1:]) for key in sorted(available_native)]},
        "authoring_groups": [
            {"group_type": kind, "cohort": cohort, "scope": scope,
             "run_ids": sorted(run["id"] for run in group),
             "modes": sorted({run["mode"] for run in group})}
            for (kind, cohort, scope), group in sorted(groups.items())
        ],
    }
