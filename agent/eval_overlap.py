"""Derive split identities from the evidence contract rather than wording."""

import re

from .scoped_evidence import RUN_ID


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
    return keys


def evidence_keys(case, label, document_facts):
    run_ids = {match[1] for match in RUN_ID.finditer(case.question.casefold())}
    run_ids.update(label.source_ids)
    run_ids.update(target.run_id for target in label.trace_numbers)
    keys = {("experiment_family", target.cohort.casefold(), target.case.casefold()) for target in label.numbers}
    keys.update(("registered_document_fact", fact) for fact in label.facts if fact in document_facts)
    if gap := label.trace_refusal:
        run_ids.add(gap.run_id)
        keys.add(("original_trace_digest", gap.original_trace_sha256))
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
    families = {("experiment_family", run["cohort"], run["case"]) for run in runs}
    facts = {("registered_document_fact", fact) for fact in document_facts}
    return {
        "registered_runs": len(runs),
        "experiment_families": {"total": len(families), "used_in_development": len(families & used),
                                "outside_development": [list(key[1:]) for key in sorted(families - used)]},
        "documentation_facts": {"total": len(facts), "used_in_development": len(facts & used),
                                "outside_development": [key[1] for key in sorted(facts - used)]},
    }
