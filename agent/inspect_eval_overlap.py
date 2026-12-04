"""Flag evidence reuse and near-duplicate wording for private reviewer inspection."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

from .assemble_development import write_json
from .eval_freeze import normalized_question, parse_bundle

MIN_LEXICAL_OVERLAP = .72


def grams(text):
    return {text[index:index + 4] for index in range(max(0, len(text) - 3))}


def evidence_coverage(keyed):
    counts = defaultdict(Counter)
    cases_by_kind = Counter()
    for keys in keyed.values():
        for key in keys:
            counts[key[0]][key] += 1
        cases_by_kind.update({key[0] for key in keys})
    return {"cases_with_registered_evidence": sum(bool(keys) for keys in keyed.values()),
            "cases_without_registered_evidence": sum(not keys for keys in keyed.values()),
            "by_kind": {kind: {"cases": cases_by_kind[kind], "distinct_keys": len(tallies),
                               "largest_cases_per_key": max(tallies.values())}
                        for kind, tallies in sorted(counts.items())}}


@dataclass(frozen=True)
class ReviewCase:
    id: str
    text: str
    groups: set[str]
    sources: set[str]
    evidence: set[tuple[str, ...]]
    character_grams: set[str]


def review_cases(questions, labels, keyed):
    sources = {row["id"]: set(row.get("source_ids", ())) | set(row.get("retrieval_ids", ()))
               for row in json.loads(labels)}
    cases = []
    for row in json.loads(questions):
        case_id = row["id"]
        text = normalized_question(row["question"])
        cases.append(ReviewCase(case_id, text, set(row["leakage_groups"]), sources[case_id], keyed[case_id], grams(text)))
    return cases


def pair_overlap(left, right):
    union = left.character_grams | right.character_grams
    similarity = len(left.character_grams & right.character_grams) / len(union) if union else 0
    return similarity, len(left.sources & right.sources), bool(left.groups & right.groups), sorted({
        key[0] for key in left.evidence & right.evidence
    })


def inspect(dev_questions, dev_labels, held_questions, held_labels):
    return inspect_bytes(*(path.read_bytes() for path in (dev_questions, dev_labels, held_questions, held_labels)))


def inspect_bytes(dev_q, dev_l, held_q, held_l):
    development, _, _, _, dev_evidence = parse_bundle(dev_q, dev_l, "development")
    holdout, _, _, _, held_evidence = parse_bundle(held_q, held_l, "reviewer")
    dev = review_cases(dev_q, dev_l, dev_evidence)
    held = review_cases(held_q, held_l, held_evidence)
    flags = []
    for held_case in held:
        for dev_case in dev:
            similarity, common_sources, shared_group, hard_checks = pair_overlap(dev_case, held_case)
            same_id = dev_case.id == held_case.id
            blockers = [kind for kind, related in (("case_id", same_id), ("declared_group", shared_group),
                        ("normalized_question", held_case.text == dev_case.text)) if related]
            blockers.extend(hard_checks)
            if similarity >= MIN_LEXICAL_OVERLAP or common_sources or blockers:
                flags.append({"private_case_id": held_case.id, "development_case_id": dev_case.id,
                              "same_id": same_id, "shared_group": shared_group,
                              "shared_source_count": common_sources, "lexical_similarity": round(similarity, 4),
                              "freeze_blockers": blockers})
    held_flags = []
    for left, right in combinations(sorted(held, key=lambda case: case.id), 2):
        similarity, common_sources, shared_group, shared_evidence = pair_overlap(left, right)
        if similarity >= MIN_LEXICAL_OVERLAP or common_sources or shared_group or shared_evidence:
            held_flags.append({"private_case_ids": [left.id, right.id], "shared_group": shared_group,
                               "shared_source_count": common_sources, "lexical_similarity": round(similarity, 4),
                               "shared_registered_evidence": shared_evidence})
    return {"development_cases": development["count"], "reviewer_cases": holdout["count"],
            "lexical_threshold": MIN_LEXICAL_OVERLAP,
            "blocked_pairs": sum(bool(row["freeze_blockers"]) for row in flags), "flags": flags,
            "within_holdout": {"flags": held_flags, "registered_evidence_coverage": evidence_coverage(held_evidence)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev-questions", "dev-labels", "reviewer-questions", "reviewer-labels", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.dev_questions, args.dev_labels, args.reviewer_questions, args.reviewer_labels)
    write_json(args.output, report)
    print(f"Saved {len(report['flags'])} pairs for private reviewer inspection.")


if __name__ == "__main__":
    main()
