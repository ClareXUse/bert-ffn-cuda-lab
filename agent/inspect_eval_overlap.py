"""Flag evidence reuse and near-duplicate wording for private reviewer inspection."""

import argparse
import json
from pathlib import Path

from .assemble_development import write_json
from .eval_freeze import normalized_question, parse_bundle

MIN_LEXICAL_OVERLAP = .72


def grams(question):
    text = normalized_question(question)
    return {text[index:index + 4] for index in range(max(0, len(text) - 3))}


def inspect(dev_questions, dev_labels, held_questions, held_labels):
    dev_q, dev_l, held_q, held_l = (path.read_bytes()
                                    for path in (dev_questions, dev_labels, held_questions, held_labels))
    development, *_ = parse_bundle(dev_q, dev_l, "development")
    holdout, *_ = parse_bundle(held_q, held_l, "reviewer")
    dev = [(row["id"], grams(row["question"]), set(row["leakage_groups"])) for row in json.loads(dev_q)]
    held = [(row["id"], grams(row["question"]), set(row["leakage_groups"])) for row in json.loads(held_q)]
    sources = [{row["id"]: set(row.get("source_ids", ())) for row in json.loads(bundle)}
               for bundle in (dev_l, held_l)]
    flags = []
    for held_id, held_grams, held_groups in held:
        for dev_id, dev_grams, dev_groups in dev:
            union = held_grams | dev_grams
            similarity = len(held_grams & dev_grams) / len(union) if union else 0
            common_sources = len(sources[0][dev_id] & sources[1][held_id])
            shared_group = bool(held_groups & dev_groups)
            if similarity >= MIN_LEXICAL_OVERLAP or common_sources or shared_group or dev_id == held_id:
                flags.append({"private_case_id": held_id, "development_case_id": dev_id,
                              "same_id": dev_id == held_id, "shared_group": shared_group,
                              "shared_source_count": common_sources, "lexical_similarity": round(similarity, 4)})
    return {"development_cases": development["count"], "reviewer_cases": holdout["count"],
            "lexical_threshold": MIN_LEXICAL_OVERLAP, "flags": flags}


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
