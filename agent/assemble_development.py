"""Assemble one public development bundle before freezing a separate holdout."""

import argparse
import json
from pathlib import Path

from .eval_freeze import FreezeError, hash_bytes, normalized_question, read_bundle


def assemble(members, output):
    entries = {"questions": {}, "labels": {}}
    provenance = []
    for questions, labels in members:
        summary, *_ = read_bundle(questions, labels, "development")
        for kind, path in (("questions", questions), ("labels", labels)):
            content = path.read_bytes()
            if hash_bytes(content) != summary[f"{kind}_sha256"]:
                raise FreezeError("A source member changed during the assembly")
            for row in json.loads(content):
                previous = entries[kind].setdefault(row["id"], row)
                if previous != row:
                    raise FreezeError(f"Conflicting development {kind} for case {row['id']}")
        provenance.append({"questions": questions.name, "labels": labels.name, **summary})
    normalized = {normalized_question(row["question"]) for row in entries["questions"].values()}
    if not normalized or len(normalized) != len(entries["questions"]):
        raise FreezeError("Development members contain duplicate questions under different case IDs")
    output.mkdir(parents=True, exist_ok=False)
    for kind, rows in entries.items():
        data = [rows[key] for key in sorted(rows)]
        write_json(output / f"{kind}.json", data)
    summary, *_ = read_bundle(output / "questions.json", output / "labels.json", "development")
    write_json(output / "assembly.json", {"members": provenance, **summary})
    return summary


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as target:
        json.dump(data, target, ensure_ascii=False, sort_keys=True, indent=2)
        target.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member", nargs=2, action="append", type=Path, required=True, metavar=("QUESTIONS", "LABELS"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = assemble(args.member, args.output)
    except (FreezeError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
