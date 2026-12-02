"""Project saved development cells for publication and optionally rescore audited labels."""

import argparse
import json
from pathlib import Path

from pydantic import TypeAdapter

from .eval_freeze import Label, hash_bytes
from .evaluate_answers import dump, score, summarize
from .observability import replay


def publish(run, labels_path, output):
    identity = json.loads((run / "run.json").read_bytes())
    if identity["split"] != "development":
        raise ValueError("Holdout data remains with the independent evaluator")
    corrected = labels_path.read_bytes()
    labels = {item.id: item for item in TypeAdapter(list[Label]).validate_json(corrected)}
    if len(labels) != identity["bundle"]["count"]:
        raise ValueError("Scoring labels do not match the run size")
    original = json.loads((run / "summary.json").read_bytes())
    collected = {arm: [] for arm in identity["arms"]}
    cells = []
    for case_id, label in labels.items():
        for arm in identity["arms"]:
            raw = (run / f"{case_id}.{arm}.json").read_bytes()
            entry = json.loads(raw)
            if entry["case_id"] != case_id or entry["arm"] != arm:
                raise ValueError("A cell does not belong to its recorded arm and case")
            result = entry["result"]
            metric = score(label, result)
            collected[arm].append(metric)
            receipts = [{"receipt": event.get("receipt"), "comparison": event["result"]["data"],
                         "sources": event["result"]["sources"]}
                        for event in result["trace"] if event["event"] == "tool" and event["name"] == "compare_runs"
                        and event["result"]["status"] == "ok"]
            cell = {"case_id": case_id, "arm": arm, "raw_sha256": hash_bytes(raw), "score": metric,
                    "answer": result["answer"], "replay": replay(result), "numeric_receipts": receipts}
            if metric != entry["score"]:
                cell["initial_score"] = entry["score"]
            cells.append(cell)
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "configuration.json", identity)
    dump(output / "summary.json", {"split": "development", "scoring_label_sha256": hash_bytes(corrected),
                                    "initial_summary": original["arms"],
                                    "rescored": {arm: summarize(rows) for arm, rows in collected.items()}})
    with (output / "cells.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for row in cells:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "labels", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    publish(args.run, args.labels, args.output)


if __name__ == "__main__":
    main()
