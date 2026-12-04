"""Apply the strict refusal policy to sealed public results without new inference."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import assemble, write_json
from agent.archived_trace_audit import audit_archived_cells
from agent.audit_citation_replay import open_archive
from agent.comparison_refusals import CODE
from agent.eval_freeze import Case, Label, parse_bundle
from agent.evaluate_answers import REFUSAL_TERMINAL_VERSION, score, summarize
from agent.evaluation_results import FILE
from agent.release_preflight import MANIFEST, REPO


SOURCES = ("p52-evidence/public-comparison", "p53-evidence/p52-same-receipts", "p53-evidence/public-extension",
           "p54-evidence/development")
CURRENT = "p55-evidence/strict-development"


def read(path):
    return json.loads(path.read_bytes())


def rescore(work):
    recipe = read(MANIFEST)
    public = work / "public"
    if assemble([(REPO / q, REPO / l) for q, l in recipe["development_members"]], public) != recipe["development_bundle"]:
        raise ValueError("The published development inputs changed")
    all_cases = read(public / "questions.json")
    all_labels = read(public / "labels.json")
    reports = {}
    current = None
    for index, source in enumerate((*SOURCES, CURRENT)):
        archive = REPO / "agent" / source
        ids = {row["case_id"] for row in read(archive / FILE)["cells"]}
        q, l = work / f"{index}-questions.json", work / f"{index}-labels.json"
        write_json(q, [row for row in all_cases if row["id"] in ids])
        write_json(l, [row for row in all_labels if row["id"] in ids])
        raw_q, raw_l = q.read_bytes(), l.read_bytes()
        cases = TypeAdapter(list[Case]).validate_json(raw_q)
        labels = {row.id: row for row in TypeAdapter(list[Label]).validate_json(raw_l)}
        run_dir = work / f"archive-{index}"
        cells = open_archive(archive, run_dir)
        run_raw = (run_dir / "run.json").read_bytes()
        run = json.loads(run_raw)
        version = run["configuration"]["evaluator_version"]
        if (run["split"] != "development" or run["bundle"] != parse_bundle(raw_q, raw_l, "development")[0]
            or (version >= REFUSAL_TERMINAL_VERSION) != (source == CURRENT)):
            raise ValueError("Expected the recorded public scoring version and its exact labels")
        old, count = audit_archived_cells(run_dir, run, run_raw, (run_dir / "summary.json").read_bytes(), cases, labels)
        by_arm = {arm: [] for arm in run["arms"]}
        changed = []
        for case, arm in cells:
            cell = read(run_dir / f"{case}.{arm}.json")
            if source == CURRENT and (not cell["score"]["deterministic_gate"] or cell["score"]["model_calls"] != 0
                or cell["result"]["answer"]["refusal_evidence"]["code"] != CODE):
                raise ValueError("A current development refusal failed strict scoring or required generation")
            scored = score(labels[case], cell["result"], evaluator_version=REFUSAL_TERMINAL_VERSION)
            by_arm[arm].append(scored)
            if cell["score"]["deterministic_gate"] != scored["deterministic_gate"]:
                if scored["deterministic_gate"] or scored["refusal_blocking_terminal"] is None:
                    raise ValueError("A historical decision changed for an unrelated reason")
                changed.append({"case": case, "arm": arm, "terminal": scored["refusal_blocking_terminal"]})
        selected = ("deterministic_gate", "expected_refusal")
        new = {arm: summarize(rows) for arm, rows in by_arm.items()}
        if source == CURRENT:
            current = {"cases": len(cases), "verified_cells": count, "arms": {
                arm: {key: values[key] for key in selected} for arm, values in new.items()}}
            continue
        reports[source] = {"cells": count, "withdrawn_passes": changed,
                           "arms": {arm: {key: {"previous": old[arm][key], "strict": new[arm][key]} for key in selected}
                                    for arm in run["arms"]}}
    failures = Counter(row["terminal"] for group in reports.values() for row in group["withdrawn_passes"])
    return {"development_cells_replayed": sum(row["cells"] for row in reports.values()),
            "original_passes_withdrawn_by_terminal": dict(failures), "runs": reports, "current": current,
            "new_model_generations": 0, "independent_cases": 0, "human_ratings": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="refusal-rescore-") as temporary:
        result = rescore(Path(temporary))
    write_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("development_cells_replayed", "original_passes_withdrawn_by_terminal")}))


if __name__ == "__main__":
    main()
