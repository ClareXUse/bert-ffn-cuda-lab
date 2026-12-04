"""Recompute the fixed-workflow synthesis comparison from sealed public runs."""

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
from agent.eval_freeze import Case, Label, parse_bundle
from agent.evaluation_results import FILE
from agent.frozen_receipts import load_receipts, tool_rows
from agent.release_preflight import MANIFEST, REPO


RAW = "workflow_registered"
CHECKED = "workflow_registered_candidates"


def read(path):
    return json.loads(path.read_bytes())


def materialize(work, public, selected, name):
    raw = []
    for kind in ("questions", "labels"):
        path = work / f"{name}-{kind}.json"
        write_json(path, [row for row in read(public / f"{kind}.json") if row["id"] in selected])
        raw.append(path.read_bytes())
    bundle = parse_bundle(*raw, "development")[0]
    return bundle, TypeAdapter(list[Case]).validate_json(raw[0]), {
        item.id: item for item in TypeAdapter(list[Label]).validate_json(raw[1])}


def audit_run(archive, directory, data):
    bundle, cases, labels = data
    cells = open_archive(archive, directory)
    run = (directory / "run.json").read_bytes()
    index = json.loads(run)
    if index["split"] != "development" or index["bundle"] != bundle:
        raise ValueError("Recorded comparison does not match the selected public cases")
    summary, count = audit_archived_cells(directory, index, run, (directory / "summary.json").read_bytes(), cases, labels)
    rows = {key: read(directory / f"{key[0]}.{key[1]}.json") for key in cells}
    return index, summary, count, rows


def compare(left, right, case_ids):
    if any(tool_rows(left[case]["result"]) != tool_rows(right[case]["result"]) for case in case_ids):
        raise ValueError("The two synthesis modes did not consume identical tool results")
    outcomes = {(True, True): "both_pass", (True, False): "only_freeform", (False, True): "only_checked",
                (False, False): "neither_pass"}
    paired = {outcome: [] for outcome in outcomes.values()}
    failures = {RAW: Counter(), CHECKED: Counter()}
    selections = 0
    for case in sorted(case_ids):
        l, r = left[case], right[case]
        paired[outcomes[l["score"]["deterministic_gate"], r["score"]["deterministic_gate"]]].append(case)
        for arm, row in ((RAW, l), (CHECKED, r)):
            if not row["score"]["deterministic_gate"]:
                failures[arm][row["result"]["stop_reason"]] += 1
        selections += any(item.get("code") == "fixed_candidate_selection" for item in r["result"]["trace"])
    return {"cases": len(case_ids), "receipts_per_mode": sum(len(tool_rows(row["result"])) for row in left.values()),
            "paired": paired, "failure_reasons": failures, "successful_candidate_selections": selections}


def replay(work, archive):
    manifest = read(MANIFEST)
    public = work / "public"
    if assemble([(REPO / q, REPO / l) for q, l in manifest["development_members"]], public) != manifest["development_bundle"]:
        raise ValueError("The published development bundle changed")
    original = {row["case_id"] for row in read(REPO / "agent/p25-evidence/study" / FILE)["cells"]}
    latest = {row["id"] for row in read(public / "questions.json")}
    p52 = REPO / "agent/p52-evidence/public-comparison"
    focused = {row["case_id"] for row in read(p52 / FILE)["cells"]}
    extension = {row["case_id"] for row in read(archive / "public-extension" / FILE)["cells"]}
    if len(extension) != 40 or extension & original or len(focused) != 3 or not (focused | extension) <= latest:
        raise ValueError("Expected the forty archived extension cases and the three P52 comparison cases")
    targeted = materialize(work, public, focused, "targeted")
    extended = materialize(work, public, extension, "extended")
    prior, prior_scores, _, p52_rows = audit_run(p52, work / "prior", targeted)
    replayed, targeted_scores, n_targeted, targeted_rows = audit_run(
        archive / "p52-same-receipts", work / "targeted", targeted)
    extension_run, extended_scores, n_extended, extended_rows = audit_run(
        archive / "public-extension", work / "extended", extended)
    projects = tuple(row["configuration"] for row in (prior, replayed, extension_run))
    for key in ("model", "budget", "source_snapshot"):
        if any(project[key] != projects[0][key] for project in projects[1:]):
            raise ValueError(f"Comparison runs have different {key}")
    reference, _ = load_receipts(work / "prior", targeted[0], replayed["configuration"])
    if replayed.get("receipt_replay") != reference or replayed["arms"] != [CHECKED] or extension_run["arms"] != [RAW, CHECKED]:
        raise ValueError("Recorded comparison used unexpected synthesis modes or receipts")
    restricted = compare({case: p52_rows[case, RAW] for case in focused},
                         {case: targeted_rows[case, CHECKED] for case in focused}, focused)
    wider = compare({case: extended_rows[case, RAW] for case in extension},
                    {case: extended_rows[case, CHECKED] for case in extension}, extension)
    return {"split": "development", "targeted": restricted | {"new_cells": n_targeted,
                "arm_metrics": {RAW: prior_scores[RAW], CHECKED: targeted_scores[CHECKED]}},
            "extension": wider | {"new_cells": n_extended, "arm_metrics": extended_scores},
            "overlapping_public_cases": len(extension & focused), "independent_cases": 0, "independent_ratings": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="workflow-synthesis-") as directory:
        result = replay(Path(directory), args.archive)
    write_json(args.output, result)
    print(json.dumps({name: {outcome: len(cases) for outcome, cases in result[name]["paired"].items()}
                      for name in ("targeted", "extension")}))


if __name__ == "__main__":
    main()
