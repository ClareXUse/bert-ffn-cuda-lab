"""Recompute the sealed release-agent ablation on public development questions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import assemble, write_json
from agent.audit_citation_replay import open_archive
from agent.claim_verification import CONTROLLED, LEGACY
from agent.eval_freeze import Case, Label, parse_bundle
from agent.evaluate_answers import RELEASE_AGENT, RELEASE_CASE_MEMORY, RELEASE_NO_CODE, RELEASE_RETRIEVAL, RELEASE_VARIANTS
from agent.release_evaluation import audit_cells
from agent.release_preflight import MANIFEST, REPO, checked_file


def audit(source, temporary):
    manifest = json.loads(MANIFEST.read_bytes())
    development = temporary / "development"
    if assemble([(REPO / q, REPO / l) for q, l in manifest["development_members"]], development) != manifest["development_bundle"]:
        raise ValueError("The official development bundle differs from the release manifest")
    path = temporary / "study"
    cells = open_archive(source, path)
    raw_identity = (path / "run.json").read_bytes()
    identity = json.loads(raw_identity)
    config = identity["configuration"]
    archive_index = json.loads(Path(__file__).with_name("artifact-manifest.json").read_bytes())
    release_entry = next(row for row in archive_index["files"]
                         if row["path"] == "agent/p79-evidence/evaluation-config.json")
    release = json.loads(checked_file(release_entry))
    arms = [RELEASE_AGENT, *RELEASE_VARIANTS]
    if (identity["split"] != "development" or identity["arms"] != arms or config["arms"] != arms
        or {key: value for key, value in config.items() if key not in {"arms", "hybrid"}}
        != {key: value for key, value in release.items() if key != "arms"}):
        raise ValueError("The trial does not use the archived model, evidence, budget and implementation")
    questions, labels_raw = ((source / f"{kind}.json").read_bytes() for kind in ("questions", "labels"))
    if parse_bundle(questions, labels_raw, "development")[0] != identity["bundle"]:
        raise ValueError("Input subset differs from the sealed run")
    for kind, raw in (("questions", questions), ("labels", labels_raw)):
        registered = {row["id"]: row for row in json.loads((development / f"{kind}.json").read_bytes())}
        if any(registered.get(row["id"]) != row for row in json.loads(raw)):
            raise ValueError("A question or label differs from its public development entry")
    cases = TypeAdapter(list[Case]).validate_json(questions)
    labels = {row.id: row for row in TypeAdapter(list[Label]).validate_json(labels_raw)}
    scores, cell_count = audit_cells(path, identity, raw_identity, (path / "summary.json").read_bytes(), cases, labels)
    known_hints = {LEGACY: "legacy-replay-warmup", CONTROLLED: "controlled-replay-stages"}
    per_case = {case.id: {} for case in cases}
    operations = {arm: Counter() for arm in arms}
    for case_id, arm in sorted(cells):
        trial = json.loads((path / f"{case_id}.{arm}.json").read_bytes())
        result = trial["result"]
        calls = [row for row in result["trace"] if row["event"] == "tool"]
        code_calls = [row for row in calls if row["name"] == "search_code"]
        doc_calls = [row for row in calls if row["name"] == "search_docs"]
        if arm == RELEASE_NO_CODE and any(row["result"]["status"] == "ok" for row in code_calls):
            raise ValueError("A disabled code tool returned evidence")
        hint = known_hints.get(result["cohort"]) if arm == RELEASE_CASE_MEMORY else None
        if [row["case_id"] for row in result["case_hints"]] != ([hint] if hint else []):
            raise ValueError("A case hint escaped its ablation and cohort scope")
        doc_errors = [row["result"]["error"]["code"] for row in doc_calls if row["result"]["error"]]
        operations[arm].update(code_searches=len(code_calls), successful_code_searches=sum(
            row["result"]["status"] == "ok" for row in code_calls), case_hint_cells=int(bool(hint)),
            document_searches=len(doc_calls), successful_document_searches=len(doc_calls)-len(doc_errors))
        operations[arm].update(f"document_error:{error}" for error in doc_errors)
        per_case[case_id][arm] = {"passed": trial["score"]["deterministic_gate"], "stop": result["stop_reason"],
                                 "doc_candidates": trial["score"]["doc_retrieval"], "doc_errors": doc_errors}
    if any(not operations[arm]["successful_document_searches"] for arm in RELEASE_RETRIEVAL):
        raise ValueError("A retrieval arm never successfully queried the documented corpus")
    paired = {}
    for arm in RELEASE_VARIANTS:
        baseline = RELEASE_AGENT + "_rrf" if RELEASE_RETRIEVAL.get(arm) == "rerank" else RELEASE_AGENT
        paired[arm] = {"baseline": baseline,
                       "gained": [case_id for case_id, rows in per_case.items() if rows[arm]["passed"] and not rows[baseline]["passed"]],
                       "lost": [case_id for case_id, rows in per_case.items() if rows[baseline]["passed"] and not rows[arm]["passed"]]}
    return {"split": "development", "public_cases": len(cases), "replayed_cells": cell_count,
            "independent_cases": 0, "independent_ratings": 0, "arm_metrics": scores, "paired": paired,
            "operations": operations, "per_case": per_case}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(__file__).parent / "study")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-ablation-") as directory:
        result = audit(args.archive, Path(directory))
    write_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("split", "public_cases", "replayed_cells", "paired")}))


if __name__ == "__main__":
    main()
