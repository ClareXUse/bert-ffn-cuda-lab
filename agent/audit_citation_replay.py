"""Audit citation replay against the sealed public Qwen3 comparison runs."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from pydantic import TypeAdapter

from .assemble_development import assemble, write_json
from .blind_review import export
from .eval_freeze import Label, hash_bytes
from .evaluate_answers import score
from .evaluation_results import FILE, Entry, result_manifest, verify_results
from .observability import ReplayError
from .release_preflight import MANIFEST, REPO


ARCHIVES = ("p23-evidence/public-study", "p24-evidence/study", "p25-evidence/study", "p26-evidence/candidate")
CONTROL = "trace-coverage-01-count.agent_trace_documents.json"


def open_archive(source, directory):
    directory.mkdir()
    for name in ("run.json", "summary.json", FILE):
        (directory / name).write_bytes((source / name).read_bytes())
    records = json.loads((directory / FILE).read_bytes())["cells"]
    entries = TypeAdapter(list[Entry]).validate_python(records)
    members = {f"{entry.case_id}.{entry.arm}.json" for entry in entries}
    with ZipFile(source / "receipts.zip") as archive:
        if len(archive.namelist()) != len(members) or set(archive.namelist()) != members:
            raise ValueError("Archived public cells differ from the sealed manifest")
        for name in members:
            (directory / name).write_bytes(archive.read(name))
    return verify_results(directory, (directory / "run.json").read_bytes())


def audit_archive(source, directory, labels_raw):
    cells = open_archive(REPO / "agent" / source, directory)
    run = json.loads((directory / "run.json").read_bytes())
    if run["bundle"]["labels_sha256"] != hash_bytes(labels_raw):
        raise ValueError("Public labels differ from the sealed run")
    labels = {row.id: row for row in TypeAdapter(list[Label]).validate_json(labels_raw)}
    totals = Counter(cells=0, verified_references=0, cited_claims=0, unchanged_scores=0, unchanged_gates=0)
    for case_id, arm in cells:
        cell = json.loads((directory / f"{case_id}.{arm}.json").read_bytes())
        result = cell["result"]
        actual = score(labels[case_id], result)
        if any(actual[key] != cell["score"][key] for key in ("deterministic_gate", "citation_identity")):
            raise ValueError("Citation integrity checks changed a sealed gate or citation identity score")
        totals.update(cells=1, verified_references=len(result["answer"]["references"]),
                      cited_claims=len(result["answer"]["claims"]), unchanged_scores=actual == cell["score"],
                      unchanged_gates=1)
    return {"archive": source, **totals}


def controls(directory, labels_raw, work):
    path = directory / CONTROL
    cell = json.loads(path.read_bytes())
    result = cell["result"]
    labels = TypeAdapter(list[Label]).validate_json(labels_raw)
    label = next(row for row in labels if row.id == cell["case_id"])
    if not score(label, result)["deterministic_gate"]:
        raise ValueError("The original control did not pass the deterministic gate")

    def replaced(key, value):
        references = deepcopy(result["answer"]["references"])
        references[0][key] = value
        return references

    answer = result["answer"]
    mutations = {
        "url": {"references": replaced("url", "https://example.invalid/other-doc")},
        "sha256": {"references": replaced("sha256", "0" * 64)},
        "detached_claim": {"claims": [{**answer["claims"][0], "citations": []}, *answer["claims"][1:]]},
        "partial_answer": {"citations": answer["citations"][:-1]},
    }
    rejected = {}
    for name, patch in mutations.items():
        try:
            score(label, {**result, "answer": {**answer, **patch}})
        except ReplayError as error:
            rejected[name] = str(error)
        else:
            raise ValueError(f"Citation mutation passed scoring: {name}")

    run = (directory / "run.json").read_bytes()
    summary = (directory / "summary.json").read_bytes()
    cells = verify_results(directory, run)
    rubric = (REPO / "agent/eval/RUBRIC.md").read_bytes()
    valid = work / "valid"
    export(directory, rubric, None, valid)
    items = json.loads((valid / "share/packet.json").read_bytes())["items"]
    cell["result"]["answer"].update(mutations["url"])
    raw = json.dumps(cell, ensure_ascii=False).encode()
    path.write_bytes(raw)
    cells[(cell["case_id"], cell["arm"])] = hash_bytes(raw)
    (directory / FILE).write_text(json.dumps(result_manifest(run, summary, cells)), encoding="utf-8")
    verify_results(directory, run)
    invalid = work / "invalid"
    try:
        export(directory, rubric, None, invalid)
    except ReplayError:
        if invalid.exists():
            raise ValueError("Rejected citations still produced a review packet") from None
    else:
        raise ValueError("Resealing the altered source allowed it into a review packet")
    return {"case": CONTROL, "score_rejected": rejected, "valid_packet_cells": len(items),
            "resealed_reference_mismatch_rejected": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    members = json.loads(MANIFEST.read_bytes())["development_members"]
    with TemporaryDirectory(prefix="profiler-citation-replay-") as temp:
        work = Path(temp)
        historical = [(REPO / q, REPO / l) for q, l in members[:8]]
        assemble(historical, work / "development")
        original = (work / "development/labels.json").read_bytes()
        coverage = (REPO / "agent/eval/trace-coverage-labels.json").read_bytes()
        labels = [original, original, original, coverage]
        runs = [work / f"run-{index}" for index in range(len(ARCHIVES))]
        audits = [audit_archive(*args) for args in zip(ARCHIVES, runs, labels, strict=True)]
        report = {"archives": audits, "controls": controls(runs[-1], coverage, work),
                  "new_model_generations": 0, "independent_review_count": 0}
    write_json(args.output, report)


if __name__ == "__main__":
    main()
