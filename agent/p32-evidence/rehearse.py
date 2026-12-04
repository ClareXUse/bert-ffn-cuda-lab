"""Rehearse blind review on prior sealed public runs, without a model or a reviewer."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ARCHIVES = (Path("agent/p24-evidence/study"), Path("agent/p26-evidence/candidate"))


def read(path):
    return json.loads(path.read_bytes())


def write(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def command(module, *args, reject=False):
    output = subprocess.run([sys.executable, "-m", module, *map(str, args)], capture_output=True, timeout=30)
    if reject:
        assert output.returncode == 2 and b"Blind review failed" in output.stderr
    else:
        output.check_returncode()


def rehearse(source, working):
    run = working / "run"
    run.mkdir(parents=True)
    for name in ("run.json", "summary.json", "result-manifest.json"):
        (run / name).write_bytes((source / name).read_bytes())
    manifest = read(run / "result-manifest.json")
    expected = {(row["case_id"], row["arm"]): row["sha256"] for row in manifest["cells"]}
    path_for = {key: run / f"{key[0]}.{key[1]}.json" for key in expected}
    with ZipFile(source / "receipts.zip") as zip_file:
        members = zip_file.namelist()
        assert len(members) == len(expected) and set(members) == {path.name for path in path_for.values()}
        for key, path in path_for.items():
            raw = zip_file.read(path.name)
            assert sha256(raw).hexdigest() == expected[key]
            path.write_bytes(raw)

    first, second = working / "first", working / "second"
    for assignment in (first, second):
        command("agent.blind_review", "export", "--run", run, "--rubric", "agent/eval/RUBRIC.md", "--output", assignment)
    public = read(first / "share/packet.json")
    items = {row["item_id"]: row for row in public["items"]}
    assert len(items) == len(expected)
    assert not set(items) & {row["item_id"] for row in read(second / "share/packet.json")["items"]}
    assert all(set(row) == {"question", "scope", "response", "item_id"} and
               set(row["response"]).issubset({"status", "answer", "citations", "claims", "references", "refusal_evidence"})
               for row in items.values())
    assert {path.name for path in (first / "share").iterdir()} == {
        "packet.json", "rubric.md", "grades-template.json", "review.html",
    }

    fixture, attached, summary = (working / name for name in ("fixture.json", "attached.json", "summary.json"))
    grades = read(first / "share/grades-template.json")
    grades["reviewer"] = "scripted fixture, public development rehearsal"
    for row in grades["grades"]:
        row.update(citations_support=True, attribution="not_applicable", completeness=True, note=row["item_id"])
    write(fixture, grades)

    def bind(assignment, reject=False):
        command("agent.blind_review", "attach", "--run", run, "--exported", assignment, "--grades", fixture,
                "--origin", "development_human", "--output", attached, reject=reject)

    bind(second, reject=True)
    assert not attached.exists()
    altered = next(iter(path_for.values()))
    original = altered.read_bytes()
    altered.write_bytes(original + b" ")
    bind(first, reject=True)
    assert not attached.exists()
    altered.write_bytes(original)
    bind(first)
    joined = read(attached)["grades"]
    assert {(row["case_id"], row["arm"]): row["cell_sha256"] for row in joined} == expected
    for row in joined:
        cell = read(path_for[(row["case_id"], row["arm"])])["result"]
        projected = items[row["note"]]
        assert projected["question"] == cell["question"]
        assert projected["scope"] == {field: cell[field] for field in ("required_sources", "cohort", "document_version")}
        assert projected["response"]["answer"] == cell["answer"]["answer"]
        assert projected["response"]["references"] == cell["answer"]["references"]
    command("agent.review_evaluation", "--run", run, "--reviews", attached, "--summary-only", "--output", summary)
    aggregate = read(summary)
    assert aggregate["result_manifest_verified"] and not aggregate["independent_coverage_complete"]
    assert all(not row["reviewed_cells"] for row in aggregate["independent_coverage"].values())
    return {"archive": source.as_posix(), "run_sha256": manifest["run_sha256"],
            "questions": len({case for case, _ in expected}), "cells_rebound": len(joined),
            "references_retained": sum(len(row["response"]["references"]) for row in items.values()),
            "cross_packet_and_tampered_cell_rejected": True, "assignment_ids_disjoint": True,
            "independent_reviews": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-blind-rehearsal-") as temp:
        rows = [rehearse(source, Path(temp) / str(i)) for i, source in enumerate(ARCHIVES)]
    write(args.output, {"mode": "scripted_fixture_no_human_ratings", "archives": rows})


if __name__ == "__main__":
    main()
