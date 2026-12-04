"""Compare first-pass form diagnostics with the actual private freeze workflow."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.release_preflight import REPO


def execute(module, options):
    args = [sys.executable, "-m", "agent." + module]
    for name, value in options.items():
        args.extend(["--" + name, str(value)])
    return subprocess.run(args, cwd=REPO, capture_output=True, timeout=25)


def run(root, prepared, temp):
    sentinels = ("private-fixture-identity", "fixture-specific body marker", "fixture-private-value", "fixture-private-field")
    with ZipFile(REPO / "agent/p80-evidence/holdout-authoring.zip") as archive:
        evidence = json.loads(archive.read("evidence.json"))
    fact = next(row for row in evidence["documents"] if row["fact_id"] == "cuda_event_timing")
    case = {"id": sentinels[0], "question": f"What is elapsed_time in PyTorch 2.7? ({sentinels[1]})",
            "docs_version": fact["version"], "required_sources": ["official_docs"],
            "leakage_groups": ["template:p81-fixture", "document:p81-fixture"]}
    label = {"id": case["id"], "outcome": "answered", "facts": [fact["fact_id"]],
             "source_ids": [proof["id"] for proof in fact["proofs"]], "reviewer_checks": ["Check the exact-version proof."]}

    questions, labels = temp / "questions.json", temp / "labels.json"
    intake = {"root": root, "prepared": prepared, "questions": questions, "labels": labels}
    inputs = {"questions": questions, "labels": labels}
    bad = [case | {"docs_version": "[off-version]", sentinels[3]: sentinels[2]}]
    write_json(questions, bad)
    write_json(labels, [label | {"outcome": sentinels[2], "reviewer_checks": []}])
    old_report, old_commitment = temp / "old-report.json", temp / "old-freeze.json"
    original = execute("reviewer_preflight", intake | {"report": old_report, "freeze": old_commitment})
    if original.returncode != 2 or old_report.exists() or old_commitment.exists():
        raise ValueError("Malformed inputs did not hit the formal schema gate")
    report = temp / "early-report.json"
    early = execute("holdout_input_check", inputs | {"report": report})
    diagnosis = json.loads(report.read_bytes())
    if early.returncode != 2 or diagnosis["format_passed"] or len(diagnosis["issues"]) != 4:
        raise ValueError("Input-only validation did not locate all four injected issues")
    if any(token.encode("utf-8") in payload for token in sentinels for payload in (early.stdout, early.stderr, report.read_bytes())):
        raise ValueError("Private values escaped the input-only diagnostics")

    questions.write_bytes(json.dumps([case]).encode("utf-8"))
    labels.write_bytes(json.dumps([label | {"source_ids": ["review-fixture-unavailable"]}]).encode("utf-8"))
    shape_pass = execute("holdout_input_check", inputs | {"report": temp / "correct-shape.json"})
    semantic_path, semantic_freeze = temp / "missing-source.json", temp / "missing-source-freeze.json"
    semantic = execute("reviewer_preflight", intake | {"report": semantic_path, "freeze": semantic_freeze})
    issues, = json.loads(semantic_path.read_bytes())["case_checks"]
    if shape_pass.returncode != 0 or semantic.returncode != 2 or semantic_freeze.exists() or "unavailable_reference" not in issues["issues"]:
        raise ValueError("The input check altered the formal source verification boundary")

    labels.write_bytes(json.dumps([label]).encode("utf-8"))
    correct = execute("holdout_input_check", inputs | {"report": temp / "correct.json"})
    freeze = temp / "final-freeze.json"
    verified = execute("reviewer_preflight", intake | {"report": temp / "final.json", "freeze": freeze})
    if correct.returncode != 0 or verified.returncode != 0 or not freeze.is_file():
        raise ValueError("A corrected typed label did not pass actual preflight and freeze")
    return {"original_report_available_for_schema_error": old_report.exists(),
            "input_check_localized_issues": diagnosis["issues"], "private_values_redacted": True,
            "valid_shape_with_bad_source_blocked_at_freeze": True, "corrected_fixtures_frozen": 1,
            "independent_cases": 0, "model_generations": 0, "new_gpu_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prepared", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-input-check-") as tmp:
        result = run(args.root.resolve(), args.prepared.resolve(), Path(tmp))
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
