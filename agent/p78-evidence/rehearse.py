"""Rehearse holdout coverage on registered evidence with explicitly synthetic prompts."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.evidence import EvidenceCatalog, RunRequest
from agent.reviewer_preflight import preflight


COHORTS = ("3090-windows-20261201-01", "3090-wsl-20261201-01")
CLOCKS = (("gpu_event", "gpu"), ("synchronized_wall", "wall"))
DOC_QUESTIONS = (
    "How does PyTorch 2.7 adaptive_autorange test timing variation?",
    "How does PyTorch 2.7 blocked_autorange select a block size?",
    "How does PyTorch 2.7 use elapsed_time to measure a CUDA interval?",
    "What is the role of wait_stream and record_stream in PyTorch 2.7?",
    "How does PyTorch 2.7 torch.profiler.schedule distinguish wait and warmup?",
    "What does allow_fp16_reduced_precision_reduction control in PyTorch 2.7?",
)


def timing_rows(catalog, run_ids):
    for round_index in range(2):
        for basis, short in CLOCKS:
            for run_id in run_ids:
                data = catalog.get_run_config(RunRequest(run_id=run_id))
                row = next(entry for entry in data["native_timing"] if entry["round"] == round_index)
                yield {"run_id": run_id, "basis": basis, "round": round_index, "percentile": "p50",
                       "unit": "ms", "value": row[f"{short}_p50_ms"]}


def timing_cases(rows):
    for index, row in enumerate(rows, 1):
        run_id = row["run_id"]
        case_id = f"p78-fixture-timing-{index:02}"
        group = f"{run_id.split('/')[0]}-{row['basis'].replace('_', '-')}"
        yield ({"id": case_id, "question": f"What is P50 for {run_id} on {row['basis']} in round {row['round']}?",
                "required_sources": ["experiment"], "leakage_groups": ["template:p78-fixture-timing", f"experiment:{group}"]},
               {"id": case_id, "outcome": "answered", "native_timings": [row], "exact_native_fields": True,
                "source_ids": [f"{run_id}/{name}" for name in ("metadata.json", "raw.csv", "summary.csv")],
                "reviewer_checks": ["Fixture. Confirm the clock, round, unit and original measurement."]})


def doc_cases(sources):
    for question, fact in zip(DOC_QUESTIONS, sources, strict=True):
        slug = fact["fact_id"].replace("_", "-")
        case_id = f"p78-fixture-{slug}"
        yield ({"id": case_id, "question": question, "docs_version": fact["version"],
                "required_sources": ["official_docs"], "leakage_groups": [f"template:p78-{slug}", f"document:p78-{slug}"]},
               {"id": case_id, "outcome": "answered", "facts": [fact["fact_id"]],
                "source_ids": [proof["id"] for proof in fact["proofs"]],
                "reviewer_checks": ["Fixture. Confirm the statement in the requested version and section."]})


def check(root, prepared, private, pairs):
    private.mkdir()
    questions, labels = private / "questions.json", private / "labels.json"
    left, right = zip(*pairs)
    write_json(questions, left)
    write_json(labels, right)
    freeze = private / "freeze.json"
    result = preflight(root, prepared, questions, labels, private / "intake.json", freeze=freeze)
    if not result["ready"] or result["holdout_cases"] != 40 or not freeze.is_file():
        raise ValueError("The synthetic bundle did not pass actual frozen intake")
    within = result["overlap"]["within_holdout"]
    flags = within["flags"]
    return {"cases": result["holdout_cases"], "cross_split_blocked_pairs": result["overlap"]["blocked_pairs"],
            "within_holdout_flagged_pairs": len(flags), "same_native_slice_pairs": sum(
                "native_publication_slice" in row["shared_registered_evidence"] for row in flags),
            "evidence_coverage": within["registered_evidence_coverage"]}


def rehearse(root, prepared):
    index = json.loads((prepared / "preflight.json").read_bytes())["holdout_evidence_coverage"]
    runs = {group["cohort"]: group["run_ids"] for group in index["authoring_groups"]
            if group["group_type"] == "native_publication_slice" and group["scope"] == "fp16"}
    catalog = EvidenceCatalog(root, root / "evidence.sqlite")
    windows, wsl = (runs[cohort] for cohort in COHORTS)
    clustered = list(timing_cases(timing_rows(catalog, windows[:10])))
    mixed_rows = [row for run_ids in (windows, wsl) for row in list(timing_rows(catalog, run_ids))[:17]]
    mixed = list(timing_cases(mixed_rows)) + list(doc_cases(index["documentation_facts"]["authoring_sources"]))
    with TemporaryDirectory(prefix="profiler-p78-rehearsal-") as tmp:
        concentrated = check(root, prepared, Path(tmp) / "concentrated", clustered)
        mixed_sources = check(root, prepared, Path(tmp) / "mixed", mixed)
    counts = "same_native_slice_pairs"
    if (concentrated[counts], mixed_sources[counts]) != (780, 272):
        raise ValueError("Registered same-slice pairs did not match the 40 and 17+17 constructions")
    return {"synthetic_fixture_cases_per_bundle": 40, "concentrated": concentrated, "mixed_sources": mixed_sources,
            "real_independent_cases": 0, "model_generations": 0, "new_gpu_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prepared", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, rehearse(args.root, args.prepared))


if __name__ == "__main__":
    main()
