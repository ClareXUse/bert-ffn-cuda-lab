"""Compare historical mixed Trace answers with the partial-answer label."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .assemble_development import write_json
from .audit_citation_replay import open_archive
from .audit_trace_refusal_gate import label_index
from .eval_freeze import hash_bytes
from .evaluate_answers import score
from .release_preflight import REPO
from .trace_requests import PARTIAL_ANSWER


def audit(workdir):
    label_path = REPO / "agent/eval/trace-coverage-labels.json"
    before = label_index(label_path.with_name("trace-coverage-labels-v3.json"))
    after = label_index(label_path.with_name("trace-coverage-labels-v4.json"))
    mixed = {case for case, label in after.items() if label.outcome == PARTIAL_ANSWER}
    if before.keys() != after.keys() or not mixed or any(before[case] != after[case] for case in before.keys() - mixed):
        raise ValueError("Only mixed historical Trace cases should change labels")
    stages = {}
    for stage in ("baseline", "candidate"):
        folder = workdir / stage
        cells = open_archive(REPO / f"agent/p26-evidence/{stage}", folder)
        identity = json.loads((folder / "run.json").read_bytes())
        if identity["bundle"]["labels_sha256"] != hash_bytes(label_path.read_bytes()):
            raise ValueError("Historical labels do not match the sealed results")
        rows = []
        for case, arm in sorted(cells):
            if case not in mixed:
                continue
            cell = json.loads((folder / f"{case}.{arm}.json").read_bytes())
            result = cell["result"]
            prior, updated = score(before[case], result), score(after[case], result)
            if updated["deterministic_gate"]:
                raise ValueError("A historical all-or-nothing answer passed the mixed-case gate")
            rows.append({"case_id": case, "arm": arm, "status": result["answer"]["status"],
                         "prior_gate": prior["deterministic_gate"], "partial_gate": updated["deterministic_gate"],
                         "missing_fields_verified": updated["trace_refusal_evidence"],
                         "requested_fields_verified": updated["trace_field_scope"]})
        stages[stage] = {"compared_cells": len(rows), "prior_passes": sum(row["prior_gate"] for row in rows),
                         "partial_passes": sum(row["partial_gate"] for row in rows), "cells": rows}
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-partial-trace-") as folder:
        result = audit(Path(folder))
    write_json(args.output, result)


if __name__ == "__main__":
    main()
