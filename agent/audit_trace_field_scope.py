"""Measure what the exact Trace field gate changes on sealed public runs."""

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


def audit(workdir):
    original = REPO / "agent/eval/trace-coverage-labels.json"
    previous = label_index(original.with_name("trace-coverage-labels-v2.json"))
    current = label_index(original.with_name("trace-coverage-labels-v3.json"))
    sealed = label_index(original)
    targets = {case for case, label in current.items() if label.exact_trace_fields}
    if previous.keys() != current.keys() or not targets:
        raise ValueError("Exact field labels must use the existing Trace questions")
    stages = {}
    for stage in ("baseline", "candidate"):
        folder = workdir / stage
        cells = open_archive(REPO / f"agent/p26-evidence/{stage}", folder)
        identity = json.loads((folder / "run.json").read_bytes())
        if identity["bundle"]["labels_sha256"] != hash_bytes(original.read_bytes()):
            raise ValueError("Sealed evaluation used different historical labels")
        rows, unchanged = [], 0
        for case, arm in sorted(cells):
            cell = json.loads((folder / f"{case}.{arm}.json").read_bytes())
            result = cell["result"]
            if score(sealed[case], result) != cell["score"]:
                raise ValueError(f"Historical score has changed for {case}/{arm}")
            before, after = score(previous[case], result), score(current[case], result)
            if case not in targets:
                if before != after:
                    raise ValueError(f"Unexpected change to a historical refusal: {case}/{arm}")
                unchanged += 1
                continue
            if {key: value for key, value in before.items() if key != "deterministic_gate"} != {
                key: value for key, value in after.items() if key not in {"deterministic_gate", "trace_field_scope"}
            }:
                raise ValueError(f"Exact scope must leave all other scores stable: {case}/{arm}")
            fields = sorted(target.field for target in current[case].trace_numbers)
            shown = sorted(metric["field"] for claim in result["answer"]["claims"]
                           for metric in claim.get("trace_metrics", ()))
            regression = before["deterministic_gate"] and not after["deterministic_gate"]
            extra = sorted(set(shown) - set(fields))
            if regression and not extra:
                raise ValueError(f"Archived loss of gate has no extra metric: {case}/{arm}")
            rows.append({"case_id": case, "arm": arm, "requested_fields": fields, "reported_fields": shown,
                         "extra_fields": extra, "previous_pass": before["deterministic_gate"],
                         "exact_pass": after["deterministic_gate"]})
        stages[stage] = {"total_cells": len(cells), "unchanged_refusal_cells": unchanged, "answered_cells": len(rows),
                         "previous_passes": sum(row["previous_pass"] for row in rows),
                         "exact_passes": sum(row["exact_pass"] for row in rows), "cells": rows}
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-trace-field-scope-") as folder:
        result = audit(Path(folder))
    write_json(args.output, result)


if __name__ == "__main__":
    main()
