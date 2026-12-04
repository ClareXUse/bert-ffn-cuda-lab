"""Exercise named timing scopes with registered CSV data and scripted model responses."""

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median

from .claim_verification import CONTROLLED, LEGACY
from .evidence import EvidenceCatalog, EvidenceRequest
from .runtime import run, ToolTransport


CASE = "encoder-b1-s128-fp16"
UNKNOWN = "3090-p00-20990101-01"


class ProbeModel:
    def __init__(self, pair, *, relative_only=False):
        self.pair = pair
        self.relative_only = relative_only
        self.receipt = None

    def chat(self, messages, tools, timeout):
        latest = messages[-1]
        if latest["content"].startswith("Verified candidate claims."):
            message = {"content": '{"status":"answered","selected":["C1"]}'}
        elif latest["role"] == "user" and len(messages) == 2:
            message = {"tool_calls": [{"function": {"name": "compare_runs", "arguments": self.pair}}]}
        else:
            if latest["role"] == "tool":
                result = json.loads(latest["content"])
                if result["status"] == "ok":
                    self.receipt = result
            claims = [self.claim()] if self.receipt else []
            message = {"content": json.dumps({"status": "answered" if claims else "insufficient_evidence", "claims": claims})}
        return {"message": {"role": "assistant", **message}, "prompt_eval_count": 0, "eval_count": 0}

    def claim(self):
        data = self.receipt["data"]
        claim = {"kind": "timing_summary", "receipt": self.receipt["receipt"], "cohort": data["condition"]["cohort"],
                 "case": CASE, "warmup": 100,
                 "citations": [data[name]["citation_ids"][0] for name in ("baseline", "treatment")]}
        if self.relative_only:
            claim.update(kind="measurement", field="relative_change_percent", unit="%",
                         display=rounded(data["relative_change_percent"]), denominator_ms=rounded(data["denominator_ms"]))
        return claim


def rounded(value):
    return format(Decimal(str(value)).quantize(Decimal(".0001"), rounding=ROUND_HALF_UP), "f")


def csv_median(catalog, processes):
    medians = []
    for row in processes:
        ref = catalog.get_evidence(EvidenceRequest(evidence_id=row["id"] + "/raw.csv"))["source"]
        raw = (catalog.root / ref["file"]).read_bytes()
        assert sha256(raw).hexdigest() == ref["sha256"]
        values = sorted(float(item["gpu_ms"]) for item in csv.DictReader(io.StringIO(raw.decode())))
        assert len(values) == row["samples"] > 0
        middle = values[(len(values) - 1) // 2]
        assert middle == row["gpu_p50_ms"]
        medians.append(middle)
    return median(medians)


def comparison_answer(catalog, result, cohort):
    assert result["stop_reason"] == "answered"
    evidence = next(row for row in result["trace"] if row.get("name") == "compare_runs")["result"]["data"]
    assert (evidence["condition"]["cohort"], evidence["condition"]["case"], evidence["condition"]["warmup"]) == (cohort, CASE, 100)
    left, right = (csv_median(catalog, evidence[name]["processes"]) for name in ("baseline", "treatment"))
    measurements = {row["field"]: row for row in result["answer"]["claims"][0]["measurements"]}
    assert measurements["baseline_p50"]["display"] == rounded(left)
    assert measurements["treatment_p50"]["display"] == rounded(right)
    relative = measurements["relative_change_percent"]
    assert relative["display"] == rounded(100 * (right - left) / left) and relative["denominator_ms"] == rounded(left)
    citations = result["answer"]["references"]
    assert citations and all(row["source_id"].startswith(cohort + "/") and row["source_id"].endswith("/raw.csv") for row in citations)
    return {"cohort": cohort, "eager_p50_ms": rounded(left), "graph_p50_ms": rounded(right),
            "relative_percent": relative["display"], "denominator_ms": relative["denominator_ms"],
            "references": [row["source_id"] for row in citations]}


def verify(root, baseline):
    catalog = EvidenceCatalog(root, root / "evidence.sqlite")
    transport = ToolTransport(root, root / "evidence.sqlite", root / "corpus.sqlite")
    runs = catalog.list_runs()
    pairs = {}
    for cohort in (LEGACY, CONTROLLED):
        ids = {row["mode"]: row["id"] for row in runs if row["cohort"] == cohort
               and (row["case"], row["warmup"], row["repetition"]) == (CASE, 100, 0)}
        pairs[cohort] = {"baseline_id": ids["eager"], "treatment_id": ids["graph"]}

    def question(batch):
        return f"For cohort {batch}, compare encoder B1/S128 FP16 eager and CUDA Graph GPU Event P50 at warmup 100."

    def execute(text, model, **options):
        return run(text, model, transport, verify_claims=True, scoped_experiments=True, **options)

    primary = execute(question(CONTROLLED), ProbeModel(pairs[LEGACY]))
    primary_stats = comparison_answer(catalog, primary, LEGACY if baseline else CONTROLLED)
    reverse_pair = {"baseline_id": pairs[LEGACY]["treatment_id"], "treatment_id": pairs[LEGACY]["baseline_id"]}
    reversed_result = execute("Report the relative timing change of eager and Graph.", ProbeModel(reverse_pair, relative_only=True))
    if baseline:
        assert reversed_result["stop_reason"] == "answered"
        reversed_stats = reversed_result["answer"]["claims"][0]
        return {"scenario": "before", "requested": CONTROLLED, "returned": primary_stats,
                "reversed_change_returned": reversed_stats["claim"]["display"],
                "reversed_denominator_ms": reversed_stats["claim"]["denominator_ms"]}

    old_request = f"在批次 {LEGACY}，比较 encoder B1/S128 FP16 eager 和 CUDA Graph 的 P50 中位数，100 次预热。"
    old_stats = comparison_answer(catalog, execute(old_request, ProbeModel(pairs[CONTROLLED])), LEGACY)
    conflict = execute(question(CONTROLLED), None, cohort=LEGACY)
    assert conflict["trace"] == [{"event": "answer_check", "code": "requested_cohort_conflict", "scope_receipt_version": 1}]
    unknown = execute(question(UNKNOWN), None)
    assert unknown["stop_reason"] == "insufficient_evidence" and unknown["tool_calls"] == 1
    assert unknown["trace"][0]["result"]["error"]["code"] == "no_runs"
    wrong = execute(f"What timing P50 was recorded in cohort {CONTROLLED}?", ProbeModel(pairs[LEGACY]))
    assert wrong["stop_reason"] == "insufficient_evidence"
    assert [row["result"]["error"]["code"] for row in wrong["trace"] if row["event"] == "tool"] == ["cohort_mismatch"]
    assert reversed_result["stop_reason"] == "claim_verification_failed"
    errors = {row["code"] for event in reversed_result["trace"] for row in event.get("issues", ())}
    assert errors == {"comparison_direction_conflict"}
    return {"scenario": "after", "controlled": primary_stats, "legacy": old_stats,
            "conflicting_metadata": conflict["trace"][0]["code"], "unknown_cohort": "no_runs",
            "adjacent_cohort_tool_request": "cohort_mismatch", "reversed_denominator": next(iter(errors))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Prepared release evidence and indexes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true", help="Use with the previous runtime implementation")
    args = parser.parse_args()
    data = verify(args.root, args.baseline)
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
