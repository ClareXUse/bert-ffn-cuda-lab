"""Check every emitted value against targets with the same measurement scope."""

from collections import Counter, defaultdict

from .claim_verification import timing_basis, rounded
from .eval_freeze import hash_bytes
from .evaluation_snapshot import encode


SCOPE_FIELDS = {
    "comparison": ("field", "cohort", "case", "warmup", "basis"),
    "trace": ("run_id", "field"),
    "native": ("run_id", "round", "basis", "percentile"),
}
TOOLS = {"comparison": "compare_runs", "trace": "summarize_trace", "native": "get_run_config"}


def scope(family, row):
    fields = {key: row.get(key) for key in SCOPE_FIELDS[family]}
    if family == "comparison":
        fields["basis"] = timing_basis(fields["basis"])
    return fields


def observed_values(claims):
    by_scope = defaultdict(list)
    for row in claims:
        if row.get("check_status") != "deterministic_checks_passed":
            continue
        claim = row["claim"]
        if claim["kind"] == "measurement":
            by_scope["comparison", tuple(scope("comparison", claim).values())].append((claim, claim["receipt"]))
        for family, items in (("comparison", row.get("measurements", ())), ("trace", row.get("trace_metrics", ())),
                              ("native", row.get("native_metrics", ()))):
            for item in items:
                metric = item if family == "comparison" else {**item, "run_id": claim["run_id"]}
                by_scope[family, tuple(scope(family, metric).values())].append((metric, claim["receipt"]))
    return by_scope


def compare(family, expected, observed):
    if family == "comparison":
        denominator, actual = expected["denominator_ms"], observed["denominator_ms"]
        return {
            "value": rounded(expected["value"], observed["display"]),
            "unit": expected["unit"] == observed["unit"],
            "denominator": (actual is None if denominator is None else actual is not None and rounded(denominator, actual)),
        }
    return {"value": expected["value"] == observed["value"], "unit": expected["unit"] == observed["unit"]}


def receipt_details(family, trace, observations):
    ids = {receipt for _, receipt in observations}
    return [{"trace_index": index, "receipt": event.get("receipt"), "status": event["result"]["status"],
             "sha256": hash_bytes(encode(event["result"])), "sources": [
                 {"source_id": row["source_id"], "sha256": row.get("sha256")} for row in event["result"]["sources"]]}
            for index, event in enumerate(trace) if event["event"] == "tool" and event["name"] == TOOLS[family]
            and (not ids or event.get("receipt") in ids)]


class NumericEvidenceAudit:
    def __init__(self, *, failures=None):
        self.by_arm = {}
        self.failures = failures

    def record(self, case_id, arm, label, result):
        totals = self.by_arm.setdefault(arm, {family: Counter() for family in SCOPE_FIELDS})
        records = observed_values(result["answer"]["claims"])
        for family, targets in (("comparison", label.numbers), ("trace", label.trace_numbers),
                                ("native", label.native_timings)):
            counts = totals[family]
            for target in targets:
                expected = target.model_dump()
                key = scope(family, expected)
                observations = records[family, tuple(key.values())]
                wrong = [(item, receipt, [field for field, passed in compare(family, expected, item).items() if not passed])
                         for item, receipt in observations]
                fields = {field for _, _, invalid in wrong for field in invalid}
                status = "missing" if not observations else "mismatch" if fields else "correct"
                counts.update(["targets", status, *(f"wrong_{field}" for field in fields)])
                if self.failures is not None and status != "correct":
                    self.failures.append({"case_id": case_id, "arm": arm, "family": family, "scope": key,
                                          "status": status, "expected": expected,
                                          "observations": [{"receipt": receipt, "failed_checks": errors,
                                                            "reported": {field: value for field, value in item.items()
                                                                         if field in {"display", "value", "unit", "denominator_ms"}}}
                                                           for item, receipt, errors in wrong],
                                          "tool_receipts": receipt_details(family, result["trace"], observations)})

    def summary(self):
        keys = ("targets", "correct", "missing", "mismatch", "wrong_value", "wrong_unit", "wrong_denominator")
        return {arm: {family: {key: counts[key] for key in keys} for family, counts in totals.items()}
                for arm, totals in self.by_arm.items()}
