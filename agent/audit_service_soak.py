"""Independently recompute a saved service soak from raw HTTP/SSE receipts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from pydantic import TypeAdapter

from .assemble_development import write_json
from .eval_freeze import Case, Label, read_bundle
from .evaluate_answers import score, summarize
from .soak_model_service import arrivals, latency


def require(condition, message):
    if not condition:
        raise ValueError(message)


def admission_order(rows):
    grants = [(row["sequence"], row["offered_seconds"],
               row["dispatched_seconds"] + row["queue_and_admission_ms"] / 1000) for row in rows]
    overtaken = [{"sequence": sequence, "later_arrivals_admitted_first": sum(
        other_offer > offered and other_grant < granted for _, other_offer, other_grant in grants)}
        for sequence, offered, granted in grants]
    overtaken = [entry for entry in overtaken if entry["later_arrivals_admitted_first"]]
    return {"tasks_overtaken": len(overtaken),
            "largest_observed_overtakes": sorted(overtaken,
                                                 key=lambda entry: -entry["later_arrivals_admitted_first"])[:4]}


def verify(summary, archive, questions, labels):
    bundle, *_ = read_bundle(questions, labels, "development")
    require(summary["bundle"] == bundle, "The supplied questions or labels differ from the workload")
    cases = {case.id: case for case in TypeAdapter(list[Case]).validate_json(questions.read_bytes())}
    labels = {row.id: row for row in TypeAdapter(list[Label]).validate_json(labels.read_bytes())}
    schedule = summary["schedule"]
    offsets = list(arrivals(schedule["seconds"], schedule["interval_seconds"], schedule["burst_every"]))
    rows = summary["tasks"]
    require(summary["offered"] == len(rows) == len(offsets), "Offered arrivals differ from the schedule")
    completed = []
    receipt_names = []
    dispatches = []
    for sequence, (row, offered) in enumerate(zip(rows, offsets, strict=True), 1):
        name = schedule["cases"][(sequence - 1) % len(schedule["cases"])]
        require((row["sequence"], row["offered_seconds"], row["case"]) == (sequence, offered, name),
                f"Case or arrival changed at sequence {sequence}")
        if "session" in row:
            require(row["session"] == 1 + (sequence - 1) % schedule["sessions"],
                    f"Session rotation changed at sequence {sequence}")
        if "raw_file" not in row:
            require(row["status"] in {"client_failure", "client_backlog_full"} and "score" not in row,
                    f"Completed row {sequence} has no raw receipt")
            continue
        receipt_name = f"{sequence:03d}-{name}.json"
        require(row["raw_file"] == receipt_name, f"Unexpected filename at sequence {sequence}")
        data = archive.read(receipt_name)
        require(sha256(data).hexdigest() == row["raw_sha256"], f"Hash mismatch at sequence {sequence}")
        receipt_names.append(receipt_name)
        raw = json.loads(data)
        result, events = raw["result"], raw["events"]
        require(result["question"] == cases[name].question, f"Wrong result question at sequence {sequence}")
        ids = [event["id"] for event in events]
        require(ids == sorted(set(ids)) and events[0]["kind"] == "created" and events[-1]["kind"] == "finished",
                f"SSE receipt is incomplete, reordered or duplicated at sequence {sequence}")
        require(events[-1]["detail"] == {"status": row["status"], "reason": result["stop_reason"]}
                and len([event for event in events if event["kind"] == "tool"]) == result["tool_calls"],
                f"Terminal or tool events differ from the result at sequence {sequence}")
        if summary.get("dispatch_mode") == "fifo":
            requests = [event["id"] for event in events if event["kind"] == "dispatch_requested"]
            starts = [event["id"] for event in events if event["kind"] in {"started", "resumed"}]
            require(len(requests) == 1 and starts and requests[0] < starts[0],
                    f"FIFO receipt does not prove queue admission at sequence {sequence}")
            require(sum(event["kind"] == "started" for event in events) == 1,
                    f"FIFO receipt does not identify a unique first start at sequence {sequence}")
            dispatches.append((requests[0], starts[0], events[-1]["id"], len(starts) - 1))
        require(score(labels[name], result) == row["score"], f"Recorded score differs at sequence {sequence}")
        completed.append(row)
    require(sorted(receipt_names) == sorted(archive.namelist()), "Archive contains missing or unexpected receipts")
    require(len(completed) == summary["completed"], "Completed count differs")
    if completed:
        require(summarize([row["score"] for row in completed]) == summary["evaluation"], "Score totals differ")
    for field in ("queue_and_admission", "end_to_end"):
        require(latency(row[field + "_ms"] for row in completed) == summary[field], f"{field} statistics differ")
    for field, recorded in (("attempt_failures", "admission_attempt_failures"),
                            ("registration_failures", "registration_attempt_failures")):
        totals = Counter(str(item["status"]) for row in rows for item in row.get(field, ()))
        require(totals == summary.get(recorded, {}), f"{field} totals differ")
    report = {"offered": len(rows), "receipt_hashes": len(receipt_names), "scores_recomputed": len(completed),
            "sse_streams_checked": len(completed),
            "foreign_404": sum(row.get("foreign_status") == 404 for row in rows),
            "health_200": sum(row.get("health_status") == 200 for row in rows),
            "incomplete_sequences": [row["sequence"] for row in rows if "raw_file" not in row],
            "admission_order": admission_order(completed)}
    if summary.get("dispatch_mode") == "fifo":
        ordered = sorted(dispatches)
        starts = [started for _, started, _, _ in ordered]
        require(starts == sorted(set(starts)), "A FIFO task started before an earlier queue admission")
        require(all(earlier[2] < later[1] for earlier, later in zip(ordered, ordered[1:])),
                "FIFO receipts show overlapping execution in the single worker slot")
        report["fifo_admission_order_verified"] = len(ordered)
        report["same_task_resumes"] = sum(row[3] for row in ordered)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("summary", "archive", "questions", "labels", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    with ZipFile(args.archive) as archive:
        report = verify(json.loads(args.summary.read_bytes()), archive, args.questions, args.labels)
    write_json(args.output, report)
    print(f"Verified {report['receipt_hashes']} receipts for {report['offered']} scheduled arrivals.")


if __name__ == "__main__":
    main()
