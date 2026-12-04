"""Reconcile the newly bundled diagnostics with network and subprocesses disabled."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from agent.assemble_development import write_json
from agent.evaluation_snapshot import encode
from agent.review_packet import FORMAT, IDENTITY, identity, read_packet, verify


TRACE = "distinct-trace-receipts.json"
NATIVE = "native-round-phrasing-receipts.json"
BATCHES = "timing-batch-discovery-receipts.json"


def edit_tool_statistic(row):
    for result in (row["result"], row["http"]["result"]):
        step = next(item for item in result["trace"] if item.get("name") == "summarize_trace")
        step["result"]["data"]["kernel_duration_sum_us"] += 11


def edit_native_round(row):
    for result in (row["result"], row["http"]["result"]):
        result["answer"]["claims"][0]["native_metrics"][0]["round"] = 1


def edit_batch_candidate(row):
    for result in (row["result"], row["http"]["result"]):
        result["answer"]["refusal_evidence"]["candidates"][0]["cohort"] = "other"


def edit_stream_event(row):
    event = next(event for event in row["http"]["events"] if event["kind"] == "tool")
    event["detail"]["status"] = "error"


def rehearse(packet, checksum, commit, scratch):
    with (patch("socket.socket", side_effect=AssertionError("Network disabled during offline verification")),
          patch("subprocess.Popen", side_effect=AssertionError("Subprocesses disabled during offline verification"))):
        report = verify(packet, checksum, expected_commit=commit)
        files, manifest, _ = read_packet(packet, checksum)
        if manifest["format"] != FORMAT:
            raise ValueError("This rehearsal requires the scoped diagnostic packet format")
        controls = {
            "changed_unrequested_trace_statistic": (TRACE, "scoped-trace-two-en", edit_tool_statistic, "checked source receipts"),
            "changed_native_round": (NATIVE, "native-first-both-clocks", edit_native_round, "evidence-backed rendering"),
            "changed_batch_option": (BATCHES, "device-two-batches", edit_batch_candidate, "registered roster receipts"),
            "changed_stream_tool_status": (NATIVE, "native-first-both-clocks", edit_stream_event, "checked task history"),
            "missing_diagnostic_case": (TRACE, "scoped-trace-two-en", None, "Diagnostic case roster"),
        }
        rejected = {}
        for name, (member, case, edit, reason) in controls.items():
            altered = json.loads(files[member])
            if edit is None:
                del altered["cases"][case]
            else:
                edit(altered["cases"][case])
            updated = files | {member: encode(altered)}
            changed = scratch / f"{name}.zip"
            with ZipFile(changed, "x", compression=ZIP_DEFLATED) as archive:
                for path, content in updated.items():
                    archive.writestr(path, content)
                archive.writestr(IDENTITY, encode(identity(updated, commit)))
            read_packet(changed)
            try:
                verify(changed, expected_commit=commit)
            except ValueError as exc:
                if reason not in str(exc):
                    raise
                rejected[name] = True
            else:
                raise ValueError(f"A resealed diagnostic case passed verification: {name}")
    return {"groups": report["scoped_diagnostics"], "controls_rejected": rejected,
            "independent_cases": report["independent_cases"], "human_ratings": report["human_ratings"],
            "network_and_subprocesses_disabled": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-scoped-review-") as folder:
        result = rehearse(args.packet, args.sha256, args.commit, Path(folder))
    write_json(args.output, result)


if __name__ == "__main__":
    main()
