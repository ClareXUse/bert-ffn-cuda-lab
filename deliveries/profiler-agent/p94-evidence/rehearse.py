"""Replay durable recovery evidence with the network and subprocesses disabled."""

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
from agent.review_durable_recovery import EVENT_ROUTE, STORE_FAILURE, http_attributes
from agent.review_packet import IDENTITY, identity, read_packet, verify


def altered(files, manifest, name, location, replacement, output):
    report = json.loads(files[name])
    obj = report
    for key in location[:-1]:
        obj = obj[key]
    obj[location[-1]] = replacement
    changed = files | {name: encode(report)}
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for path, raw in sorted(changed.items()):
            archive.writestr(path, raw)
        archive.writestr(IDENTITY, encode(identity(changed, manifest["checkout_commit"], format=manifest["format"])))


def rehearse(packet, sha256, commit, directory):
    with (patch("socket.socket", side_effect=AssertionError("Network disabled during recovery verification")),
          patch("subprocess.Popen", side_effect=AssertionError("Subprocesses disabled during recovery verification"))):
        outcome = verify(packet, sha256, expected_commit=commit)
        files, manifest, _ = read_packet(packet, sha256)
        client_file, store_file = "durable-client-recovery.json", "durable-store-recovery.json"
        client, store = (json.loads(files[name]) for name in (client_file, store_file))
        cursor = client["journal_events_before"][-1]["id"]
        resumed = next(i for i, row in enumerate(client["http_spans"])
                       if row["attributes"].get("route") == EVENT_ROUTE and row["attributes"].get("event_after") == cursor)
        outage = next(i for i, row in enumerate(client["http_spans"]) if http_attributes(row) == STORE_FAILURE)
        tool = next(i for i, row in enumerate(store["final_task"]["result"]["trace"]) if row["event"] == "tool")
        cases = {
            "cursor_reset_to_zero": (client_file, ["http_spans", resumed, "attributes", "event_after"], 0,
                                     "did not use the saved event cursor"),
            "missing_store_outage": (client_file, ["http_spans", outage, "attributes", "http_status"], 200,
                                     "503 was not observed"),
            "divergent_client_event": (client_file, ["journal_events_after", -1, "kind"], "cancelled",
                                       "server history do not reconcile"),
            "changed_trace_measurement": (store_file,
                                          ["final_task", "result", "trace", tool, "result", "data", "kernel_events"],
                                          640, "Trace receipt differs"),
        }
        rejected = {}
        for key, (name, path, value, reason) in cases.items():
            output = directory / (key + ".zip")
            altered(files, manifest, name, path, value, output)
            read_packet(output)
            try:
                verify(output, expected_commit=commit)
            except ValueError as exc:
                if reason not in str(exc):
                    raise
                rejected[key] = str(exc)
            else:
                raise ValueError(f"Rehashed recovery evidence passed: {key}")
    return {**outcome, "recovery_controls_rejected": rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-durable-recovery-") as directory:
        result = rehearse(args.packet, args.sha256, args.commit, Path(directory))
    write_json(args.output, result)
    print(json.dumps(result["durable_recovery"]))


if __name__ == "__main__":
    main()
