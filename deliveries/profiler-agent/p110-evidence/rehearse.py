"""Verify the candidate ZIP offline and reject resealed changes to public task receipts."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from agent.assemble_development import write_json
from agent.eval_freeze import hash_bytes
from agent.evaluation_snapshot import encode
from agent.review_packet import FORMAT, IDENTITY, identity, read_packet, verify
from agent.task_evidence import verify_bytes


def change_bundle(raw, edit):
    bundle = json.loads(raw)
    edit(bundle["payload"])
    bundle["payload_sha256"] = hash_bytes(encode(bundle["payload"]))
    return encode(bundle) + b"\n"


def seal_changed(files, manifest, destination):
    roster = identity(files, manifest["checkout_commit"], format=manifest["format"])
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for name, raw in sorted(files.items()):
            archive.writestr(name, raw)
        archive.writestr(IDENTITY, encode(roster))


def change_source(payload):
    row = next(step for step in payload["task"]["result"]["trace"] if step.get("name") == "summarize_trace")
    row["result"]["data"]["notes"] = "Altered source annotation"


def change_question(payload):
    payload["spec"]["question"] = "This is a different request."


def rehearse(packet, sha256, commit, scratch):
    with (patch("socket.socket", side_effect=AssertionError("Network disabled during package verification")),
          patch("subprocess.Popen", side_effect=AssertionError("Subprocesses disabled during package verification"))):
        verified = verify(packet, sha256, expected_commit=commit)
        files, manifest, _ = read_packet(packet, sha256)
        if manifest["format"] != FORMAT:
            raise ValueError("This rehearsal requires the current portable task packet")
        answered = "portable-tasks/answered.json"
        cancelled = "portable-tasks/cancel_before_start.json"
        failed = "portable-tasks/model_http_failure.json"
        changed_source = change_bundle(files[answered], change_source)
        changed_question = change_bundle(files[cancelled], change_question)
        # Both altered envelopes still pass individual receipt checks before the packet joins them to public evidence.
        verify_bytes(changed_source)
        verify_bytes(changed_question)
        controls = {
            "changed_receipt": ({answered: changed_source}, "Portable tool receipt differs"),
            "changed_question": ({cancelled: changed_question}, "Portable task specification differs"),
            "swapped_failure_and_cancellation": ({cancelled: files[failed], failed: files[cancelled]},
                                                 "Portable failure differs"),
        }
        rejected = {}
        for name, (updates, reason) in controls.items():
            changed = scratch / (name + ".zip")
            seal_changed(files | updates, manifest, changed)
            read_packet(changed)
            try:
                verify(changed, expected_commit=commit)
            except ValueError as exc:
                if reason not in str(exc):
                    raise
                rejected[name] = True
            else:
                raise ValueError(f"Resealed portable task evidence passed verification: {name}")
    return {"portable_tasks": verified["portable_tasks"], "controls_rejected": rejected,
            "network_and_subprocesses_disabled": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-portable-review-") as directory:
        result = rehearse(args.packet, args.sha256, args.commit, Path(directory))
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
