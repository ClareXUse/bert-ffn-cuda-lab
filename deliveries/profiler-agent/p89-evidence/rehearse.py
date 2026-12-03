"""Verify a candidate packet offline and check that rehashed edits fail replay."""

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


def edit(files, name, path, value):
    data = json.loads(files[name])
    target = data
    for component in path[:-1]:
        target = target[component]
    target[path[-1]] = value
    return files | {name: encode(data)}


def check_packet(packet, sha256, commit, temporary):
    with (patch("socket.socket", side_effect=AssertionError("Network disabled during package verification")),
          patch("subprocess.Popen", side_effect=AssertionError("Subprocesses disabled during package verification"))):
        checked = verify(packet, sha256, expected_commit=commit)
        files, manifest, _ = read_packet(packet, sha256)
        if manifest["format"] != FORMAT:
            raise ValueError("The rehearsal needs a packet with the event stream and model isolation receipts")
        models = json.loads(files["model-isolation.json"])["tasks"]
        resume_index = next(i for i, event in enumerate(models["a_after_digest_restored"]["events"])
                            if event["kind"] == "resumed")
        a_finished = models["a_first"]["events"][-1]["at"]
        variants = {
            "changed_retry_after": (
                "sse-admission.json", ("offers", "A", 0, 2), "9", "Event stream admission"),
            "changed_last_event_id": (
                "sse-admission.json", ("recovery", "replay", -1, "id"), 0, "cursor replay"),
            "invented_process_overlap": (
                "model-isolation.json", ("tasks", "b_during_a_generation", "events", -1, "at"),
                a_finished + 1, "Dual-instance overlap"),
            "lost_checkpoint_reuse": (
                "model-isolation.json", ("tasks", "a_after_digest_restored", "events", resume_index, "detail",
                                         "cached_tool_attempts"), 0, "reuse its recorded tool"),
        }
        rejected = {}
        for key, (name, path, value, expected) in variants.items():
            mutated = edit(files, name, path, value)
            changed = temporary / f"{key}.zip"
            with ZipFile(changed, "w", compression=ZIP_DEFLATED) as archive:
                for member, content in sorted(mutated.items()):
                    archive.writestr(member, content)
                archive.writestr(IDENTITY, encode(identity(mutated, manifest["checkout_commit"])))
            read_packet(changed)
            try:
                verify(changed, expected_commit=commit)
            except ValueError as exc:
                if expected not in str(exc):
                    raise
                rejected[key] = str(exc)
            else:
                raise ValueError(f"A rehashed change passed semantic replay: {key}")
        different_commit = ("0" if commit[0] != "0" else "1") + commit[1:]
        try:
            verify(packet, sha256, expected_commit=different_commit)
        except ValueError as exc:
            if "separately supplied checkout commit" not in str(exc):
                raise
            rejected["wrong_candidate_commit"] = str(exc)
        else:
            raise ValueError("Package verification accepted a different candidate commit")
    return {**checked, "rejected": rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-review-rehearsal-") as folder:
        result = check_packet(args.packet, args.sha256, args.commit, Path(folder))
    write_json(args.output, result)
    print(f"Verified the offline packet and rejected {len(result['rejected'])} altered inputs")


if __name__ == "__main__":
    main()
