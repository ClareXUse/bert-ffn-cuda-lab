"""Replay selected published timing bytes and reject independently rehashed edits."""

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
from agent.review_packet import IDENTITY, identity, read_packet, verify
from agent.review_timing import SELECTIONS, packet_name, publication_path, verify_timing


def write_packet(path, files, index):
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        for name, raw in sorted(files.items()):
            archive.writestr(name, raw)
        archive.writestr(IDENTITY, encode(index))


def reject(action, reason):
    try:
        action()
    except ValueError as exc:
        if reason not in str(exc):
            raise
        return str(exc)
    raise ValueError(f"An altered review artifact passed: expected {reason}")


def rehearse(packet, sha256, commit, temporary):
    with (patch("socket.socket", side_effect=AssertionError("Network disabled for raw timing replay")),
          patch("subprocess.Popen", side_effect=AssertionError("Subprocesses disabled for raw timing replay"))):
        measured = verify(packet, sha256, expected_commit=commit)
        files, manifest, _ = read_packet(packet, sha256)
        if "raw_timing_replay" not in measured:
            raise ValueError("Raw timing sources are required for this rehearsal")

        selection = SELECTIONS[0]
        name = f"{selection.directories[0]}/raw.csv"
        sample = packet_name(selection, name)
        header, newline, rows = files[sample].partition(b"\n")
        trial, gpu, elapsed = rows.split(b",", 2)
        digit = b"8" if gpu.startswith(b"9") else b"9"
        changed = header + newline + b",".join((trial, digit + gpu[1:], elapsed))
        if len(changed) != len(files[sample]) or changed == files[sample]:
            raise ValueError("Expected a same-size edit to a published timing sample")
        edits = files | {sample: changed}
        corrupt = temporary / "edited-sample.zip"
        write_packet(corrupt, edits, identity(edits, commit))
        read_packet(corrupt)
        rejected = {"rehashed_sample": reject(lambda: verify(corrupt, expected_commit=commit), "published artifact")}

        manifest_name = packet_name(selection, "artifact-manifest.json")
        published = json.loads(files[manifest_name])
        reference = next(row for row in published if row["file"] == publication_path(selection, name))
        reference["sha256"] = hash_bytes(changed)
        repinned = edits | {manifest_name: encode(published)}
        repinned_path = temporary / "rehashed-publication.zip"
        write_packet(repinned_path, repinned, identity(repinned, commit))
        read_packet(repinned_path)
        rejected["rehashed_publication"] = reject(lambda: verify(repinned_path, expected_commit=commit),
                                                   "pinned Git publication")

        missing = {key: value for key, value in files.items() if key != sample}
        manifest["files"].pop(sample)
        missing_path = temporary / "missing-process-csv.zip"
        write_packet(missing_path, missing, manifest)
        rejected["missing_process_csv"] = reject(lambda: read_packet(missing_path), "ZIP members")

        comparison = json.loads(files["receipts/registered-comparison.json"])
        comparison["data"]["treatment"]["processes"][0]["gpu_p95_ms"] += .25
        preflight = json.loads(files["preflight/preflight.json"])
        row = next(row for row in preflight["tool_receipts"] if row["tool"] == "compare_runs"
                   and row["arguments"] == selection.arguments)
        row["sha256"] = hash_bytes(encode(comparison))
        rejected["matching_forged_receipt_and_preflight"] = reject(
            lambda: verify_timing(files, comparison, preflight), "Raw timing replay differs")

    return {**measured, "timing_controls_rejected": rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="profiler-raw-rehearsal-") as directory:
        result = rehearse(args.packet, args.sha256, args.commit, Path(directory))
    write_json(args.output, result)
    raw = result["raw_timing_replay"]
    print(f"Replayed {raw['samples']} samples across {raw['processes']} processes and rejected 4 altered inputs")


if __name__ == "__main__":
    main()
