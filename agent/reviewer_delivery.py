"""Build and verify the complete public reviewer package from one checkout."""

import argparse
import json
from pathlib import Path
from sqlite3 import DatabaseError
import subprocess
import sys
from zipfile import BadZipFile

from httpx import HTTPError

from .assemble_development import write_json
from .evidence import EvidenceError
from .release_preflight import REPO
from .review_packet import seal, verify
from .review_scoped_diagnostics import DIAGNOSTICS
from .review_task_exports import DIRECTORY as PORTABLE_TASK_DIRECTORY
from .reviewer_preview import preview


PROBES = (
    ("session_fairness_probe", "session-dispatch.json"),
    ("trace_wording_probe", "trace-wording.json"),
    ("native_timing_probe", "native-timing.json"),
    ("attribution_probe", "attribution.json"),
    ("readiness_probe", "readiness.json"),
    ("model_retry_probe", "model-retry.json"),
    ("sse_admission_probe", "sse-admission.json"),
    ("model_isolation_probe", "model-isolation.json"),
    ("laptop_native_probe", "laptop-native.json"),
)
RECOVERY_PROBES = (
    ("p92-evidence.probe", "store-reappearance.json", "durable-store-recovery.json"),
    ("p93-evidence.probe", "task-client-recovery.json", "durable-client-recovery.json"),
)
PORTABLE_TASK_PROBES = (
    ("p108-evidence.probe", "task-evidence-export.json"),
    ("p109-evidence.probe", "task-failure-export.json"),
)


def checkout_commit():
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, timeout=20)
    if status:
        raise ValueError("Use a checkout with clean tracked files to seal evidence against its commit")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, timeout=10, text=True).strip()


def build(output, *, evidence=None, doc_cache=None):
    commit = checkout_commit()
    output = output.resolve()
    preview(output, evidence=evidence, doc_cache=doc_cache)
    root = evidence.resolve() if evidence is not None else output / "evidence"
    for module, destination in PROBES:
        subprocess.run([sys.executable, "-m", "agent." + module, "--root", str(root),
                        "--output", str(output / destination)], cwd=REPO, check=True, timeout=180)
    for module, summary, raw in RECOVERY_PROBES:
        subprocess.run([sys.executable, "-m", "agent." + module, "--root", str(root),
                        "--output", str(output / summary), "--audit-output", str(output / raw)],
                       cwd=REPO, check=True, timeout=60)
    bundles = output / PORTABLE_TASK_DIRECTORY
    bundles.mkdir()
    for module, summary in PORTABLE_TASK_PROBES:
        subprocess.run([sys.executable, "-m", "agent." + module, "--root", str(root),
                        "--output", str(output / summary), "--bundle-dir", str(bundles)],
                       cwd=REPO, check=True, timeout=150)
    for pin, summary, receipts in DIAGNOSTICS.values():
        subprocess.run([sys.executable, "-m", f"agent.{pin}-evidence.probe", "--root", str(root),
                        "--service", "--output", str(output / summary), "--raw-output", str(output / receipts)],
                       cwd=REPO, check=True, timeout=90)
    if checkout_commit() != commit:
        raise ValueError("The checkout changed during evidence collection")
    packet = output / "profiler-review-packet.zip"
    receipt = seal(output, packet, commit, evidence=root)
    verified = verify(packet, receipt["archive_sha256"], expected_commit=commit)
    if verified != receipt:
        raise ValueError("The sealed packet did not replay to the same results")
    write_json(output / "packet-verification.json", verified)
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--evidence", type=Path, help="Existing prepared evidence that matches this checkout")
    inputs.add_argument("--doc-cache", type=Path, help="Rebuild evidence from verified cached documentation")
    args = parser.parse_args()
    try:
        result = build(args.output, evidence=args.evidence, doc_cache=args.doc_cache)
    except (OSError, ValueError, RuntimeError, KeyError, HTTPError, EvidenceError, DatabaseError, BadZipFile,
            subprocess.SubprocessError) as exc:
        parser.exit(2, f"Review delivery failed: {exc}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
