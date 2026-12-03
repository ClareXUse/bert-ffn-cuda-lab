"""Check rebuild parity for frozen configuration and representative tool receipts."""

import argparse
from hashlib import sha256
from pathlib import Path

from .assemble_development import write_json
from .claim_verification import CONTROLLED, LEGACY
from .evaluate_answers import dump, model_and_config
from .evaluation_snapshot import encode
from .evidence import EvidenceCatalog
from .runtime_tools import dispatch
from .tasks import source_snapshot

EAGER = f"{CONTROLLED}/003-encoder-b1-s128-fp16-eager-w100-p0"
GRAPH = f"{CONTROLLED}/002-encoder-b1-s128-fp16-graph-w100-p0"
OLD_EAGER = f"{LEGACY}/010-encoder-b1-s128-fp16-eager-w100-p2"
OLD_GRAPH = f"{LEGACY}/002-encoder-b1-s128-fp16-graph-w100-p2"
TRACE = f"{LEGACY}/046-encoder-b1-s512-profile-w100-p0"
DOC = {"query": "cudaGraphLaunch Why CUDA Graphs", "version": "2.7", "kind": "official_docs"}
PROBES = (
    ("list_runs", {"cohort": CONTROLLED, "shape": "encoder-b1-s128", "warmup": 100}, None),
    ("get_run_config", {"run_id": EAGER}, None),
    ("get_run_config", {"run_id": GRAPH}, None),
    ("compare_runs", {"baseline_id": EAGER, "treatment_id": GRAPH}, None),
    ("compare_runs", {"baseline_id": OLD_EAGER, "treatment_id": OLD_GRAPH}, None),
    ("compare_runs", {"baseline_id": OLD_EAGER, "treatment_id": GRAPH}, "config_conflict"),
    ("summarize_trace", {"run_id": TRACE}, None),
    ("summarize_trace", {"run_id": EAGER}, "evidence_unavailable"),
    ("get_evidence", {"evidence_id": EAGER + "/metadata.json"}, None),
    ("search_docs", DOC, None),
    ("search_docs", {**DOC, "version": "2.5"}, "source_version_missing"),
    ("search_code", {"run_id": GRAPH, "query": "formal_warmup sampling", "file": "scripts/timing_protocol.py"}, None),
)


def audit(roots, agent_arm, workflow_arm="workflow"):
    arms = ["rag", workflow_arm, agent_arm]
    reference = None
    observations = []
    for root in roots:
        workspace = (root, root / "evidence.sqlite", root / "corpus.sqlite")
        _, config = model_and_config(*workspace, arms)
        catalog = EvidenceCatalog(*workspace[:2])
        receipts = []
        for name, arguments, expected_error in PROBES:
            result = dispatch(catalog, workspace[2], name, arguments)
            error = result.error.code if result.error else None
            if error != expected_error:
                raise ValueError(f"Unexpected {name} result in {root.name}: {error}")
            receipts.append({"tool": name, "arguments": arguments, "status": result.status, "error": error,
                             "sha256": sha256(encode(result.model_dump(mode="json"))).hexdigest()})
        if reference is not None and reference != (config, receipts):
            raise ValueError(f"Rebuilt configuration or tool receipts differ for {root.name}")
        reference = (config, receipts)
        observations.append({"workspace": root.name, "byte_snapshot": source_snapshot(*workspace),
                             "portable_snapshot": config["source_snapshot"],
                             "evidence_sqlite_sha256": sha256(workspace[1].read_bytes()).hexdigest(),
                             "corpus_sqlite_sha256": sha256(workspace[2].read_bytes()).hexdigest()})
    return reference[0], {"workspaces": observations, "matching_tool_receipts": reference[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--agent-arm", choices=("agent_grounded", "agent_docs_recovery", "agent_bound_comparisons", "agent_trace_documents"), default="agent_grounded")
    parser.add_argument("--workflow-arm", choices=("workflow", "workflow_registered"), default="workflow")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--write-config", type=Path, required=True)
    args = parser.parse_args()
    if len({root.resolve() for root in args.root}) < 2 or args.write_config.exists() or args.output.exists():
        parser.error("Choose multiple rebuilt workspaces and unused output paths")
    config, report = audit(args.root, args.agent_arm, args.workflow_arm)
    dump(args.write_config, config)
    report["configuration_sha256"] = sha256(args.write_config.read_bytes()).hexdigest()
    write_json(args.output, report)
    print(f"Matched {len(report['matching_tool_receipts'])} receipts across {len(args.root)} workspaces.")


if __name__ == "__main__":
    main()
