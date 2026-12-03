"""Exercise prose-only source scope through the production task gateway and offline verification."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import httpx
from pydantic import TypeAdapter

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.claim_verification import LEGACY
from agent.demo import DEMO_BUDGET, make_request
from agent.eval_freeze import Case, Label
from agent.evaluate_answers import EVAL_VERSION, score
from agent.model_outage_probe import service
from agent.model_retry_probe import model_fixture
from agent.observability import ReplayError, replay
from agent.runtime import inferred_source_scope
from agent.task_evidence import verify_payload
from agent.task_store import TaskSpec


def read_cases():
    source = Path(__file__).with_name("question-only")
    cases = TypeAdapter(list[Case]).validate_json((source / "questions.json").read_bytes())
    labels = {label.id: label for label in TypeAdapter(list[Label]).validate_json((source / "labels.json").read_bytes())}
    return cases, labels


def exercise(root):
    cases, labels = read_cases()
    first, _, third = cases
    zh = "请比较 P00 Encoder B1/S128 FP16 eager 和 CUDA Graph 的 GPU Event P50，100 次预热。核对登记源码中的准备与采样顺序，并用 PyTorch 2.7 官方文档说明 Graph replay 的提交机制。"
    inputs = [(case.id, {"question": case.question}) for case in cases]
    inputs += [("p00-question-zh", {"question": zh}),
               ("cohort-conflict", {"question": first.question, "cohort": LEGACY}),
               ("version-conflict", {"question": third.question, "docs_version": "2.7"})]
    labels["p00-question-zh"] = labels[first.id].model_copy(update={"id": "p00-question-zh"})
    reports = {}
    with TemporaryDirectory(prefix="profiler-question-scope-") as temporary, model_fixture(
        select_all_candidates=True
    ) as (upstream, state):
        state["mode"] = "ready"
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False) as client, service(
            REPO, Path(temporary), client, port, None, upstream, root, root / "evidence.sqlite",
            root / "corpus.sqlite", options=("--model-port", str(upstream)),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {token}"
            for name, settings in inputs:
                task_id, result, events = make_request(client, name, settings)
                task = client.get(f"/v1/tasks/{task_id}").raise_for_status().json()
                spec = TaskSpec.model_validate({**settings, "budget": DEMO_BUDGET}).model_dump(mode="json")
                assert task["result"] == result and events[-1]["kind"] == "finished"
                assert events[-1]["detail"] == {"status": task["status"], "reason": result["stop_reason"]}
                payload = {"task": task, "spec": spec, "events": events,
                           "event_receipt": {"count": len(events), "cursor": events[-1]["id"]}}
                audit = verify_payload(payload, root=root)
                projected = replay(result, require_references=True)
                scope = result["inferred_source_scope"]
                assert result["required_sources"] == [] and spec["required_sources"] == []
                if name in labels:
                    assert score(labels[name], result, evaluator_version=EVAL_VERSION)["deterministic_gate"], result
                    for key, value in (("cohort", "wrong-batch"), ("document_version", "99.1")):
                        tampered = deepcopy(result)
                        tampered["inferred_source_scope"][key] = value
                        try:
                            replay(tampered, require_references=True)
                        except ReplayError:
                            pass
                        else:
                            raise AssertionError(f"Changed inferred {key} passed replay")
                else:
                    field = "cohort" if name == "cohort-conflict" else "document_version"
                    assert result["trace"] == [{"event": "answer_check", "code": f"requested_{field}_conflict",
                                                "scope_receipt_version": 1}]
                reports[name] = {"terminal": task["status"], "inferred_scope": scope,
                                 "tools": result["tool_calls"], "models": projected["metrics"]["model_calls"],
                                 "registered": audit["registered_replay"]["matched_tool_receipts"],
                                 "claims": [item["claim"].get("fact", item["claim"]["kind"]) for item in result["answer"]["claims"]],
                                 "refusal_code": (result["answer"].get("refusal_evidence") or {}).get("code")}
    probes = [
        first.question.replace("P00 encoder", "P00 or Round 02 encoder"),
        first.question.replace("PyTorch 2.7", "PyTorch 2.7 or 2.6"),
        first.question.replace("Locate the relevant", "Do not use registered code. Locate the relevant"),
        third.question.replace("PyTorch 2.5", "PyTorch 2.5 or 2.7"),
    ]
    assert all(inferred_source_scope(question, ()) is None for question in probes)
    assert inferred_source_scope(first.question, {"experiment"}) is None
    assert reports[third.id]["refusal_code"] == "source_version_missing" and reports[third.id]["models"] == 0
    return {"cases": reports, "rejected_scope_mutations": 8, "non_inferences_checked": len(probes) + 1,
            "new_gpu_samples": 0, "fixture_model": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, exercise(args.root.resolve(strict=True)))


if __name__ == "__main__":
    main()
