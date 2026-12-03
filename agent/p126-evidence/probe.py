"""Verify protocol selection, wrong-cohort rejection and RTX 3090 batch discovery."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.claim_verification import CONTROLLED, LEGACY
from agent.cohort_scope_probe import csv_median
from agent.demo import make_request
from agent.eval_freeze import Case, Label
from agent.evaluate_answers import RELEASE_AGENT, run_case, score
from agent.evidence import EvidenceCatalog
from agent.model_outage_probe import service
from agent.model_retry_probe import model_fixture
from agent.observability import ReplayError, replay
from agent.ollama_local import Ollama
from agent.registered_receipts import RegisteredReceiptReplay
from agent.runtime import ToolTransport
from agent.runtime_tools import dispatch, failure


PAIR_QUESTION = "compare encoder B1/S128 FP16 eager and CUDA Graph GPU Event P50 at warmup 100."
CASES = (
    ("alias-p00", "In P00, " + PAIR_QUESTION, None, CONTROLLED, "encoder-b1-s128-fp16"),
    ("alias-legacy-zh", "旧协议下比较 encoder B1/S128 FP16 eager 和 CUDA Graph 的 GPU Event P50，100 次预热。",
     None, LEGACY, "encoder-b1-s128-fp16"),
    ("alias-p00-conflict", "In P00, " + PAIR_QUESTION, LEGACY, None, "encoder-b1-s128-fp16"),
    ("device-two-batches", "For RTX 3090, " + PAIR_QUESTION, None, None, "encoder-b1-s128-fp16"),
    ("device-single-batch", "For RTX 3090, compare FFN B1/S128 FP32 eager and CUDA Graph GPU Event P50 at warmup 100.",
     None, LEGACY, "ffn-b1-s128"),
)


class SelectVerified:
    def chat(self, messages, tools, timeout):
        message = messages[-1]["content"]
        prefix = "Candidate data: "
        assert tools == [] and prefix in message, "A scoped comparison attempted autonomous model lookup"
        candidates = json.loads(message.split(prefix, 1)[1])
        return {"message": {"role": "assistant", "content": json.dumps({"status": "answered", "selected": list(candidates)})},
                "prompt_eval_count": 0, "eval_count": 0}


def gold(catalog, name, expected, shape):
    if expected is None:
        check = ("Check the conflict between requested protocol and supplied cohort." if name.endswith("conflict")
                 else "Confirm two matching registered protocol batches and ask for a choice without computing a ratio.")
        return Label(id=name, outcome="insufficient_evidence", reviewer_checks=[check])
    rows = catalog.list_runs()
    ids = {row["mode"]: row["id"] for row in rows if row["cohort"] == expected and
           (row["case"], row["warmup"], row["repetition"]) == (shape, 100, 0) and row["mode"] in {"eager", "graph"}}
    reply = dispatch(catalog, None, "compare_runs", {"baseline_id": ids["eager"], "treatment_id": ids["graph"]})
    assert reply.status == "ok"
    left, right = (csv_median(catalog, reply.data[group]["processes"]) for group in ("baseline", "treatment"))
    numbers = []
    for field, value in (("baseline_p50", left), ("treatment_p50", right), ("relative_change_percent", 100*(right-left)/left)):
        is_ratio = field == "relative_change_percent"
        target = {"field": field, "value": f"{value:.15f}", "unit": "%" if is_ratio else "ms",
                  "cohort": expected, "case": shape, "warmup": 100}
        if is_ratio:
            target["denominator_ms"] = f"{left:.15f}"
        numbers.append(target)
    return Label(id=name, outcome="answered", numbers=numbers,
                 source_ids=sorted(row.source_id for row in reply.sources),
                 reviewer_checks=["Recompute per-process P50 and the group medians, then verify the eager denominator."])


def compare(name, result, label):
    answer = result["answer"]
    claims = answer["claims"]
    comparisons = [row for row in result["trace"] if row.get("name") == "compare_runs"]
    returned = sorted({row["claim"]["cohort"] for row in claims if "cohort" in row["claim"]})
    markers = [row["code"] for row in result["trace"] if row["event"] == "answer_check"]
    if name == "device-two-batches":
        proof = answer.get("refusal_evidence") or {}
        passes = (result["stop_reason"] == "insufficient_evidence" and not claims and not comparisons
                  and {row["cohort"] for row in proof.get("candidates", [])} == {LEGACY, CONTROLLED})
    elif name == "alias-p00-conflict":
        passes = result["stop_reason"] == "insufficient_evidence" and not claims and markers == ["requested_cohort_conflict"]
    else:
        checked = score(label, result)
        passes = (checked["deterministic_gate"] and returned == [label.numbers[0].cohort]
                  and len(comparisons) == 1 and comparisons[0]["result"]["status"] == "ok")
    return {"passed": passes, "stop_reason": result["stop_reason"], "qualified_cohorts": returned,
            "tool_calls": result["tool_calls"], "model_calls": sum(row["event"] in {"model", "model_error"} for row in result["trace"])}


def verify_http(root, records, cases, reports):
    with TemporaryDirectory(prefix="profiler-batch-alias-", ignore_cleanup_errors=True) as scratch, model_fixture(
        select_all_candidates=True
    ) as (model_port, state):
        state["mode"] = "ready"
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15, trust_env=False) as client, service(
            REPO, Path(scratch), client, port, None, model_port, root, root / "evidence.sqlite", root / "corpus.sqlite",
            options=("--model-port", str(model_port)),
        ):
            token = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = f"Bearer {token}"
            for case, label in cases:
                _, result, events = make_request(client, case.id, {"question": case.question, "cohort": case.cohort,
                                                                    "required_sources": case.required_sources})
                assert compare(case.id, result, label) == reports[case.id]
                assert result["answer"] == records[case.id]["result"]["answer"]
                assert events[0]["kind"] == "created" and events[-1]["kind"] == "finished"
                records[case.id]["http"] = {"result": result, "events": events}


def verify_incomplete_rosters(transport, case):
    class InterruptedRoster:
        def __init__(self, truncated):
            self.truncated = truncated

        def invoke(self, name, arguments, timeout):
            if name == "list_runs" and arguments["cohort"] == CONTROLLED:
                if not self.truncated:
                    return failure("tool_timeout", "Injected registry timeout")
                result = transport.invoke(name, arguments, timeout)
                return result.model_copy(update={"data": {**result.data, "runs": result.data["runs"][:-1]}})
            return transport.invoke(name, arguments, timeout)

    for truncated in (True, False):
        result = run_case(case, RELEASE_AGENT, SelectVerified(), InterruptedRoster(truncated), None)
        expected = "insufficient_evidence" if truncated else "tool_timeout"
        assert result["stop_reason"] == expected and not result["answer"].get("refusal_evidence")
        assert [event["name"] for event in result["trace"] if event["event"] == "tool"] == ["list_runs", "list_runs"]


def exercise(root, *, observe_baseline, live, http):
    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    model = Ollama(output_tokens=850) if live or observe_baseline else SelectVerified()
    identity = model.admit(8) if live or observe_baseline else None
    catalog, transport = EvidenceCatalog(root, db), ToolTransport(root, db, corpus)
    registered = RegisteredReceiptReplay(root, db=db, corpus=corpus)
    reports, raw, cases = {}, {}, []
    for name, question, supplied, expected, shape in CASES:
        case = Case(id=name, question=question, cohort=supplied,
                    leakage_groups=["template:batch-alias-and-discovery", "experiment:3090-legacy-p00-comparison"])
        label = gold(catalog, name, expected, shape)
        result = run_case(case, RELEASE_AGENT, model, transport, None)
        reports[name] = compare(name, result, label)
        raw[name] = {"result": result, "label": label.model_dump(exclude_defaults=True)}
        cases.append((case, label))
        if not observe_baseline:
            assert reports[name]["passed"], (name, reports[name], result["answer"])
            replay(result, require_references=True)
            recovered = registered.audit(row for row in result["trace"] if row["event"] == "tool")
            assert recovered["matched_tool_receipts"] == result["tool_calls"]
    if not observe_baseline:
        altered = deepcopy(raw["device-two-batches"]["result"])
        altered["answer"]["refusal_evidence"]["candidates"][0]["cohort"] = "other"
        try:
            replay(altered, require_references=True)
        except ReplayError:
            pass
        else:
            raise AssertionError("A mutated batch choice passed receipt replay")
        verify_incomplete_rosters(transport, next(case for case, _ in cases if case.id == "device-two-batches"))
    if http:
        verify_http(root, raw, cases, reports)
    return {"cases": reports, "passed": sum(row["passed"] for row in reports.values()), "new_gpu_samples": 0,
            "http_sse_cases": len(cases) if http else 0}, {"cases": raw, "model": identity}, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "output", "raw-output", "bundle"):
        parser.add_argument("--" + field, type=Path, required=field in {"root", "output"})
    parser.add_argument("--before-live", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--service", action="store_true")
    args = parser.parse_args()
    if (args.live or args.before_live) and args.service:
        parser.error("Run the model and HTTP cases independently")
    report, records, cases = exercise(args.root.resolve(strict=True), observe_baseline=args.before_live,
                                      live=args.live, http=args.service)
    if args.raw_output:
        write_json(args.raw_output, records)
    if args.bundle:
        args.bundle.mkdir(parents=True, exist_ok=True)
        public = [(case, label) for case, label in cases if case.id != "alias-p00-conflict"]
        for name, items in (("questions", (case for case, _ in public)), ("labels", (label for _, label in public))):
            write_json(args.bundle / f"{name}.json", [item.model_dump(exclude_defaults=True) for item in items])
    write_json(args.output, report)


if __name__ == "__main__":
    main()
