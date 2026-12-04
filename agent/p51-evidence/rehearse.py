"""Exercise reviewer intake with public evidence and synthetic, temporary labels."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.audit_eval_numbers import audit
from agent.claim_verification import LEGACY, trace_artifacts, trace_measurements
from agent.eval_freeze import FreezeError, Label, commitment, verify_commitment, write_commitment
from agent.evaluate_answers import evaluate
from agent.evidence import EvidenceCatalog, LAPTOP_COHORT, NATIVE_WINDOWS, NATIVE_WSL, RunRequest
from agent.reviewer_preflight import preflight
from agent.runtime_tools import dispatch


def fixture(catalog):
    cases, labels = [], []

    def add(*, cohort=None, outcome="answered", **fields):
        case_id = f"rehearsal-{len(cases)+1:02}"
        cases.append({"id":case_id,"question":f"Reviewer intake rehearsal {case_id}",
                      "leakage_groups":[f"template:{case_id}","experiment:synthetic-rehearsal"],
                      "cohort":cohort,"required_sources":["experiment"] if outcome != "insufficient_evidence" else []})
        labels.append({"id":case_id,"outcome":outcome,"reviewer_checks":["Verify the rehearsal witness."],**fields})

    runs = catalog.list_runs()
    for cohort in (NATIVE_WINDOWS,NATIVE_WSL):
        for dtype in ("fp32","fp16"):
            rows = sorted((row for row in runs if row["cohort"] == cohort and row["mode"] == "eager"
                           and row["case"].endswith("-"+dtype)),key=lambda row:row["id"])
            count = 8 if (cohort,dtype) == (NATIVE_WSL,"fp16") else 9
            for i,row in enumerate(rows[:count]):
                run_id = row["id"]
                samples = catalog.get_run_config(RunRequest(run_id=run_id))["native_timing"]
                clock, percentile, ordinal = ("gpu" if i%2 == 0 else "wall"), ("p50" if i%3 == 1 else "p95"), i%2
                add(cohort=cohort,source_ids=[row["files"][name] for name in ("metadata.json","raw.csv","summary.csv")],
                    native_timings=[{"run_id":run_id,"basis":"gpu_event" if clock == "gpu" else "synchronized_wall",
                                     "percentile":percentile,"unit":"ms","round":ordinal,
                                     "value":samples[ordinal][f"{clock}_{percentile}_ms"]}])

    target = {"cohort":LAPTOP_COHORT,"case":"encoder-b1-s512","warmup":100,"field":"relative_change_percent",
              "value":"0.000000000000000","denominator_ms":"1.000000000000000","unit":"%"}
    provisional = Label(id="comparison",outcome="answered",source_ids=["placeholder"],numbers=[target],
                        reviewer_checks=["Verify registered process medians."])
    _, conditions = audit(catalog,[provisional])
    add(cohort=LAPTOP_COHORT,numbers=[provisional.numbers[0].model_dump()],
        source_ids=[row["source_id"] for rows in conditions[0]["inputs"].values() for row in rows])

    captures = sorted(row["id"] for row in runs if row["cohort"] == NATIVE_WSL and row["mode"] == "profile")
    for index,run_id in enumerate(captures):
        trace = dispatch(catalog,None,"summarize_trace",{"run_id":run_id})
        metrics,digest = trace_measurements(trace.data)
        fields = {"cohort":NATIVE_WSL,"source_ids":[f"{run_id}/{name}" for name in trace_artifacts(run_id)],
                  "exact_trace_fields":True,"trace_numbers":[{"run_id":run_id,**metric} for metric in metrics]}
        if index == 1:
            fields.update(outcome="partial_answer",trace_refusal={"run_id":run_id,"missing_metrics":["kernel_union_us"],
                                                                  "original_trace_sha256":digest})
        add(**fields)
    failed = next(row for row in runs if row["cohort"] == NATIVE_WINDOWS and row["mode"] == "profile")
    add(cohort=NATIVE_WINDOWS,outcome="insufficient_evidence",source_ids=[failed["files"]["metadata.json"]],
        refusal_receipts=[{"tool":"summarize_trace","error":"evidence_unavailable","arguments":{"run_id":[failed["id"]]}}])
    native_ids = {row["cohort"]:row["id"] for row in runs if row["cohort"] in (NATIVE_WINDOWS,NATIVE_WSL) and row["mode"] == "eager"}
    add(outcome="insufficient_evidence",
        refusal_receipts=[{"tool":"compare_runs","error":"config_conflict",
                           "arguments":{"baseline_id":[native_ids[NATIVE_WINDOWS]],"treatment_id":[native_ids[NATIVE_WSL]]}}])
    return cases,labels,runs


def run(root, prepared, workdir):
    catalog = EvidenceCatalog(root,root/"evidence.sqlite")
    cases,good,runs = fixture(catalog)
    if len(cases) != 40:
        raise ValueError("Rehearsal requires forty synthetic cases")
    workdir.mkdir()
    questions,labels = workdir/"questions.json",workdir/"labels.json"
    write_json(questions,cases)
    write_json(labels,good)
    dev_q,dev_l = prepared/"development/questions.json",prepared/"development/labels.json"
    config,rubric = prepared/"evaluation-config.json",prepared/"rubric.md"
    freeze = workdir/"pass.freeze.json"
    with patch("agent.release_preflight.model_and_config",side_effect=AssertionError("Unexpected model access")):
        passed = preflight(root,prepared,questions,labels,workdir/"pass.report.json",freeze=freeze)
        if not passed["ready"] or passed["overlap"]["flags"]:
            raise ValueError("Clean rehearsal was rejected or needs manual overlap review")
        verify_commitment(freeze.read_bytes(),commitment(dev_q,dev_l,questions,labels,config,rubric))

        bad = deepcopy(good)
        bad[0]["native_timings"][0]["basis"] = "synchronized_wall"
        bad[1]["native_timings"][0]["value"] += 1
        bad[2]["source_ids"].append("unregistered/rehearsal.json")
        bad[3]["source_ids"].append(good[18]["source_ids"][0])
        bad[4]["source_ids"].remove(bad[4]["source_ids"][1])
        old = next(row for row in runs if row["cohort"] == LEGACY and row["mode"] == "profile")
        bad[5]["source_ids"].append(old["files"]["kernels.json"])
        bad[35]["numbers"][0]["denominator_ms"] = "123.000000000000000"
        bad[37]["trace_refusal"]["original_trace_sha256"] = "0"*64
        bad[38]["refusal_receipts"][0]["error"] = "unknown_run"
        dirty = {**bad[35]["numbers"][0],"case":"ffn-b1-s128"}
        bad[34]["numbers"] = [dirty]
        cases[34]["cohort"] = LAPTOP_COHORT
        questions,labels = workdir/"fault-questions.json",workdir/"fault-labels.json"
        write_json(questions,cases)
        write_json(labels,bad)
        reject_freeze = workdir/"reject.freeze.json"
        rejected = preflight(root,prepared,questions,labels,workdir/"reject.report.json",freeze=reject_freeze)
        by_case = {row["case_id"]:set(row["issues"]) for row in rejected["case_checks"]}
        expected = {0:"native_timing_mismatch",1:"native_timing_mismatch",2:"unavailable_reference",
                    3:"reference_scope_mismatch",4:"numeric_proof_not_labeled",5:"reference_scope_mismatch",
                    34:"comparison_condition_unavailable",35:"comparison_value_mismatch",
                    37:"trace_gap_unverified",38:"refusal_receipt_unreproduced"}
        if (rejected["ready"] or reject_freeze.exists() or rejected["blocked_cases"] != len(expected)
            or not rejected["overlap"]["blocked_pairs"]
            or any(issue not in by_case[bad[index]["id"]] for index,issue in expected.items())):
            raise ValueError("Rehearsal faults did not trigger their expected checks")

    questions,labels = workdir/"legacy-questions.json",workdir/"legacy-labels.json"
    write_json(questions,[cases[0]])
    write_json(labels,[bad[0]])
    legacy = workdir/"hash-only.freeze.json"
    write_commitment(legacy,commitment(dev_q,dev_l,questions,labels,config,rubric))
    candidate = json.loads(config.read_bytes())
    args = SimpleNamespace(root=root,db=root/"evidence.sqlite",corpus=root/"corpus.sqlite",
                           questions=questions,labels=labels,split="holdout",manifest=legacy,rubric=rubric,
                           dev_questions=dev_q,dev_labels=dev_l,output=workdir/"invalid-run",arms=candidate["arms"])
    try:
        evaluate(args,None,candidate,None)
    except FreezeError as exc:
        if not str(exc).startswith("Holdout labels failed evidence checks") or args.output.exists():
            raise
    else:
        raise ValueError("Runtime accepted a hash-only freeze with invalid evidence labels")

    return {"synthetic_cases":passed["holdout_cases"],"ready":passed["ready"],
            "freeze_verified":True,"faults_rejected":rejected["blocked_cases"],
            "fault_types":sorted(set(expected.values()) | {"registered_evidence_overlap"}),
            "blocked_cross_split_pairs":rejected["overlap"]["blocked_pairs"],
            "hash_only_invalid_freeze_rejected_before_output":True,"model_generations":0,"independent_cases":0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","prepared","workdir","summary"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    result = run(args.root,args.prepared,args.workdir)
    write_json(args.summary,result)
    print(json.dumps(result,sort_keys=True))


if __name__ == "__main__":
    main()
