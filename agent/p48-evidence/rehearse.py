"""Exercise the freeze boundary using public and synthetic control pairs."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.eval_freeze import FreezeError, commitment
from agent.inspect_eval_overlap import inspect
from agent.evaluate_answers import dump

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
baseline = "7519faf8274efa2cffc05b83cda9520a4c2d34b4"
prior = {}
for name in ("eval_freeze","inspect_eval_overlap"):
    module = ModuleType(f"agent._p48_old_{name}")
    module.__package__ = "agent"
    sys.modules[module.__name__] = module
    raw = subprocess.check_output(["git","show",f"{baseline}:agent/{name}.py"])
    exec(compile(raw,name,"exec"),module.__dict__)
    prior[name] = module

a = "3090-round02-20261201-01/046-encoder-b1-s512-profile-w100-p0"
b = "3090-round02-20261201-01/052-ffn-b1-s128-profile-w100-p0"
same_family = "3090-round02-20261201-01/006-encoder-b1-s512-eager-w100-p1"
digest = "cb2d11b760dfb77c0c79e9652f22d983f4aa8d558366e92d6c0d23f674b10145"
gap = lambda run: {"outcome":"insufficient_evidence","source_ids":[],
                   "trace_refusal":{"run_id":run,"missing_metrics":["sm_occupancy"],"original_trace_sha256":digest}}
run_source = lambda ref: {"source_ids":[ref]}
fact = lambda ref: {"source_ids":[ref],"facts":["cuda_graph_launch"]}
declarations = [
    ("missing_label_vs_available_trace", "Count the CUDA kernel events in the saved trace.",
     "此处可查到 SM 占用率吗？", run_source(a+"/kernels.json"), gap(a), {"registered_run","experiment_family"}),
    ("different_artifacts_same_run", "Return the interval coverage with exact units.",
     "报告绝对次数并引用运行配置。", run_source(a+"/gaps.json"),run_source(a+"/metadata.json"),
     {"registered_run","experiment_family"}),
    ("different_mode_same_family", "Count the CUDA kernel events.",
     "这里 CUDA Event 样本的尾部时延是多少？",run_source(a+"/kernels.json"),
     run_source(same_family+"/raw.csv"), {"experiment_family"}),
    ("same_trace_digest_with_reissued_id", "Does the run store measured occupancy?",
     "该 GPU Trace 中实测 SM 占用率在哪里？", gap(a),gap("reissued-cohort/009-encoder-b1-s512-profile-w100-p0"),
     {"original_trace_digest"}),
    ("translated_registered_document_fact", "Which graph replay mechanism submits work once?",
     "重放执行如何做到单次提交？",fact("source-passage-1"),fact("source-passage-2"),{"registered_document_fact"}),
    ("same_instrument_distinct_family", "Count the CUDA kernel events.",
     "跟踪中的运行窗口有多少空档？", run_source(a+"/kernels.json"),run_source(b+"/gaps.json"),set()),
    ("advisory_shared_generic_reference", "Explain the synchronization operation after completion of a registered kernel invocation.",
     "Explain the synchronization operation after completion of a registered host invocation.",
     run_source("shared-context-source"), run_source("shared-context-source"), set()),
]
records = []
with tempfile.TemporaryDirectory(prefix="profiler-overlap-rehearsal-") as scratch:
    paths = [Path(scratch)/name for name in ("dev-q","dev-l","held-q","held-l","cfg","rubric")]
    for path in paths[-2:]:
        path.write_bytes(b"rehearsal only")
    for name, left, right, dev_label, held_label, expected in declarations:
        for i, (case, text, fields) in enumerate((("dev",left,dev_label),("held",right,held_label))):
            q = {"id":case,"question":text,"leakage_groups":[f"template:{case}-{name.replace('_','-')}",f"experiment:{case}-group"]}
            l = {"id":case,"outcome":"answered","reviewer_checks":["Rehearsal only."],**fields}
            dump(paths[2*i],[q])
            dump(paths[2*i+1],[l])
        prior["eval_freeze"].commitment(*paths)
        prior_inspection = prior["inspect_eval_overlap"].inspect(*paths[:4])
        current = inspect(*paths[:4])
        blockers = {kind for row in current["flags"] for kind in row["freeze_blockers"]}
        assert blockers == expected, (name, blockers, expected)
        stayed_private = True
        try:
            commitment(*paths)
            blocked = False
        except FreezeError as exc:
            blocked = True
            stayed_private = left not in str(exc) and right not in str(exc) and a not in str(exc)
        assert blocked == bool(expected) and stayed_private
        records.append({"id":name,"previous_freeze_allowed":True,"previous_inspection_flagged":bool(prior_inspection["flags"]),
                        "current_freeze_allowed":not blocked,"current_inspection_flagged":bool(current["flags"]),
                        "blocker_types":sorted(blockers),"freeze_message_kept_inputs_private":stayed_private})
dump(args.output,{"baseline_head":baseline,"controls":records,
     "independent_holdout_cases":0,"human_ratings":0})
print([(row["id"],row["previous_inspection_flagged"],row["current_freeze_allowed"]) for row in records])
