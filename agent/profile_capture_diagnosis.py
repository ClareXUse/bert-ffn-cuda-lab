"""Join a registered Windows capture failure with its upstream PyTorch build conditions."""

import re

from .claim_verification import WINDOWS_PROFILE_RUN, VerifyClaims, render
from .evidence import NATIVE_WINDOWS
from .joint_evidence import arguments, verified_options
from .scoped_evidence import RUN_ID
from .trace_documents import requested_document_versions

PROFILE_DIAGNOSED = "native_windows_profile_diagnosed"
PROFILE_DIAGNOSIS_ORIGIN = "profile_capture_diagnosis"
INTENT = re.compile(r"\bwhy\b|\bcause\b|\bexplain\b|\bcupti\b|\bkineto\b|为何|为什么|原因|解释", re.I)
CAPTURE = re.compile(r"\b(?:cuda kernel events?|profiler|trace|capture)\b|采集|跟踪|CUDA\s*事件", re.I)
DEVICE = re.compile(r"\brtx\s*3090\b", re.I)


def profile_diagnosis(question, cohort, version, sources, allowed):
    sources = set(sources)
    versions = requested_document_versions(question, sources)
    if (cohort not in {None, NATIVE_WINDOWS} or version not in {None, "2.5.1"}
            or versions not in {(), ("2.5.1",)} or sources not in (set(), {"experiment", "official_docs"})
            or not {"get_run_config", "search_docs"} <= allowed
            or not (INTENT.search(question) and CAPTURE.search(question))):
        return False
    named = set(RUN_ID.findall(question.casefold()))
    return named == {WINDOWS_PROFILE_RUN} or (not named and cohort == NATIVE_WINDOWS and bool(DEVICE.search(question)))


def profile_diagnosis_calls():
    lookups = (("get_run_config", {"run_id": WINDOWS_PROFILE_RUN}),
               ("search_docs", {"query": "MSVC USE_KINETO USE_CUDA LIBKINETO_NOCUPTI CUPTI Windows build",
                                "version": "2.5.1", "kind": "official_docs", "limit": 3}))
    return [{"function": {"name": name, "arguments": args}, "origin": PROFILE_DIAGNOSIS_ORIGIN}
            for name, args in lookups]


def profile_diagnosis_answer(trace, verifier):
    if len(trace) != 2:
        return None
    for row, call in zip(trace, profile_diagnosis_calls(), strict=True):
        expected = call["function"]
        if (row.get("event") != "tool" or row.get("origin") != PROFILE_DIAGNOSIS_ORIGIN
                or row.get("name") != expected["name"] or arguments(row) != expected["arguments"]
                or row["arguments"] != expected["arguments"]):
            return None
    capture, upstream = trace
    if capture["result"]["status"] != "ok":
        return None
    observation = verified_options([{"kind":"profile_capture", "receipt":capture["receipt"],
                                    "run_id":WINDOWS_PROFILE_RUN, "citations":capture["reference_ids"]}], verifier)
    if not observation:
        return None
    build = []
    if upstream["result"]["status"] == "ok":
        for citation in upstream["reference_ids"]:
            build = verified_options([{"kind":"documentation", "version":"2.5.1",
                                       "fact":"profiler_msvc_cupti", "citations":[citation]}], verifier)
            if build:
                break
    elif upstream["result"]["error"]["code"] not in {"source_version_missing", "no_match"}:
        return None
    answer = render("answered" if build else "partial_answer", [*observation, *build])
    answer["profile_diagnosis"] = {"run_id":WINDOWS_PROFILE_RUN, "capture_trace_index":0,
                                   "build_trace_index":1, "build_verified":bool(build)}
    if build:
        answer["answer"] += "\n该构建限制与采集结果一致。所安装二进制的具体编译选项仍需从构建产物核实。"
    else:
        answer["answer"] += "\n缺少可核验的 PyTorch 2.5.1 构建源码片段，当前可确认采集结果。"
    return answer


def replay_profile_diagnosis(result, sources):
    trace = result["trace"]
    if (result.get("claim_verification") is not True
            or trace[-1] != {"event":"answer_check", "code":PROFILE_DIAGNOSED}
            or not profile_diagnosis(result["question"], result["cohort"], result["document_version"],
                                     result["required_sources"], {"get_run_config", "search_docs"})):
        return False
    evidence = {key: {field: value for field, value in row.items() if field != "id"} for key, row in sources.items()}
    expected = profile_diagnosis_answer(trace[:-1], VerifyClaims(evidence, trace[:-1], cohort=result["cohort"],
                                                               docs_version=result["document_version"]))
    actual = {key: value for key, value in result["answer"].items() if key != "references"}
    proof = actual.get("profile_diagnosis", {})
    return (expected == actual and expected["status"] == result["stop_reason"]
            and type(proof.get("build_verified")) is bool
            and all(type(proof.get(key)) is int for key in ("capture_trace_index", "build_trace_index")))
