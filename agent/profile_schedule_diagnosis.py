"""Bind a historical Profiler schedule to exact-version source and preserve capture uncertainty."""

from dataclasses import dataclass
import re

from .claim_verification import VerifyClaims, render
from .evaluation_snapshot import encode
from .joint_evidence import arguments, verified_options
from .trace_documents import FIXED_DOCUMENT_QUERY, SOURCE_RESTRICTION, requested_document_versions


VERSION = "1.11.0"
SCHEDULE_ORIGIN = "profile_schedule_diagnosis"
SCHEDULE_CHECKED = "profile_schedule_checked"
PARAMETER_NAME = r"\b(wait|warmup|active|skip_first|repeat)\s*="
PARAMETER = re.compile(PARAMETER_NAME + r"\s*([0-9]{1,6})(?=$|[\s,，、;；)\]。]|\.(?![0-9]))", re.I)
CAUSE = re.compile(r"\b(?:why|cause|explain|diagnos\w*)\b|原因|为何|为什么|解释|诊断", re.I)
CAPTURE_GAP = re.compile(r"\b(?:clipp?\w*|truncat\w*|cut(?:s)? off|end(?:s|ed)? before|"
                         r"missing\s+(?:gpu\s+)?kernels?)\b|截断|提前结束|少了[^。]{0,10}内核", re.I)
CAPTURE = re.compile(r"\b(?:profiler|trace|profiling|capture)\b|采集|跟踪", re.I)
LOOKUPS = (
    ("profiler schedule wait warmup active step record and save next profiling step",
     ("profiler_schedule_steps", "profiler_step_boundary", "profiler_trace_ready")),
    ("autograd use_cuda synchronize shutdown disable profiler Kineto prepare_trace initialization zero index step_num",
     ("profiler_step_initialization", "profiler_autograd_handoff", "profiler_autograd_cuda_synchronize")),
)


@dataclass(frozen=True)
class ProfileSchedule:
    wait: int
    warmup: int
    active: int
    skip_first: int
    repeat: int

    def calls(self):
        return [{"function": {"name": "search_docs", "arguments": {"query": query, "version": VERSION,
                                                                   "kind": "official_docs", "limit": len(facts)}},
                 "origin": SCHEDULE_ORIGIN} for query, facts in LOOKUPS]

    def first_recording(self):
        first = self.skip_first + self.wait + self.warmup
        last = first + self.active - 1
        return {"first_active_step": first, "last_active_step": last, "next_step_after_active": last + 1}

    def answer(self, trace, verifier):
        calls = self.calls()
        if not trace or len(trace) > len(calls):
            return None
        for row, call in zip(trace, calls):
            expected = call["function"]["arguments"]
            if (row.get("event") != "tool" or row.get("origin") != SCHEDULE_ORIGIN or row.get("name") != "search_docs"
                    or row["arguments"] != expected or arguments(row) != expected):
                return None
        first = trace[0]["result"]
        if len(trace) == 1 and first["status"] == "error" and first["error"]["code"] == "source_version_missing":
            answer = render("insufficient_evidence", [])
            answer["answer"] = "资料库未登记 PyTorch 1.11.0 的源码片段，无法按该版本核对采集边界。"
            answer["refusal_evidence"] = {"code": "source_version_missing", "tool": "search_docs",
                                           "trace_index": 0, "version": VERSION, "kind": "official_docs"}
            return answer
        if len(trace) != len(calls) or any(row["result"]["status"] != "ok" for row in trace):
            return None

        claims = []
        for row, (_, facts) in zip(trace, LOOKUPS, strict=True):
            for fact in facts:
                for citation in row["reference_ids"]:
                    checked = verified_options([{"kind": "documentation", "fact": fact, "version": VERSION,
                                                 "citations": [citation]}], verifier)
                    if checked:
                        claims.extend(checked)
                        break
                else:
                    return None
        steps = self.first_recording()
        answer = render("partial_answer", claims)
        answer["profile_schedule"] = {"version": VERSION, "parameters": vars(self), **steps,
                                      "capture_cause": "requires_original_trace_and_runtime_configuration"}
        first, last = steps["first_active_step"], steps["last_active_step"]
        interval = f"第 {first} 步" if first == last else f"第 {first} 至第 {last} 步"
        answer["answer"] += (
            f"\n按题述参数推算，从 0 编号的首个活动区间为{interval}，"
            f"进入第 {steps['next_step_after_active']} 步时结束上一周期。"
            "\n实际截断原因仍需用原始 Trace、当次构建与实际活动配置核对。"
            "请对齐 ProfilerStep、主机提交及 GPU kernel 的时间线，确认缺失出现在采集、导出还是显示环节。"
        )
        return answer


def profile_schedule(question, cohort, version, sources, allowed):
    if (cohort is not None or set(sources) - {"official_docs"} or "search_docs" not in allowed
            or SOURCE_RESTRICTION.search(question) or FIXED_DOCUMENT_QUERY.search(question)
            or not (CAPTURE.search(question) and CAPTURE_GAP.search(question) and CAUSE.search(question))):
        return None
    mentioned = requested_document_versions(question, {"official_docs"})
    if version not in {None, VERSION} or mentioned not in {(), (VERSION,)} or not (version or mentioned):
        return None
    values = [(key.lower(), int(value)) for key, value in PARAMETER.findall(question)]
    parameters = dict(values)
    if (len(parameters) != len(values) or len(values) != len(re.findall(PARAMETER_NAME, question, re.I))
            or not {"wait", "warmup", "active"} <= parameters.keys() or not parameters["active"]):
        return None
    return ProfileSchedule(**({"skip_first": 0, "repeat": 0} | parameters))


def replay_profile_schedule(result, sources):
    trace = result["trace"]
    if (result.get("claim_verification") is not True or not trace
            or trace[-1] != {"event": "answer_check", "code": SCHEDULE_CHECKED}):
        return False
    plan = profile_schedule(result["question"], result["cohort"], result["document_version"],
                            result["required_sources"], {"search_docs"})
    if plan is None:
        return False
    evidence = {key: {field: value for field, value in row.items() if field != "id"} for key, row in sources.items()}
    expected = plan.answer(trace[:-1], VerifyClaims(evidence, trace[:-1], docs_version=VERSION))
    actual = {key: value for key, value in result["answer"].items() if key != "references"}
    return (expected is not None and expected["status"] == result["stop_reason"] and encode(expected) == encode(actual))
