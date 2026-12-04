"""Recognize explicit measurement requests against a registered trace view."""

from dataclasses import dataclass
import re
import unicodedata

from .claim_verification import (WINDOWS_PROFILE_RUN, ClaimError, TRACE_METRICS, VerifyClaims, render,
                                 trace_artifacts, trace_measurements)
from .evidence import NATIVE_TRACE_COHORTS
from .evaluation_snapshot import encode
from .joint_evidence import arguments, verified_options
from .native_baseline import NATIVE_TRACE_METRICS
from .scoped_evidence import ORIGIN, RUN_ID, ProfileTrace, planned, profile_trace


MEASUREMENTS = {
    "sm_occupancy": (r"\bsm occupancy\b|\b(?:achieved|warp) occupancy\b|SM\s*占用率", "SM 占用率"),
    "end_to_end_latency": (
        r"\b(?:end[- ]to[- ]end|e2e|wall[- ]clock)(?: [a-z0-9-]+){0,4} (?:latency|time)\b"
        r"|\bp(?:90|95|99) (?:(?:inference|request) )?latency\b"
        r"|端到端\s*(?:推理|请求)?\s*(?:P(?:90|95|99)\s*)?(?:延迟|时延|耗时)",
        "端到端延迟"),
    "gpu_utilization": (r"\bgpu utili[sz]ation\b|GPU\s*利用率", "GPU 利用率"),
    "gpu_power": (r"\b(?:gpu )?(?:power draw|power consumption|power in watts)\b|\bwatts\b|(?:GPU\s*)?(?:平均|峰值)?功耗",
                  "GPU 功耗"),
    "memory_bandwidth": (r"\b(?:gpu |device |dram |hbm )?memory bandwidth\b|\b(?:hbm|dram) (?:bandwidth|throughput)\b|显存带宽",
                         "显存带宽"),
    "process_attribution": (r"\b(?:background|other) (?:gpu )?process(?:es)?\b|后台\s*(?:GPU\s*)?进程",
                            "导致空档的后台进程"),
    "peak_gpu_memory": (r"\b(?:peak|maximum) (?:gpu |device |cuda )?memory\b|(?:(?:峰值|最大)显存|显存峰值)(?:用量)?",
                        "峰值显存用量"),
    "host_launch_overhead": (r"\b(?:host[- ]side )?(?:kernel |cuda )?launch overhead\b|主机侧[^，。；！？]{0,10}启动开销",
                             "主机侧 kernel 启动开销"),
}
REGISTERED_METRICS = {
    "kernel_events": r"\b(?:cuda )?kernel (?:event count|count|events?)\b|Kernel\s*事件数",
    "kernel_duration_sum_us": (
        r"\bsum of (?:cuda )?kernel durations?\b|\b(?:cumulative|total|summed) (?:cuda )?kernel duration\b"
        r"|\b(?:cuda )?kernel events?\s*,?\s+and\s+their (?:cumulative|summed|total) duration\b"
        r"|\b(?:cuda )?kernel duration sum\b|(?:kernel\s*)?持续时间(?:之和|总和)"),
    "kernel_union_us": (r"\b(?:cuda )?kernel (?:interval )?union\b"
                        r"|\bunion of (?:cuda )?kernel (?:execution )?intervals?\b|(?:Kernel\s*)?区间并集"),
    "gaps_within_kernel_span_us": (
        r"\b(?:kernel )?(?:gap time|gap duration)\b"
        r"|\buncovered time (?:inside|within) the (?:observed |first[- ]to[- ]last )?kernel span\b"
        r"|\btime (?:inside|within) the (?:observed |first[- ]to[- ]last )?kernel span (?:had|with) no kernel activity\b"
        r"|首尾\s*Kernel\s*时间窗内的空档|空档(?:时间|时长)"
        r"|没有\s*Kernel\s*活动"),
}
_PATTERNS = {**REGISTERED_METRICS, **{key: item[0] for key, item in MEASUREMENTS.items()}}
PATTERNS = {key: re.compile(pattern, re.IGNORECASE | re.ASCII) for key, pattern in _PATTERNS.items()}
REQUEST = re.compile(
    r"\b(?:report|give|provide|quantify|calculate|measure|estimate|list|identify|name|tell me|"
    r"what (?:is|was|were)|what['’]s|how (?:much|many))\b|(?:给出|报告|量化|测出|估算|列出|识别|找出|读取|告诉我)",
    re.IGNORECASE,
)
REGISTERED_REQUEST = re.compile(r"核对|给我|有多少")
EXCLUSION = re.compile(
    r"\b(?:no|not|don['’]t|never|without|except|exclude|excluding|rather than|instead of)\b|"
    r"(?:不要|不必|无需|不用|不计|排除|而非|而不是)",
    re.IGNORECASE,
)
LIMIT = re.compile(
    r"^\s*(?:can|could|does|do|would)\s+(?:it|this|that|these|their|the (?:trace|summary|intervals|sum))\b"
    r"|^\s*(?:能否|是否|这些(?:数据|指标|区间)|该摘要能|该\s*Trace\s*能)",
    re.IGNORECASE,
)
CLAUSE = re.compile(r"([;!?。；！？\n]+|\.(?!\d))")
TAIL = re.compile(r"^\s*(?:值)?(?:是多少|有多少|是什么|为多少)")
METHOD = re.compile(r"(?:\bhow to|如何|怎样)\s*$", re.IGNORECASE)
DEFINITION = re.compile(r"\b(?:definition|meaning) of\b|定义|含义", re.IGNORECASE)
DEFINITION_TAIL = re.compile(r"^\s*(?:mean(?:s)?\b|is defined\b|的(?:定义|含义))", re.IGNORECASE)
SHORTHAND_SCOPE = re.compile(
    rf"(?:(?:for|in|from)\s+|针对\s*)?(?:the\s+)?(?:(?:saved|registered|profiler)\s+)?"
    rf"(?:trace|run|跟踪)\s*`?{RUN_ID.pattern}`?(?:\s*的)?",
    re.IGNORECASE | re.ASCII,
)
OUTPUT_REQUEST = re.compile(
    rf"(?:^|(?<=[,，:：]))\s*(?:{SHORTHAND_SCOPE.pattern}[\s,，:：]+)?"
    r"(?:(?:(?:please|kindly|only|then|(?:can|could|would) you)\s+)*"
    r"(?:record(?!\s+(?:of|contains?|includes?|shows?|states?|reports?|says?|is|was|has|indicates?)\b)"
    r"|show|return|display|retrieve)\b(?=\s)"
    r"|(?:(?:请你|请|帮我|只|仅|直接)\s*)*"
    r"(?:记录(?!中|里|显示|表明|包含|有)|返回|显示)(?!了))",
    re.IGNORECASE,
)
_METRIC = "(?:" + "|".join(_PATTERNS.values()) + ")"
_METRIC_SEPARATOR = r"\s*(?:[,，、/]|\band\b|\bor\b|和|与|及)(?:\s*\b(?:and|or)\b)?\s*"
SHORTHAND = re.compile(rf"{_METRIC}(?:{_METRIC_SEPARATOR}{_METRIC})*", re.IGNORECASE | re.ASCII)
TRACE_REFUSAL_CODE = "requested_trace_measurement_unavailable"
PARTIAL_ANSWER = "partial_answer"
PAIR_MARKERS = {"answered": "trace_pair_verified", PARTIAL_ANSWER: "trace_pair_partial",
                "insufficient_evidence": "trace_pair_unavailable"}
PAIR_GAPS = {"evidence_unavailable": "缺少登记的 Profiler 摘要", "unknown_run": "未登记该运行"}
_METRIC_LIST = rf"{_METRIC}(?:{_METRIC_SEPARATOR}{_METRIC})*"
_PAIR_IDS = (
    rf"[`\"]?(?P<first>{RUN_ID.pattern})[`\"]?\s*(?:and\b|和|与|、|,)\s*"
    rf"(?:the\s+)?(?:trace\s+)?[`\"]?(?P<second>{RUN_ID.pattern})[`\"]?"
)
PAIR_REQUESTS = (
    re.compile(rf"(?:for|from|in)\s+(?:the\s+)?(?:(?:registered|saved|profiler)\s+)?traces?\s+{_PAIR_IDS}"
               rf"\s*[,;:]?\s*(?:please\s+)?(?:report|give|show|list|return|provide)\s+(?:only\s+)?(?:the\s+)?"
               rf"(?P<metrics>{_METRIC_LIST})\s+(?:for\s+each(?:\s+(?:trace|run))?|for\s+both(?:\s+traces)?|side\s+by\s+side)[.!?]?",
               re.IGNORECASE | re.ASCII),
    re.compile(rf"(?:核对\s*|对照\s*|读取\s*)?(?:trace|跟踪)\s*{_PAIR_IDS}\s*[,;:]?\s*"
               rf"(?:请\s*)?分别\s*(?:只\s*)?(?:给出|报告|显示|返回|列出)\s*(?P<metrics>{_METRIC_LIST})[。.!?]?",
               re.IGNORECASE | re.ASCII),
)
_SCOPED_RUN = rf"[`\"]?(?P<run>{RUN_ID.pattern})[`\"]?"
DISTINCT_TRACE_CLAUSES = (
    re.compile(rf"(?:for|from|in)\s+(?:the\s+)?(?:(?:registered|saved|profiler)\s+)?trace\s+{_SCOPED_RUN}"
               rf"\s*[,：:]?\s*(?:please\s+)?(?:report|give|show|list|return|provide)\s+(?:only\s+)?(?:the\s+)?"
               rf"(?P<metrics>{_METRIC_LIST})[.!?]?", re.IGNORECASE | re.ASCII),
    re.compile(rf"(?:核对\s*|读取\s*)?(?:trace|跟踪)\s*{_SCOPED_RUN}\s*[,，：:]?\s*(?:请\s*)?"
               rf"(?:只\s*)?(?:给出|报告|显示|返回|列出)\s*(?P<metrics>{_METRIC_LIST})[。.!?]?",
               re.IGNORECASE | re.ASCII),
)
DISTINCT_TRACE_SEPARATOR = re.compile(r"[;；。\n]+|\.(?=\s)")


def trace_missing_scope(receipt, run_id, missing_metrics):
    data = receipt.get("data")
    if (receipt.get("status") != "ok" or not isinstance(data, dict)
        or not missing_metrics or any(data.get(field) is not None for field in missing_metrics)):
        return None
    required = {f"{run_id}/{filename}" for filename in trace_artifacts(run_id)}
    sources = {source["source_id"] for source in receipt["sources"]
               if source["kind"] == "experiment" and re.fullmatch(r"[a-f0-9]{64}", source.get("sha256") or "")}
    if not required <= sources:
        return None
    try:
        metrics, digest = trace_measurements(data)
    except ClaimError:
        return None
    return {"run_id": run_id, "missing_metrics": sorted(missing_metrics),
            "available_metrics": [row["field"] for row in metrics], "original_trace_sha256": digest}


def checked_trace_refusal(result, run_id, missing_metrics, *, original_trace_sha256=None):
    answer = result["answer"]
    if answer["status"] != "insufficient_evidence" or answer.get("claims") or answer.get("references"):
        return False
    return checked_trace_gap(result, run_id, missing_metrics, original_trace_sha256=original_trace_sha256)


def checked_trace_gap(result, run_id, missing_metrics, *, original_trace_sha256=None):
    proof = result["answer"].get("refusal_evidence")
    if not isinstance(proof, dict):
        return False
    index = proof.get("trace_index")
    if type(index) is not int or not 0 <= index < len(result["trace"]):
        return False
    event = result["trace"][index]
    args = event.get("effective_arguments", event.get("arguments"))
    if (event.get("event") != "tool" or event.get("name") != "summarize_trace"
        or not isinstance(args, dict) or args.get("run_id") != run_id):
        return False
    scope = trace_missing_scope(event["result"], run_id, missing_metrics)
    if scope is None or (original_trace_sha256 is not None and scope["original_trace_sha256"] != original_trace_sha256):
        return False
    return proof == {"trace_index": index, "tool": "summarize_trace", "code": TRACE_REFUSAL_CODE, **scope}


def requested_trace_metrics(question):
    """Recognize explicit quantitative requests and leave explanatory caveats alone."""
    fields = set()
    pieces = CLAUSE.split(question)
    for clause, punctuation in zip(pieces[::2], [*pieces[1::2], ""]):
        if LIMIT.search(clause):
            continue
        if ("?" in punctuation or "？" in punctuation) and len(RUN_ID.findall(clause.casefold())) <= 1:
            shorthand = SHORTHAND_SCOPE.sub("", clause).strip(" \t:：,，")
            if SHORTHAND.fullmatch(shorthand):
                fields.update(field for field, pattern in PATTERNS.items() if pattern.search(shorthand))
                continue
        for field, pattern in PATTERNS.items():
            for match in pattern.finditer(clause):
                prefix = clause[:match.start()]
                suffix = clause[match.end():]
                cues = [*REQUEST.finditer(prefix), *OUTPUT_REQUEST.finditer(prefix)]
                if field in TRACE_METRICS:
                    cues.extend(REGISTERED_REQUEST.finditer(prefix))
                if DEFINITION_TAIL.search(suffix) or (not cues and not TAIL.search(suffix)):
                    continue
                phrase = prefix
                if cues:
                    cue = max(cues, key=lambda item: item.end())
                    if METHOD.search(prefix[:cue.start()]) or DEFINITION.search(prefix[cue.end():]):
                        continue
                    before = re.split(r"[,，]", prefix[:cue.start()])[-1].rstrip()
                    phrase = before[-16:] + prefix[cue.end():]
                if not EXCLUSION.search(phrase):
                    fields.add(field)
    return tuple(sorted(fields))


def requested_measurements(question):
    return tuple(field for field in requested_trace_metrics(question) if field in MEASUREMENTS)


@dataclass(frozen=True)
class TraceRequest:
    scope: ProfileTrace
    available: tuple[str, ...]
    unavailable: tuple[str, ...]

    @property
    def projection(self):
        return (self.scope.run_id, self.available) if self.available else None

    def resolve_gap(self, trace, verifier):
        partial = bool(self.projection and verifier.trace_projection == self.projection)
        for index, event in enumerate(trace):
            verified = self.scope.checked_receipt(event, verifier)
            if not verified:
                continue
            receipt = event["result"]
            missing = [field for field in self.unavailable if receipt["data"].get(field) is None]
            if proof := trace_missing_scope(receipt, self.scope.run_id, missing):
                if partial and len(missing) == len(self.unavailable):
                    answer = render(PARTIAL_ANSWER, verified)
                else:
                    answer = render("insufficient_evidence", [])
                names = "、".join(MEASUREMENTS[field][1] if field in MEASUREMENTS else TRACE_METRICS[field][0] for field in missing)
                gap = f"指定运行的登记 Profiler 摘要缺少所请求的字段：{names}。"
                answer["answer"] = f"{answer['answer']}\n{gap}" if answer["status"] == PARTIAL_ANSWER else gap
                answer["refusal_evidence"] = {
                    "trace_index": index, "tool": "summarize_trace", "code": TRACE_REFUSAL_CODE,
                    **proof,
                }
                return answer
        return None


def trace_request(question, cohort, required_sources, allowed):
    if required_sources and "experiment" not in required_sources:
        return None
    scope = profile_trace(question, cohort, {"experiment"}, allowed)
    if scope and (fields := requested_trace_metrics(question)):
        available = NATIVE_TRACE_METRICS if scope.run_id.split("/", 1)[0] in NATIVE_TRACE_COHORTS else TRACE_METRICS
        return TraceRequest(scope, tuple(field for field in fields if field in available),
                            tuple(field for field in fields if field not in available))
    return None


@dataclass(frozen=True)
class TracePair:
    scopes: tuple[tuple[str, tuple[str, ...]], tuple[str, tuple[str, ...]]]
    keep_windows_capture: bool = False

    def calls(self):
        return [planned(self.tool(run), {"run_id": run}) for run, _ in self.scopes]

    def tool(self, run):
        return "get_run_config" if self.keep_windows_capture and run == WINDOWS_PROFILE_RUN else "summarize_trace"

    def answer(self, trace, verifier_for):
        claims, gaps, display = [], [], []
        capture = None
        if self.keep_windows_capture:
            if len(trace) < 2 or any(row.get("event") != "tool" or row.get("origin") != ORIGIN
                                    or row.get("name") != self.tool(run) or row.get("arguments") != {"run_id": run}
                                    or arguments(row) != {"run_id": run}
                                    for row, (run, _) in zip(trace[:2], self.scopes, strict=True)):
                return None
        for run, fields in self.scopes:
            tool = self.tool(run)
            found = [(index, event) for index, event in enumerate(trace) if event.get("name") == tool
                     and arguments(event) == {"run_id": run}]
            if len(found) != 1:
                return None
            index, event = found[0]
            receipt = event["result"]
            missing = {}
            if tool == "get_run_config":
                if receipt["status"] != "ok":
                    return None
                checked = verified_options([{"kind": "profile_capture", "run_id": run, "receipt": event["receipt"],
                                             "citations": event["reference_ids"]}], verifier_for(None))
                if not checked:
                    return None
                claim, = checked
                claims.append(claim)
                capture = {"run_id": run, "trace_index": index, "status": claim["capture"]["status"],
                           "recorded_cuda_kernel_events": claim["capture"]["cuda_kernel_events"]}
                display.append(f"{run}\n失败采集记录了 {capture['recorded_cuda_kernel_events']} 个 CUDA kernel 事件。")
                missing = {"run_id": run, "code": "evidence_unavailable", "missing_metrics": list(fields)}
            elif receipt["status"] == "ok":
                verified = ProfileTrace(run).checked_receipt(event, verifier_for((run, fields)))
                if not verified:
                    return None
                claim, = verified
                obtained = {row["field"] for row in claim["trace_metrics"]}
                absent = set(fields) - obtained
                if absent:
                    if not (scope_gap := trace_missing_scope(receipt, run, absent)):
                        return None
                    missing = {**scope_gap, "code": TRACE_REFUSAL_CODE}
                if obtained:
                    claims.append(claim)
                    display.append(f"{run}\n{claim['text']}")
            else:
                code = (receipt.get("error") or {}).get("code")
                if code not in PAIR_GAPS:
                    return None
                missing = {"run_id": run, "code": code, "missing_metrics": list(fields)}
            if missing:
                gaps.append({"trace_index": index, "tool": tool, **missing})
                message = PAIR_GAPS.get(missing["code"])
                if message is None or tool == "get_run_config":
                    names = "、".join(TRACE_METRICS[key][0] if key in TRACE_METRICS else MEASUREMENTS[key][1]
                                     for key in missing["missing_metrics"])
                    if tool == "get_run_config":
                        display.append(f"这次采集缺少可用于对照的 GPU 摘要（{names}）。")
                        continue
                    message = f"登记摘要缺少{names}"
                display.append(f"{run}\n{message}。")

        status = (PARTIAL_ANSWER if claims else "insufficient_evidence") if gaps else "answered"
        answer = render(status, claims)
        original_lines = answer["answer"].split("\n")
        display.extend(original_lines[len(claims):] if claims else [])
        if capture is not None:
            answer["capture_observation"] = capture
            display.append("事件数描述各自的采集记录。比较实际 GPU 工作量需要成功采集与可比的运行条件。")
        answer["answer"] = "\n".join(display)
        if gaps:
            answer["refusal_evidence"] = {"code": PAIR_MARKERS[status], "trace_gaps": gaps}
        return answer


def trace_pair(question, cohort, required_sources, max_tools, allowed):
    if set(required_sources) - {"experiment"} or "summarize_trace" not in allowed or max_tools < 2:
        return None
    text = unicodedata.normalize("NFKC", question).casefold().strip()
    for pattern in PAIR_REQUESTS:
        if match := pattern.fullmatch(text):
            clauses = [(match["first"], match["metrics"]), (match["second"], match["metrics"])]
            break
    else:
        clauses = []
        for clause in DISTINCT_TRACE_SEPARATOR.split(text):
            clause = clause.strip()
            if not clause:
                continue
            match = next((row for pattern in DISTINCT_TRACE_CLAUSES if (row := pattern.fullmatch(clause))), None)
            if not match:
                return None
            clauses.append((match["run"], match["metrics"]))
    if len(clauses) != 2 or clauses[0][0] == clauses[1][0]:
        return None
    if not all(profile_trace(f"trace {run}", cohort, {"experiment"}, allowed) for run, _ in clauses):
        return None
    scopes = [(run, tuple(sorted(field for field, form in PATTERNS.items() if form.search(metrics))))
              for run, metrics in clauses]
    if all(fields for _, fields in scopes):
        keep_windows_capture = "get_run_config" in allowed and any(
            run == WINDOWS_PROFILE_RUN and "kernel_events" in fields for run, fields in scopes)
        return TracePair((scopes[0], scopes[1]), keep_windows_capture)


def replay_trace_pair(result, sources, marker):
    if result.get("claim_verification") is not True:
        return False
    trace = result["trace"]
    used_capture = any(row.get("event") == "tool" and row.get("name") == "get_run_config"
                       and arguments(row) == {"run_id": WINDOWS_PROFILE_RUN} for row in trace)
    allowed = {"summarize_trace", "get_run_config"} if used_capture else {"summarize_trace"}
    route = trace_pair(result["question"], result["cohort"], result["required_sources"], result["budget"]["max_tools"], allowed)
    if route is None or (used_capture and (not route.keep_windows_capture or len(trace) != 3
                                          or trace[-1] != {"event": "answer_check", "code": marker})):
        return False
    evidence = {key: {field: value for field, value in row.items() if field != "id"} for key, row in sources.items()}
    expected = route.answer(result["trace"], lambda projection: VerifyClaims(
        evidence, result["trace"], cohort=result["cohort"], docs_version=result["document_version"],
        trace_projection=projection))
    actual = {key: value for key, value in result["answer"].items() if key != "references"}
    matches = encode(expected) == encode(actual) if used_capture else expected == actual
    return (expected is not None and result["stop_reason"] == expected["status"] and marker == PAIR_MARKERS[expected["status"]]
            and matches)


def replay_trace_partial(result, sources):
    """Rebuild both parts of the answer from one verified event and the saved request."""
    if (result.get("claim_verification") is not True or result.get("stop_reason") != PARTIAL_ANSWER
        or result["answer"].get("status") != PARTIAL_ANSWER
        or not isinstance(result.get("question"), str)
        or result.get("required_sources") not in ([], ["experiment"])):
        return False
    scope = trace_request(result["question"], result.get("cohort"), result["required_sources"], {"summarize_trace"})
    if not scope or not scope.projection or not scope.unavailable:
        return False
    evidence = {key: {field: value for field, value in row.items() if field != "id"} for key, row in sources.items()}
    trace = result["trace"]
    verifier = VerifyClaims(evidence, trace, cohort=result.get("cohort"), trace_projection=scope.projection)
    expected = scope.resolve_gap(trace, verifier)
    answer = result["answer"]
    return expected == {key: value for key, value in answer.items() if key != "references"}
