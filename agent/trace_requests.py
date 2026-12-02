"""Check explicit requests for measurements absent from a registered trace view."""

from dataclasses import dataclass
import re

from .claim_verification import ClaimError, TRACE_ARTIFACTS, render, trace_measurements
from .scoped_evidence import RUN_ID, ProfileTrace, profile_trace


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
PATTERNS = {key: re.compile(pattern, re.IGNORECASE | re.ASCII) for key, (pattern, _) in MEASUREMENTS.items()}
REQUEST = re.compile(
    r"\b(?:report|give|provide|quantify|calculate|measure|estimate|list|identify|name|tell me|"
    r"what (?:is|was|were)|what['’]s|how (?:much|many))\b|(?:给出|报告|量化|测出|估算|列出|识别|找出|读取|告诉我)",
    re.IGNORECASE,
)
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
_METRIC = "(?:" + "|".join(pattern for pattern, _ in MEASUREMENTS.values()) + ")"
_METRIC_SEPARATOR = r"\s*(?:[,，、/]|\band\b|\bor\b|和|与|及)(?:\s*\b(?:and|or)\b)?\s*"
SHORTHAND = re.compile(rf"{_METRIC}(?:{_METRIC_SEPARATOR}{_METRIC})*", re.IGNORECASE | re.ASCII)
TRACE_REFUSAL_CODE = "requested_trace_measurement_unavailable"


def trace_missing_scope(receipt, run_id, missing_metrics):
    data = receipt.get("data")
    if (receipt.get("status") != "ok" or not isinstance(data, dict)
        or not missing_metrics or any(data.get(field) is not None for field in missing_metrics)):
        return None
    required = {f"{run_id}/{filename}" for filename in TRACE_ARTIFACTS}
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
    proof = answer.get("refusal_evidence")
    if (answer["status"] != "insufficient_evidence" or answer.get("claims") or answer.get("references")
        or not isinstance(proof, dict)):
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


def requested_measurements(question):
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
                cues = list(REQUEST.finditer(prefix))
                if DEFINITION_TAIL.search(suffix) or (not cues and not TAIL.search(suffix)):
                    continue
                phrase = prefix
                if cues:
                    cue = cues[-1]
                    if METHOD.search(prefix[:cue.start()]) or DEFINITION.search(prefix[cue.end():]):
                        continue
                    before = re.split(r"[,，]", prefix[:cue.start()])[-1].rstrip()
                    phrase = before[-16:] + prefix[cue.end():]
                if not EXCLUSION.search(phrase):
                    fields.add(field)
    return tuple(sorted(fields))


@dataclass(frozen=True)
class TraceRequest:
    scope: ProfileTrace
    fields: tuple[str, ...]

    def refusal(self, trace, verifier):
        for index, event in enumerate(trace):
            checked = self.scope.checked_receipt(event, verifier)
            if not checked:
                continue
            view = event["result"]["data"]
            missing = [field for field in self.fields if view.get(field) is None]
            if missing:
                answer = render("insufficient_evidence", [])
                names = "、".join(MEASUREMENTS[field][1] for field in missing)
                answer["answer"] = f"指定运行的登记 Profiler 摘要缺少所请求的字段：{names}。"
                answer["refusal_evidence"] = {
                    "trace_index": index, "tool": "summarize_trace", "code": TRACE_REFUSAL_CODE,
                    "run_id": self.scope.run_id, "missing_metrics": missing,
                    "available_metrics": [row["field"] for row in checked[0]["trace_metrics"]],
                    "original_trace_sha256": checked[0]["original_trace_sha256"],
                }
                return answer
        return None


def trace_request(question, cohort, required_sources, allowed):
    if required_sources and "experiment" not in required_sources:
        return None
    scope = profile_trace(question, cohort, {"experiment"}, allowed)
    if scope and (fields := requested_measurements(question)):
        return TraceRequest(scope, fields)
    return None
