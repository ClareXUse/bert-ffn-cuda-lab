"""Check explicit requests for measurements absent from a registered trace view."""

from dataclasses import dataclass
import re

from .claim_verification import render
from .scoped_evidence import ProfileTrace, profile_trace


MEASUREMENTS = {
    "sm_occupancy": (r"\bsm occupancy\b|\b(?:achieved|warp) occupancy\b|SM\s*占用率", "SM 占用率"),
    "end_to_end_latency": (
        r"\b(?:end[- ]to[- ]end|e2e|wall[- ]clock)(?: [a-z0-9-]+){0,4} (?:latency|time)\b"
        r"|\bp(?:90|95|99) (?:(?:inference|request) )?latency\b|端到端[^，。；！？]{0,10}(?:延迟|时延|耗时)",
        "端到端延迟"),
    "gpu_utilization": (r"\bgpu utili[sz]ation\b|GPU\s*利用率", "GPU 利用率"),
    "gpu_power": (r"\b(?:gpu )?(?:power draw|power consumption|power in watts)\b|\bwatts\b|(?:GPU\s*)?(?:平均|峰值)?功耗",
                  "GPU 功耗"),
    "memory_bandwidth": (r"\b(?:gpu |device |dram |hbm )?memory bandwidth\b|\b(?:hbm|dram) bandwidth\b|显存带宽",
                         "显存带宽"),
    "process_attribution": (r"\b(?:background|other) (?:gpu )?process(?:es)?\b|后台\s*(?:GPU\s*)?进程",
                            "导致空档的后台进程"),
    "peak_gpu_memory": (r"\b(?:peak|maximum) (?:gpu |device |cuda )?memory\b|(?:峰值|最大)显存|显存峰值",
                        "峰值显存用量"),
    "host_launch_overhead": (r"\b(?:host[- ]side )?(?:kernel |cuda )?launch overhead\b|主机侧[^，。；！？]{0,10}启动开销",
                             "主机侧 kernel 启动开销"),
}
PATTERNS = {key: re.compile(pattern, re.IGNORECASE) for key, (pattern, _) in MEASUREMENTS.items()}
REQUEST = re.compile(
    r"\b(?:report|give|provide|quantify|calculate|measure|estimate|list|identify|name|tell me|"
    r"what (?:is|was|were)|how (?:much|many))\b|(?:给出|报告|量化|测出|估算|列出|识别|找出|读取|告诉我)",
    re.IGNORECASE,
)
EXCLUSION = re.compile(
    r"\b(?:no|not|don't|never|without|except|excluding|rather than|instead of)\b|"
    r"(?:不要|不必|无需|不用|不计|排除|而非|而不是)",
    re.IGNORECASE,
)
LIMIT = re.compile(
    r"^\s*(?:can|could|does|do|would)\s+(?:it|this|that|these|their|the (?:trace|summary|intervals|sum))\b"
    r"|^\s*(?:能否|是否|这些(?:数据|指标|区间)|该摘要能|该\s*Trace\s*能)",
    re.IGNORECASE,
)
CLAUSE = re.compile(r"[;!?。；！？\n]+|\.(?!\d)")
TAIL = re.compile(r"^\s*(?:值)?(?:是多少|有多少|是什么|为多少)")


def requested_measurements(question):
    """Recognize explicit quantitative requests and leave explanatory caveats alone."""
    fields = set()
    for clause in CLAUSE.split(question):
        if LIMIT.search(clause):
            continue
        for field, pattern in PATTERNS.items():
            for match in pattern.finditer(clause):
                prefix = clause[:match.start()]
                cues = list(REQUEST.finditer(prefix))
                if not cues and not TAIL.search(clause[match.end():]):
                    continue
                phrase = prefix
                if cues:
                    cue = cues[-1]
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
                    "trace_index": index, "tool": "summarize_trace", "code": "requested_trace_measurement_unavailable",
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
