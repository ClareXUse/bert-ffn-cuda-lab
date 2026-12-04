"""Answer scoped trace-window questions from one registered receipt."""

from dataclasses import dataclass
import re

from .claim_verification import VerifyClaims, render
from .evaluation_snapshot import encode
from .joint_evidence import arguments, verified_options
from .scoped_evidence import RUN_ID
from .trace_window_evidence import ANNOTATION_PATTERN


WINDOW_ORIGIN = "profile_window_diagnosis"
WINDOW_CHECKED = "profile_window_checked"
WINDOW_INTENT = re.compile(r"\b(?:capture|recording) (?:windows?|boundar(?:y|ies))\b"
                           r"|采集(?:窗口|边界)|录制(?:窗口|边界)", re.I)
HOST_INTENT = re.compile(r"\b(?:host|cpu) (?:annotations?|markers?|ranges?)\b"
                         r"|(?:主机|CPU)\s*标记|bert\.(?:layer|ffn)|bert_(?:ffn|encoder)", re.I)
ANNOTATION = re.compile(r"\b(?:bert_[a-z0-9_]+|bert\.layer\.[a-z0-9_.]+)\b", re.I)
OTHER_REQUEST = re.compile(r"\b(?:compare against|official docs|source code|wall clock|end.to.end|p(?:50|95|99)"
                           r"|occupancy|bandwidth|power|exclude|excluding|omit)\b"
                           r"|官方文档|源码|墙钟|端到端|分位数|占用率|带宽|功耗|排除|[别勿]报", re.I | re.ASCII)
CAUSE = re.compile(r"\b(?:why|cause|diagnos\w*|prove)\b|为什么|为何|原因|归因|证明", re.I)
GAPS = {"evidence_unavailable": "该运行或主机标记缺少登记的 Trace 窗口审计。",
        "unknown_run": "该运行 ID 未登记。"}


@dataclass(frozen=True)
class ProfileWindow:
    run_id: str
    annotation: str | None
    asks_cause: bool

    def arguments(self):
        args = {"run_id": self.run_id, "view": "window"}
        if self.annotation:
            args["annotation"] = self.annotation
        return args

    def call(self):
        return {"function": {"name": "summarize_trace", "arguments": self.arguments()}, "origin": WINDOW_ORIGIN}

    def answer(self, trace, verifier):
        if len(trace) != 1:
            return None
        row, = trace
        args = self.arguments()
        if (row.get("event") != "tool" or row.get("origin") != WINDOW_ORIGIN or row.get("name") != "summarize_trace"
                or row["arguments"] != args or arguments(row) != args):
            return None
        if row["result"]["status"] == "error":
            code = row["result"]["error"]["code"]
            if code not in GAPS:
                return None
            answer = render("insufficient_evidence", [])
            answer["answer"] = GAPS[code]
            answer["refusal_evidence"] = {"code": code, "tool": row["name"], "trace_index": 0, **args}
            return answer
        claim = {"kind": "trace_window", "receipt": row["receipt"], "run_id": self.run_id,
                 "annotation": self.annotation, "citations": row["reference_ids"]}
        checked = verified_options([claim], verifier)
        if not checked:
            return None
        answer = render("partial_answer" if self.asks_cause else "answered", checked)
        if self.asks_cause:
            answer["answer"] += "\n这份记录可以核对时间边界。具体原因仍需独立的运行配置与对照证据。"
        return answer


def profile_window(question, cohort, version, sources, allowed):
    if (version is not None or set(sources) - {"experiment"} or "summarize_trace" not in allowed
            or not (WINDOW_INTENT.search(question) and HOST_INTENT.search(question)) or OTHER_REQUEST.search(question)):
        return None
    ids = set(RUN_ID.findall(question.casefold()))
    annotations = set(ANNOTATION.findall(question.casefold()))
    if len(ids) != 1 or len(annotations) > 1:
        return None
    run_id, = ids
    if cohort and not run_id.startswith(cohort + "/"):
        return None
    annotation = next(iter(annotations), None)
    if annotation is not None and not re.fullmatch(ANNOTATION_PATTERN, annotation):
        return None
    return ProfileWindow(run_id, annotation, bool(CAUSE.search(question)))


def replay_profile_window(result, sources):
    trace = result["trace"]
    if (result.get("claim_verification") is not True or len(trace) != 2
            or trace[-1] != {"event": "answer_check", "code": WINDOW_CHECKED}):
        return False
    plan = profile_window(result["question"], result["cohort"], result["document_version"],
                          result["required_sources"], {"summarize_trace"})
    if plan is None:
        return False
    evidence = {key: {name: value for name, value in row.items() if name != "id"} for key, row in sources.items()}
    expected = plan.answer(trace[:-1], VerifyClaims(evidence, trace[:-1], cohort=result["cohort"]))
    answer = {key: value for key, value in result["answer"].items() if key != "references"}
    return expected is not None and expected["status"] == result["stop_reason"] and encode(expected) == encode(answer)
