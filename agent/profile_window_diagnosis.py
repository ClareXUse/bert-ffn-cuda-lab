"""Answer scoped trace-window questions and independent Profiler documentation requests."""

from dataclasses import dataclass
import re

from .claim_verification import VerifyClaims, render
from .evaluation_snapshot import encode
from .joint_evidence import arguments, verified_options
from .runtime_tools import TOOL_OPERATIONAL_ERRORS
from .scoped_evidence import RUN_ID
from .trace_documents import (DOC_INTENT, FIXED_DOCUMENT_QUERY, MULTI_DOC_EXCLUSION, REQUIRE_ALL_VERSIONS,
                              SOURCE_RESTRICTION, documentation_matches, requested_document_versions)
from .trace_timing import DOC_CLAUSE, DOC_MEASUREMENT_INFERENCE
from .trace_window_evidence import ANNOTATION_PATTERN


WINDOW_ORIGIN = "profile_window_diagnosis"
WINDOW_CHECKED = "profile_window_checked"
WINDOW_INTENT = re.compile(r"\b(?:capture|recording) (?:windows?|boundar(?:y|ies))\b"
                           r"|采集(?:窗口|边界)|录制(?:窗口|边界)", re.I)
HOST_INTENT = re.compile(r"\b(?:host|cpu) (?:annotations?|markers?|ranges?)\b"
                         r"|(?:主机|CPU)\s*标记|bert\.(?:layer|ffn)|bert_(?:ffn|encoder)", re.I)
SEPARATOR = re.compile(r"[;!?。；！？\n]+|\.(?=\s|$)"
                       r"|\b(?:and|also)\s+(?=(?:according to|from|using)\s)"
                       r"|(?:同时|另外|再)(?=依据|根据|查阅|对照)", re.I)
ANNOTATION = re.compile(r"\b(?:bert_[a-z0-9_]+|bert\.layer\.[a-z0-9_.]+)\b", re.I)
OTHER_REQUEST = re.compile(r"\b(?:compare against|official docs|source code|wall clock|end.to.end|p(?:50|95|99)"
                           r"|occupancy|bandwidth|power|exclude|excluding|omit)\b"
                           r"|官方文档|源码|墙钟|端到端|分位数|占用率|带宽|功耗|排除|[别勿]报", re.I | re.ASCII)
CAUSE = re.compile(r"\b(?:why|cause|diagnos\w*|prove)\b|为什么|为何|原因|归因|证明", re.I)
GAPS = {"evidence_unavailable": "该运行或主机标记缺少登记的 Trace 窗口审计。",
        "unknown_run": "该运行 ID 未登记。"}
DOCUMENT_GAPS = {"source_version_missing": "资料库未登记该版本",
                 "no_match": "未检索到匹配段落",
                 "fact_unverified": "检索结果缺少可核验段落"}
OPERATIONAL_GAPS = {"tool_timeout": "工具超时", "tool_busy": "工具暂时繁忙", "tool_failed": "工具执行失败"}


def matches_call(row, call):
    request = call["function"]
    return (row.get("event") == "tool" and row.get("origin") == WINDOW_ORIGIN and row.get("name") == request["name"]
            and row["arguments"] == request["arguments"] and arguments(row) == request["arguments"])


@dataclass(frozen=True)
class ProfileWindow:
    run_id: str
    annotation: str | None
    asks_cause: bool
    version: str | None = None
    documents: tuple[tuple[str, str], ...] = ()
    require_all: bool = False

    def arguments(self):
        args = {"run_id": self.run_id, "view": "window"}
        if self.annotation:
            args["annotation"] = self.annotation
        return args

    def calls(self):
        lookups = [("summarize_trace", self.arguments())]
        lookups.extend(("search_docs", {"query": query, "version": self.version, "kind": "official_docs", "limit": 3})
                       for _, query in self.documents)
        return [{"function": {"name": name, "arguments": request}, "origin": WINDOW_ORIGIN}
                for name, request in lookups]

    def trace_claim(self, row, verifier):
        claim = {"kind": "trace_window", "receipt": row["receipt"], "run_id": self.run_id,
                 "annotation": self.annotation, "citations": row["reference_ids"]}
        return verified_options([claim], verifier)

    def retry_index(self, trace, max_tools):
        calls = self.calls()
        if not self.documents or len(trace) != len(calls) or len(calls) >= max_tools:
            return None
        failures = []
        for index, (row, call) in enumerate(zip(trace, calls, strict=True)):
            if not matches_call(row, call):
                return None
            code = (row["result"].get("error") or {}).get("code")
            if code in TOOL_OPERATIONAL_ERRORS:
                failures.append(index)
            elif code is not None and code not in (GAPS if index == 0 else DOCUMENT_GAPS):
                return None
        return failures[0] if failures else None

    def retry_call(self, trace, max_tools):
        index = self.retry_index(trace, max_tools)
        return self.calls()[index] if index is not None else None

    def documentation_answer(self, resolved, verifier, claims, trace_code):
        coverage, explanations = [], []
        if trace_code in TOOL_OPERATIONAL_ERRORS:
            explanations.append(f"Trace 窗口核验时{OPERATIONAL_GAPS[trace_code]}。")
        elif trace_code != "verified":
            explanations.append(GAPS[trace_code])
        for (fact, _), (index, row) in zip(self.documents, resolved[1:], strict=True):
            result = row["result"]
            if result["status"] == "ok":
                for citation in row["reference_ids"]:
                    if checked := verified_options([{"kind": "documentation", "fact": fact, "version": self.version,
                                                      "citations": [citation]}], verifier):
                        claims.extend(checked)
                        status = "verified"
                        break
                else:
                    status = "fact_unverified"
            else:
                status = result["error"]["code"]
                if status not in DOCUMENT_GAPS and status not in TOOL_OPERATIONAL_ERRORS:
                    return None
            coverage.append({"fact": fact, "version": self.version, "status": status, "trace_index": index})
            if status in TOOL_OPERATIONAL_ERRORS:
                explanations.append(f"PyTorch {self.version} 的 {fact} 核验时{OPERATIONAL_GAPS[status]}。")
            elif status != "verified":
                explanations.append(f"PyTorch {self.version} 的 {fact} 核验结果为{DOCUMENT_GAPS[status]}。")
        if self.asks_cause:
            explanations.append("窗口数据与文档事实可分别核对。判断这次采集的原因仍需当次运行配置和对照证据。")
        if not claims or (explanations and self.require_all):
            if trace_code in TOOL_OPERATIONAL_ERRORS or any(row["status"] in TOOL_OPERATIONAL_ERRORS for row in coverage):
                return None
            answer = render("insufficient_evidence", [])
        else:
            answer = render("partial_answer" if explanations else "answered", claims)
        if explanations:
            answer["answer"] += "\n" + "\n".join(explanations)
        answer["window_coverage"] = {
            "trace": {"status": trace_code, "trace_index": resolved[0][0], **self.arguments()},
            "documents": coverage,
        }
        return answer

    def answer(self, trace, verifier, max_tools):
        calls = self.calls()
        initial = trace[:len(calls)]
        if len(initial) != len(calls) or any(not matches_call(row, call) for row, call in zip(initial, calls, strict=True)):
            return None
        retry = self.retry_index(initial, max_tools)
        resolved = list(enumerate(initial))
        if retry is not None:
            if len(trace) != len(calls) + 1 or not matches_call(trace[-1], calls[retry]):
                return None
            resolved[retry] = (len(calls), trace[-1])
        elif len(trace) != len(calls):
            return None
        _, row = resolved[0]
        if row["result"]["status"] == "ok":
            claims = self.trace_claim(row, verifier)
            if not claims:
                return None
            code = "verified"
        else:
            code = row["result"]["error"]["code"]
            if code not in GAPS and (not self.documents or code not in TOOL_OPERATIONAL_ERRORS):
                return None
            claims = []
        if self.documents:
            answer = self.documentation_answer(resolved, verifier, claims, code)
            if answer is not None and retry is not None:
                answer["window_retry"] = {"original_trace_index": retry, "trace_index": len(calls),
                                          "original_error": initial[retry]["result"]["error"]["code"]}
            return answer
        if code != "verified":
            answer = render("insufficient_evidence", [])
            answer["answer"] = GAPS[code]
            answer["refusal_evidence"] = {"code": code, "tool": row["name"], "trace_index": 0, **self.arguments()}
            return answer
        answer = render("partial_answer" if self.asks_cause else "answered", claims)
        if self.asks_cause:
            answer["answer"] += "\n这份记录可以核对时间边界。具体原因仍需独立的运行配置与对照证据。"
        return answer


def profile_window(question, cohort, version, sources, allowed):
    if "summarize_trace" not in allowed:
        return None
    sources = set(sources)
    clauses = [clause.strip() for clause in SEPARATOR.split(question) if clause.strip()]
    document_clauses = [clause for clause in clauses if DOC_CLAUSE.search(clause) and DOC_INTENT.search(clause)]
    data_clauses = [clause for clause in clauses if clause not in document_clauses]
    data_question = " ".join(data_clauses)
    if (not (WINDOW_INTENT.search(data_question) and HOST_INTENT.search(data_question))
            or OTHER_REQUEST.search(data_question)):
        return None
    if document_clauses:
        if (sources not in (set(), {"experiment", "official_docs"}) or "search_docs" not in allowed
                or SOURCE_RESTRICTION.search(question) or FIXED_DOCUMENT_QUERY.search(question)
                or MULTI_DOC_EXCLUSION.search(question.casefold())):
            return None
        if any(not (WINDOW_INTENT.search(clause) or HOST_INTENT.search(clause) or RUN_ID.search(clause)
                    or CAUSE.search(clause) or REQUIRE_ALL_VERSIONS.search(clause)) for clause in data_clauses):
            return None
        versions = requested_document_versions(" ".join(document_clauses), {"official_docs"})
        if len(versions) > 1 or (version and versions and versions != (version,)):
            return None
        version = version or next(iter(versions), None)
        matches = [documentation_matches(clause) for clause in document_clauses]
        documents = tuple(dict.fromkeys(fact for group in matches for fact in group))
        if not version or len(version) > 24 or not all(matches) or not 1 <= len(documents) <= 4:
            return None
    elif version is not None or sources - {"experiment"}:
        return None
    else:
        documents = ()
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
    asks_cause = CAUSE.search(data_question) or any(DOC_MEASUREMENT_INFERENCE.search(clause) for clause in document_clauses)
    return ProfileWindow(run_id, annotation, bool(asks_cause), version, documents,
                         bool(documents and REQUIRE_ALL_VERSIONS.search(question)))


def inferred_window_scope(question):
    plan = profile_window(question, None, None, (), {"summarize_trace", "search_docs"})
    if plan and plan.documents:
        return {"cohort": plan.run_id.split("/", 1)[0], "document_version": plan.version,
                "required_sources": ["experiment", "official_docs"]}


def replay_profile_window(result, sources):
    trace = result["trace"]
    if (result.get("claim_verification") is not True or len(trace) < 2
            or trace[-1] != {"event": "answer_check", "code": WINDOW_CHECKED}):
        return False
    plan = profile_window(result["question"], result["cohort"], result["document_version"],
                          result["required_sources"], {"summarize_trace", "search_docs"})
    if plan is None:
        return False
    evidence = {key: {name: value for name, value in row.items() if name != "id"} for key, row in sources.items()}
    expected = plan.answer(trace[:-1], VerifyClaims(evidence, trace[:-1], cohort=result["cohort"],
                                                  docs_version=plan.version), result["budget"]["max_tools"])
    answer = {key: value for key, value in result["answer"].items() if key != "references"}
    return expected is not None and expected["status"] == result["stop_reason"] and encode(expected) == encode(answer)
