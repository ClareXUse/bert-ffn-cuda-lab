"""Bind one registered trace and the requested exact-version documentation facts."""

from dataclasses import dataclass
import re

from .claim_verification import render
from .joint_evidence import arguments, verified_options
from .scoped_evidence import ORIGIN, ProfileTrace, planned, profile_trace

REQUESTS = (
    (r"\bexport_chrome_trace\b", "profiler_export_trace", "export_chrome_trace path Kineto profiler trace export"),
    (r"\b(?:profileractivity|cpu activity and cuda kernel activity)\b",
     "profiler_activity_selection", "ProfilerActivity activities CPU CUDA"),
    (r"\brecord_shapes\b", "profiler_record_shapes_overhead", "record_shapes additional overhead"),
    (r"\bblocked_autorange\b", "benchmark_blocked_autorange", "blocked_autorange"),
    (r"\badaptive_autorange\b", "benchmark_adaptive_autorange", "adaptive_autorange iqr median threshold min_run_time"),
    (r"\b(?:elapsed_time|enable_timing)\b", "cuda_event_timing", "cuda Event elapsed_time enable_timing"),
    (r"\b(?:wait_stream|record_stream)\b", "cuda_stream_tensor_lifetime", "wait_stream record_stream normal_"),
    (r"\b(?:torch\.profiler\.schedule|skip_first_wait)\b", "profiler_schedule_steps",
     "torch.profiler.schedule skip_first_wait"),
    (r"\ballow_(?:fp16|bf16)_reduced_precision_reduction\b", "gemm_reduced_precision_reduction",
     "allow_fp16_reduced_precision_reduction"),
)
MULTI_DOC_EXCLUSION = re.compile(
    r"\b(?:do not|don't|exclude|omit|ignore|skip|except|without|rather than)\b[^.!?;。！？；]{0,80}"
    r"|(?:不要|无需|排除|跳过|忽略)[^。！？；]{0,40}"
)


def documentation_matches(question):
    return [(fact, query) for pattern, fact, query in REQUESTS if re.search(pattern, question.casefold())]


@dataclass(frozen=True)
class ProfileDocumentation(ProfileTrace):
    version: str
    documents: tuple[tuple[str, str], ...]

    def followups(self, result):
        return self.lookups() if result.status == "ok" else []

    def lookups(self):
        return [planned("search_docs", {"query": query, "version": self.version,
                                         "kind": "official_docs", "limit": 3})
                for _, query in self.documents]

    def options(self, trace, verifier):
        metrics = super().options(trace, verifier)
        if not metrics:
            return []
        docs = [self.document_option(trace, verifier, fact, query) for fact, query in self.documents]
        return [*metrics, *docs] if all(docs) else []

    def document_option(self, trace, verifier, fact, query):
        for row in trace:
            if (row.get("origin") == ORIGIN and row["name"] == "search_docs"
                and row["result"]["status"] == "ok" and self.document_lookup(row, query)):
                for citation in row["reference_ids"]:
                    checked = verified_options([{"kind": "documentation", "fact": fact,
                                                  "version": self.version, "citations": [citation]}], verifier)
                    if checked:
                        return checked[0]
        return None

    def document_lookup(self, row, query):
        request = arguments(row)
        return (request.get("query"), request.get("version"), request.get("kind")) == (
            query, self.version, "official_docs"
        )

    def refusal(self, trace):
        missing = {
            "evidence_unavailable": "所指定的运行缺少已登记的 Profiler 摘要，无法完成所请求的联合核验。",
            "unknown_run": "所指定的运行没有登记记录，无法完成所请求的联合核验。",
            "source_version_missing": "未找到指定版本的官方文档，无法完成所请求的联合核验。",
        }
        for index, row in enumerate(trace):
            if row.get("origin") != ORIGIN or row["result"]["status"] != "error":
                continue
            code = row["result"]["error"]["code"]
            request = arguments(row)
            if row["name"] == "summarize_trace":
                if request["run_id"] != self.run_id or code not in {"evidence_unavailable", "unknown_run"}:
                    continue
                scope = {"run_id": self.run_id}
            elif (row["name"] == "search_docs" and code == "source_version_missing"
                  and any(self.document_lookup(row, query) for _, query in self.documents)):
                scope = {"version": self.version, "kind": "official_docs"}
            else:
                continue
            answer = render("insufficient_evidence", [])
            answer["answer"] = missing[code]
            answer["refusal_evidence"] = {"trace_index": index, "tool": row["name"], "code": code, **scope}
            return answer
        return None


def profile_documentation(question, cohort, version, sources, budget, allowed):
    if sources != {"experiment", "official_docs"} or budget < 2 or not {"summarize_trace", "search_docs"} <= allowed:
        return None
    text = question.casefold()
    version_mentions = set(re.findall(r"\bpytorch\s+v?(\d+\.\d+(?:\.\d+)?)\b", text))
    if len(version_mentions) > 1 or (version and version_mentions and version_mentions != {version}):
        return None
    selected = version or next(iter(version_mentions), None)
    trace = profile_trace(question, cohort, {"experiment"}, allowed)
    facts = documentation_matches(question)
    if trace and selected and 1 <= len(facts) <= min(5, budget - 1):
        if len(facts) > 1 and any(documentation_matches(clause) for clause in MULTI_DOC_EXCLUSION.findall(text)):
            return None
        return ProfileDocumentation(trace.run_id, selected, tuple(facts))
    return None
