"""Bind one registered trace and an exact-version documentation fact."""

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
)


@dataclass(frozen=True)
class ProfileDocumentation(ProfileTrace):
    version: str
    fact: str
    query: str

    def followups(self, result):
        if result.status != "ok":
            return []
        return [planned("search_docs", {"query": self.query, "version": self.version,
                                         "kind": "official_docs", "limit": 3})]

    def options(self, trace, verifier):
        metrics = super().options(trace, verifier)
        if not metrics:
            return []
        for row in trace:
            if row.get("origin") != ORIGIN or row["name"] != "search_docs" or row["result"]["status"] != "ok":
                continue
            request = arguments(row)
            if (request.get("query"), request.get("version"), request.get("kind")) != (
                self.query, self.version, "official_docs"
            ):
                continue
            for citation in row["reference_ids"]:
                checked = verified_options([{"kind": "documentation", "fact": self.fact,
                                              "version": self.version, "citations": [citation]}], verifier)
                if checked:
                    return [*metrics, *checked]
        return []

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
                  and request.get("version") == self.version and request.get("kind") == "official_docs"):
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
    facts = [(fact, query) for pattern, fact, query in REQUESTS if re.search(pattern, text)]
    if trace and selected and len(facts) == 1:
        fact, query = facts[0]
        return ProfileDocumentation(trace.run_id, selected, fact, query)
    return None
