"""Bind one registered trace and the requested exact-version documentation facts."""

from dataclasses import dataclass
import re

from .claim_verification import ClaimError, ProposedAnswer, VerifyClaims, official_facts, render, unfence
from .joint_evidence import arguments, verified_options
from .scoped_evidence import ORIGIN, ProfileTrace, planned, profile_trace

REQUESTS = (
    (r"\bexport_chrome_trace\b", "profiler_export_trace", "export_chrome_trace path Kineto profiler trace export"),
    (r"\b(?:profileractivity|cpu activity and cuda kernel activity|cpu and cuda (?:kernel )?activit(?:y|ies))\b"
     r"|cpu\s*(?:与|和|及)\s*cuda\s*(?:内核)?活动",
     "profiler_activity_selection", "ProfilerActivity activities CPU CUDA"),
    (r"\brecord_shapes\b", "profiler_record_shapes_overhead", "record_shapes additional overhead"),
    (r"\bblocked_autorange\b", "benchmark_blocked_autorange", "blocked_autorange"),
    (r"\badaptive_autorange\b", "benchmark_adaptive_autorange", "adaptive_autorange iqr median threshold min_run_time"),
    (r"\b(?:elapsed_time|enable_timing)\b", "cuda_event_timing", "cuda Event elapsed_time enable_timing"),
    (r"\b(?:wait_stream|record_stream)\b", "cuda_stream_tensor_lifetime", "wait_stream record_stream normal_"),
    (r"\b(?:torch\.profiler\.schedule|skip_first_wait)\b", "profiler_schedule_steps",
     "torch.profiler.schedule skip_first_wait"),
    (r"\b(?:on_trace_ready|trace[- ]ready callback|callback that (?:receives|handles) (?:the )?(?:ready|completed) trace)\b"
     r"|(?:采集|跟踪)就绪回调",
     "profiler_trace_ready", "on_trace_ready RECORD_AND_SAVE"),
    (r"\b(?:(?:profiler|prof|p)\.step|(?:signals?|notify|notifies)\b[^.!?;]{0,18}"
     r"\bnext (?:profiling step|training (?:iteration|step)))\b|通知[^。！？；]{0,12}下一个(?:采集|训练)(?:步骤|迭代)",
     "profiler_step_boundary", "step next profiling step"),
    (r"\b(?:save|export) (?:the |a )?trace (?:from |for |at )?each (?:profiling )?cycle\b|逐周期导出",
     "profiler_export_each_cycle", "trace_handler step_num export_chrome_trace"),
    (r"\blibkineto_nocupti\b|\b(?:msvc|windows)[^.!?;。！？；]{0,50}\b(?:kineto|cupti)\b|(?:Windows|MSVC)[^。！？；]{0,24}(?:Kineto|CUPTI)",
     "profiler_msvc_cupti", "MSVC USE_KINETO USE_CUDA LIBKINETO_NOCUPTI CUPTI Windows build"),
    (r"\ballow_(?:fp16|bf16)_reduced_precision_reduction\b", "gemm_reduced_precision_reduction",
     "allow_fp16_reduced_precision_reduction"),
)
MULTI_DOC_EXCLUSION = re.compile(
    r"\b(?:do not|don't|exclude|omit|ignore|skip|except|without|rather than)\b[^.!?;。！？；]{0,80}"
    r"|(?:不要|无需|排除|跳过|忽略)[^。！？；]{0,40}"
)
DOCUMENT_CITATIONS_REPAIRED = "documentation_citations_repaired"
DOCUMENT_QUERY_REFOCUSED = "document_query_refocused"
DOCUMENT_RECOVERY_ORIGIN = "documentation_recovery"
DOCUMENT_CYCLE_EXPORT_VERIFIED = "document_cycle_export_verified"
DOCUMENT_VERSION_CHECKED = "document_versions_checked"
VERSION_CHECK_ORIGIN = "document_version_check"
CITATION_ISSUES = {"irrelevant_citation", "mechanism_evidence_missing"}
FIXED_DOCUMENT_QUERY = re.compile(r"\bsearch_docs\b|\b(?:exact|specific|only)\s+(?:search\s+)?query\b"
                                 r"|(?:指定|固定|精确)(?:的)?(?:查询|检索)词", re.I)
SOURCE_RESTRICTION = re.compile(
    r"https?://|\bE[1-9][0-9]*\b|\b(?:only|solely|exclusively)\s+(?:cite|use|refer to)\b"
    r"|\b(?:cite|use)\s+only\b|\b(?:quote|verbatim)\b|(?:只|仅)(?:能|可)?(?:引用|使用)"
    r"|指定(?:来源|段落|章节|片段|文档|锚点)|逐字|原文", re.I,
)
DOC_VERSION = re.compile(r"\bpytorch\s+v?(\d+\.\d+(?:\.\d+)?)\b", re.I)
VERSION_ALTERNATIVE = re.compile(r"(?:\b(?:and|or|versus|vs\.?|through|to)\s+|[和与或至/])\s*v?(\d+\.\d+(?:\.\d+)?)\b", re.I)
SCOPE_DOC_VERSION = re.compile(r"\bpytorch\s+(?:versions?\s+)?v?(\d+\.\d+(?:\.\d+)?)\b", re.I)
DOC_VERSION_NEXT = re.compile(
    r"\s*(?:,|，|/|、|和|与|或|至|\b(?:and|or|versus|vs\.?|through|to)\b)"
    r"\s*(?:pytorch\s+)?v?(\d+\.\d+(?:\.\d+)?)\b(?!\.[0-9]|[0-9]|\s*(?:ms|us|ns|milliseconds?|seconds?)\b)",
    re.I,
)
DOC_VERSION_EXCLUDED = re.compile(
    r"\b(?:not|except|ignore|excluding|exclude|rather than|instead of)(?:\s+(?:the|using|use|version))?\s*$"
    r"|(?:不要使用|不用|排除|忽略|而非|而不是)\s*$",
    re.I,
)
DOC_INTENT = re.compile(r"\baccording to (?:the )?pytorch\b|\b(?:official (?:docs|documentation)|pytorch\s+"
                        r"(?:v?\d+(?:\.\d+)+\s+)?(?:docs|documentation|api))\b|官方文档|(?:根据|按照)\s*pytorch", re.I)

VERSIONED_DOC_INTENT = re.compile(r"\bofficial\s+(?:pytorch\s+)?(?:profiler\s+)?(?:docs?|documentation|apis?)\b"
                                  r"|官方(?:文档|资料|API)", re.I)


def requested_document_versions(question, sources):
    """Find exact PyTorch releases linked to a documentation request."""
    if ("official_docs" not in sources and not DOC_INTENT.search(question)
            and not VERSIONED_DOC_INTENT.search(question)):
        return ()
    selected = set()
    for label in SCOPE_DOC_VERSION.finditer(question):
        if DOC_VERSION_EXCLUDED.search(question[:label.start()]):
            continue
        selected.add(label[1])
        rest = question[label.end():]
        while additional := DOC_VERSION_NEXT.match(rest):
            selected.add(additional[1])
            rest = rest[additional.end():]
    return tuple(sorted(selected))


def documentation_matches(question):
    return [(fact, query) for pattern, fact, query in REQUESTS if re.search(pattern, question.casefold())]


VERSION_ROWS = re.compile(r"\b(?:in each version|for each version|per version|version by version|where available)\b"
                          r"|分别|逐版本|各版本", re.I)
MIXED_VERSION_SOURCES = re.compile(r"\b(?:source code|registered (?:trace|run|experiment)|raw (?:csv|trace)|"
                                   r"eager|warmup|kernel events?)\b|源码|实验数据|登记(?:运行|实验)|预热", re.I)
REQUIRE_ALL_VERSIONS = re.compile(r"\b(?:only (?:answer|respond|compare)|all[- ]or[- ]nothing|no partial|"
                                  r"(?:if|when|unless) (?:both|all|either|any))\b"
                                  r"|(?:仅|只有|必须|若|如果|任一|任意|任何)[^。！？；]{0,24}(?:证据|核验|版本)|不要部分", re.I)


@dataclass(frozen=True)
class DocumentVersionCheck:
    versions: tuple[str, ...]
    fact: str
    query: str
    allow_partial: bool

    def calls(self):
        return [{"function": {"name": "search_docs", "arguments": {"query": self.query, "version": version,
                                                                   "kind": "official_docs", "limit": 3}},
                 "origin": VERSION_CHECK_ORIGIN} for version in self.versions]

    def answer(self, trace, verifier):
        if len(trace) != len(self.versions):
            return None
        coverage, claims = [], []
        for index, (version, call, row) in enumerate(zip(self.versions, self.calls(), trace, strict=True)):
            requested = call["function"]["arguments"]
            if (row["event"] != "tool" or row.get("origin") != VERSION_CHECK_ORIGIN
                    or row["name"] != "search_docs" or row["arguments"] != requested or arguments(row) != requested):
                return None
            result = row["result"]
            checked = []
            if result["status"] == "ok":
                for citation in row["reference_ids"]:
                    checked = verified_options([{"kind": "documentation", "fact": self.fact, "version": version,
                                                  "citations": [citation]}], verifier)
                    if checked:
                        break
                status = "verified" if checked else "fact_unverified"
            else:
                code = result["error"]["code"]
                if code not in {"source_version_missing", "no_match"}:
                    return None
                status = code
            coverage.append({"version": version, "status": status, "trace_index": index})
            claims.extend(checked)
        gaps = [row for row in coverage if row["status"] != "verified"]
        status = "answered" if not gaps else ("partial_answer" if claims and self.allow_partial else "insufficient_evidence")
        answer = render(status, claims if status != "insufficient_evidence" else [])
        answer["document_coverage"] = {"fact": self.fact, "versions": coverage}
        if gaps:
            labels = {"source_version_missing": "资料库未登记该版本", "no_match": "未检索到匹配段落",
                      "fact_unverified": "已找到段落，所问事实仍缺少可核验引用"}
            problems = "。".join(f"PyTorch {row['version']} {labels[row['status']]}" for row in gaps)
            task = "版本对照" if len(self.versions) > 1 else "该版本的文档核验"
            answer["answer"] += f"\n{problems}。现有证据不足以完成{task}。"
        return answer


def document_version_check(question, version, sources, allowed):
    """Plan exact lookups for cross-release facts or the registered supplemental release."""
    if (set(sources) - {"official_docs"} or "search_docs" not in allowed
            or (not sources and MIXED_VERSION_SOURCES.search(question))
            or SOURCE_RESTRICTION.search(question) or FIXED_DOCUMENT_QUERY.search(question)
            or MULTI_DOC_EXCLUSION.search(question.casefold())):
        return None
    versions = requested_document_versions(question, sources)
    if version:
        if versions and versions != (version,):
            return None
        versions = (version,)
    facts = documentation_matches(question)
    if not 1 <= len(versions) <= 4 or any(len(item) > 24 for item in versions) or len(facts) != 1:
        return None
    fact, query = facts[0]
    if len(versions) == 1 and (versions[0] not in {"1.11.0", "2.5.1", "2.6"} or fact not in official_facts(versions[0])):
        return None
    return DocumentVersionCheck(versions, fact, query,
                                bool(VERSION_ROWS.search(question) and not REQUIRE_ALL_VERSIONS.search(question)))


def replay_document_version_check(result, sources):
    trace = result["trace"]
    plan = document_version_check(result["question"], result["document_version"], result["required_sources"], {"search_docs"})
    if (plan is None or result.get("claim_verification") is not True
            or trace[-1] != {"event": "answer_check", "code": DOCUMENT_VERSION_CHECKED}):
        return False
    evidence = {key: {field: value for field, value in row.items() if field != "id"} for key, row in sources.items()}
    expected = plan.answer(trace[:-1], VerifyClaims(evidence, trace[:-1], cohort=result["cohort"]))
    actual = {key: value for key, value in result["answer"].items() if key != "references"}
    return (expected == actual and expected["status"] == result["stop_reason"]
            and len(plan.versions) <= result["budget"]["max_tools"]
            and all(type(cell["trace_index"]) is int for cell in actual["document_coverage"]["versions"]))


def documentation_scope(question, version, sources):
    sources = set(sources)
    if (sources - {"official_docs"} or (not sources and not DOC_INTENT.search(question))
            or SOURCE_RESTRICTION.search(question)
            or MULTI_DOC_EXCLUSION.search(question.casefold())):
        return None
    versions = set(DOC_VERSION.findall(question))
    if version:
        versions.add(version)
    versions.update(VERSION_ALTERNATIVE.findall(question))
    facts = dict(documentation_matches(question))
    if len(versions) == 1 and facts:
        return versions.pop(), facts
    return None


def verified_cycle_export(question, version, sources, verifier):
    """Resolve an exact-version request for single and per-cycle Kineto export."""
    facts = {"profiler_export_trace", "profiler_export_each_cycle"}
    scope = documentation_scope(question, version, sources)
    if (scope is None or scope[1].keys() != facts or not re.search(r"\bkineto\b", question, re.I)
            or FIXED_DOCUMENT_QUERY.search(question)):
        return None
    release, matches = scope
    claims = []
    for fact in matches:
        for reference, source in verifier.evidence.items():
            if source["kind"] != "official_docs":
                continue
            checked = verified_options([{"kind": "documentation", "fact": fact, "version": release,
                                         "citations": [reference]}], verifier)
            if checked:
                claims.extend(checked)
                break
        else:
            return None
    return render("answered", claims)


def refocused_document_lookups(question, version, sources, proposal, issues, trace):
    """Search for supporting sections for the rejected facts in a scoped document answer."""
    scope = documentation_scope(question, version, sources)
    if (scope is None or FIXED_DOCUMENT_QUERY.search(question)
            or proposal.status != "answered" or not issues
            or any(type(issue.get("claim")) is not int or not 1 <= issue["claim"] <= len(proposal.claims)
                   or issue["code"] not in CITATION_ISSUES for issue in issues)
            or any(row.get("origin") == DOCUMENT_RECOVERY_ORIGIN for row in trace)):
        return []
    version, facts = scope
    if (len(proposal.claims) != len(facts) or any(claim.kind != "documentation" or claim.version != version
                                                 for claim in proposal.claims)
            or {claim.fact for claim in proposal.claims} != facts.keys()):
        return []
    scoped_searches = [row for row in trace if row.get("name") == "search_docs"
                       and arguments(row).get("version") == version and arguments(row).get("kind") == "official_docs"]
    if not any(row["result"]["status"] == "ok" for row in scoped_searches):
        return []
    searched = {arguments(row).get("query", "").casefold() for row in scoped_searches}
    queries = dict.fromkeys(facts[proposal.claims[issue["claim"] - 1].fact] for issue in issues)
    return [{"query": query, "version": version, "kind": "official_docs", "limit": 3}
            for query in queries if query.casefold() not in searched]


def repair_document_citations(question, version, sources, trace, verifier):
    """Check an unchanged model declaration with registered replacement citations."""
    scope = documentation_scope(question, version, sources)
    if scope is None:
        return None
    version, matches = scope
    facts = set(matches)
    latest = next(((index, row) for index, row in reversed(list(enumerate(trace)))
                   if row.get("event") in {"model", "model_error"}), None)
    if latest is None or latest[1]["event"] != "model":
        return None
    index, model = latest
    message = model.get("message")
    if not isinstance(message, dict) or message.get("tool_calls") or not isinstance(message.get("content"), str):
        return None
    try:
        proposal = ProposedAnswer.model_validate_json(unfence(message["content"]))
        if (proposal.status != "answered" or len(proposal.claims) != len(facts)
                or any(claim.kind != "documentation" or claim.version != version for claim in proposal.claims)
                or {claim.fact for claim in proposal.claims} != facts):
            return None
        _, issues = verifier.review(proposal)
        if not issues or any(issue["code"] not in CITATION_ISSUES for issue in issues):
            return None
        claims = list(proposal.claims)
        candidates = sorted((key for key, evidence in verifier.evidence.items() if evidence["kind"] == "official_docs"),
                            key=lambda key: int(key[1:]))
        for issue in issues:
            position = issue["claim"] - 1
            original = claims[position]

            def supports(citation):
                replacement = original.model_copy(update={"citations": [citation]})
                _, rejected = verifier.review(proposal.model_copy(update={"claims": [replacement]}))
                return not rejected

            valid = [citation for citation in original.citations if supports(citation)]
            if not valid:
                fallback = next((citation for citation in candidates if supports(citation)), None)
                if fallback is None:
                    return None
                valid = [fallback]
            claims[position] = original.model_copy(update={"citations": valid})
        checked, issues = verifier.review(proposal.model_copy(update={"claims": claims}))
        if not issues:
            return index, render("answered", checked) | {"citation_repair": {"model_trace_index": index}}
    except (ClaimError, ValueError):
        return None
    return None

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


def inferred_trace_document_scope(question):
    """Bind a prose-only request to one specified Trace and exact official doc version."""
    if (not DOC_INTENT.search(question) or not DOC_VERSION.search(question) or VERSION_ALTERNATIVE.search(question)
            or SOURCE_RESTRICTION.search(question)):
        return None
    sources = {"experiment", "official_docs"}
    plan = profile_documentation(question, None, None, sources, 8, {"summarize_trace", "search_docs"})
    if plan and not any(documentation_matches(clause) for clause in MULTI_DOC_EXCLUSION.findall(question.casefold())):
        return {"cohort": plan.run_id.split("/", 1)[0], "document_version": plan.version, "required_sources": sorted(sources)}


def profile_documentation(question, cohort, version, sources, budget, allowed):
    if sources != {"experiment", "official_docs"} or budget < 2 or not {"summarize_trace", "search_docs"} <= allowed:
        return None
    text = question.casefold()
    version_mentions = set(DOC_VERSION.findall(text))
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
