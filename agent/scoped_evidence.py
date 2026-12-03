"""Resolve explicitly scoped timing and protocol questions against registered runs."""

from dataclasses import dataclass
import re
import unicodedata

from .claim_verification import CONTROLLED, GPU_EVENT, LEGACY, SYNCHRONIZED_WALL, TIMING_PERCENTILES, VerifyClaims, render, trace_artifacts
from .evidence import LAPTOP_COHORT, NATIVE_LAPTOP, NATIVE_PROTOCOLS, NATIVE_WINDOWS, NATIVE_WSL
from .native_baseline import native_case, native_context
from .joint_evidence import (
    REQUIRED, arguments, pair_proofs, protocol_claim, protocol_queries, requested_condition, timing_claims, verified_options,
)

ORIGIN = "scoped_experiment"
NATIVE_CLOCK_CONFLICT = "native_timing_clock_order_conflict"
AMBIGUOUS_RTX3090_BATCH = "rtx3090_timing_batch_ambiguous"
VERIFIED_RTX3090_BATCH = "rtx3090_cohort_verified"
PRECISION = {"fp32": "float32", "float32": "float32", "fp16": "float16", "float16": "float16"}
RUN_ID = re.compile(r"(?<![a-z0-9_./-])([a-z0-9-]+/[0-9]{3}-[a-z0-9-]+)(?![a-z0-9_/-]|\.[a-z0-9])")
COHORT_ID = re.compile(r"(?<![a-z0-9_./-])([a-z0-9]{1,16}-(?:round\d{2}|p\d{2})-\d{8}-\d{2})"
                       r"(?![a-z0-9_/-]|\.[a-z0-9])", re.ASCII)
GPU_BASIS = re.compile(r"\b(?:(?:gpu|cuda)[ -]event|gpu_ms)\b|(?:gpu|cuda)\s*事件(?:计时)?",
                       re.ASCII | re.IGNORECASE)
WALL_BASIS = re.compile(r"\b(?:wall[ -]?(?:clock|time)|wall_ms|synchronized wall)\b|墙钟", re.ASCII | re.IGNORECASE)
OTHER_TIMING_BASIS = re.compile(r"\b(?:microseconds?|nanoseconds?|throughput|end[ -]to[ -]end|e2e|ttft|"
                                r"(?:cpu|host|request|service|http)[ -]latency)\b|微秒|纳秒|吞吐|端到端|主机延迟|请求延迟",
                                re.ASCII | re.IGNORECASE)
TIMING_CLAUSE = re.compile(r"\band\b|以及|和|与|[,，、;；]", re.ASCII | re.IGNORECASE)
CLOCK_EXCLUSION = r"(?:ignore\b|omit\b|exclude\b|excluding\b|except\b|without\b|rather than\b|instead of\b|do not\b|don't\b|not\b|忽略|排除|不要|不计|无需)"
CLOCK_BREAK = re.compile(
    rf"(\b(?:and|plus|but)\b|以及|和|与|但是|[、;；/／|。！？!?()（）]|\.(?![0-9])|"
    rf"\s+(?=(?:without|rather than|instead of)\b)|"
    rf"[,，](?=\s*(?:please\s+|请\s*)?{CLOCK_EXCLUSION}))",
    re.ASCII | re.IGNORECASE,
)
NEGATED_CLOCK = re.compile(rf"^\s*(?:please\s+|请\s*)?{CLOCK_EXCLUSION}", re.ASCII | re.IGNORECASE)
SHARED_CLOCKS = re.compile(
    r"\bboth\s+(?:the\s+)?(?:clocks?|timing (?:bases|clocks)|(?:gpu|cuda)[ -]event|"
    r"wall[ -]?(?:clock|time)|synchronized wall)\b|两种(?:计时|时钟|口径)|两个(?:时钟|口径)|双时钟",
    re.ASCII | re.IGNORECASE,
)
CLOCK_PATTERNS = ((GPU_EVENT, GPU_BASIS), (SYNCHRONIZED_WALL, WALL_BASIS))
TIMING_CLOCK_BINDING_AMBIGUOUS = "timing_clock_binding_ambiguous"
CLOCK_CONTINUATIONS = {"and", "plus", "以及", "和", "与", "、"}
ROUND_WORDS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "一": 0, "二": 1, "三": 2, "四": 3,
               "首轮": 0, "次轮": 1}
ENGLISH_ROUND = r"(?:first|second|third|fourth)"
NATIVE_ROUND = re.compile(
    rf"\bround\s*(?P<index>[0-9]+)\b|第\s*(?P<number>[0-9]+)\s*轮"
    rf"|\b(?P<english>{ENGLISH_ROUND}(?:\s+and\s+{ENGLISH_ROUND})*)[ -]+rounds?\b"
    rf"|第\s*(?P<chinese>[一二三四])\s*轮|(?P<short>首轮|次轮)", re.ASCII)
DIMENSION_NUMBER = r"([0-9]{1,7})(?![a-z0-9_]|\.[0-9])"
DIMENSION_VALUES = rf"\s*[:=：]?\s*{DIMENSION_NUMBER}(?:\s*(?:[-/–~]|\b(?:and|or)\b|或|至)\s*{DIMENSION_NUMBER})?"
BATCH_SIZE = re.compile(rf"(?:\bbatch[ -]+size|批量(?:大小)?){DIMENSION_VALUES}", re.ASCII)
SEQUENCE_LENGTH = re.compile(rf"(?:\bsequence[ -]+length|序列长度){DIMENSION_VALUES}", re.ASCII)
PERCENTILE_NUMBER = r"(?:0|[1-9][0-9]{0,2})(?:\.[0-9]{1,6})?"
PERCENTILE_MENTION = re.compile(
    rf"\bp(?P<symbol>{PERCENTILE_NUMBER})(?![a-z0-9_]|\.[0-9])|"
    rf"(?<![a-z0-9_.])(?P<english>{PERCENTILE_NUMBER})(?:st|nd|rd|th)?[ -]+percentiles?\b|"
    rf"(?<![a-z0-9_.])(?:第\s*)?(?P<chinese>{PERCENTILE_NUMBER})\s*百分位(?:数)?",
    re.ASCII | re.IGNORECASE,
)
BARE_PERCENTILE = re.compile(
    rf"\s*(?:p{PERCENTILE_NUMBER}|{PERCENTILE_NUMBER}(?:st|nd|rd|th)?[ -]+percentiles?"
    rf"|(?:第\s*)?{PERCENTILE_NUMBER}\s*百分位(?:数)?)\s*[,，]?\s*",
    re.ASCII | re.IGNORECASE,
)
OTHER_SOURCE_REQUEST = re.compile(
    r"\b(?:docs?|documentation|source code|implementation|api)\b|文档|源码|实现", re.ASCII | re.IGNORECASE)
TIMING_COMPARISON = re.compile(r"\bcompar(?:e|ing|ison)\b|对比|比较", re.ASCII)
TIMING_PLATFORM = re.compile(r"\b(?:windows|wsl\d*|linux|ubuntu)\b", re.ASCII)
TIMING_DEVICE = re.compile(r"\brtx[ -]+([0-9]{4})\b|(?<![a-z0-9_-])(3090|4070)(?![a-z0-9_-])", re.ASCII)
TIMING_ALIAS = re.compile(
    r"(?P<controlled>(?<![a-z0-9_-])p00(?![a-z0-9_-]))"
    r"|(?P<legacy>\b(?:legacy(?:[- ]timing)?[- ]protocol|round[ -]?02)\b|旧(?:计时)?协议|旧批次)", re.ASCII)
COHORT_EXCLUSION = re.compile(
    r"\b(?:exclud\w*|except|avoid|without|not(?: use)?|don't use|instead of|ignore)"
    r"(?:\s+(?:using|the)){0,2}(?:\s+(?:batch|cohort|protocol))?\s*[:=：]?\s*[`\"']?$"
    r"|(?:排除|不使用|不要用|而非|并非)(?:\s*批次)?\s*[:=：]?\s*[`\"']?$", re.ASCII)


def explicit_percentiles(text):
    description = unicodedata.normalize("NFKC", text).casefold()
    description = COHORT_ID.sub("", RUN_ID.sub("", description))
    selected = set()
    for match in PERCENTILE_MENTION.finditer(description):
        whole, _, fraction = match[match.lastgroup].partition(".")
        fraction = fraction.rstrip("0")
        selected.add(f"p{whole}.{fraction}" if fraction else f"p{whole}")
    return tuple(sorted(selected))


def timing_request_percentiles(question):
    text = question.casefold()
    modes = requested_timing_modes(text)
    if len(modes) == 2 or (modes and (GPU_BASIS.search(text) or WALL_BASIS.search(text) or OTHER_TIMING_BASIS.search(text))):
        requested = explicit_percentiles(text)
        bases = timing_basis_requests(text, requested) if requested else ()
        return tuple(sorted({field for _, fields in bases for field in fields})) if bases else requested
    return ()


def requested_timing_modes(text):
    return tuple(mode for mode in ("eager", "graph") if re.search(rf"\b{mode}\b", text, re.ASCII | re.IGNORECASE))


def timing_clock_clauses(question):
    # Remove exact run and batch IDs before splitting slashes, periods, or conjunctions.
    description = COHORT_ID.sub(" ", RUN_ID.sub(" ", unicodedata.normalize("NFKC", question).casefold()))
    pieces = CLOCK_BREAK.split(description)
    for separator, part in zip(["", *pieces[1::2]], pieces[::2]):
        clocks = {basis for basis, pattern in CLOCK_PATTERNS if pattern.search(part)}
        if len(clocks) < 2:
            yield separator, part
            continue
        fragments = re.split(r"[,，]", part)
        if len(fragments) > 1 and all(
            len([basis for basis, pattern in CLOCK_PATTERNS if pattern.search(fragment)]) == 1
            and explicit_percentiles(fragment) for fragment in fragments
        ):
            for fragment in fragments:
                yield ",", fragment
        else:
            yield separator, part


def timing_basis_requests(question, percentiles):
    """Bind each percentile to the named clock. An empty result requires clarification."""
    paired = {}
    excluded = set()
    shown = set()
    inherited = None
    for separator, clause in timing_clock_clauses(question):
        clocks = {basis for basis, pattern in CLOCK_PATTERNS if pattern.search(clause)}
        selected = set(explicit_percentiles(clause)).intersection(percentiles)
        if not clocks:
            shown.update(selected)
            if inherited and separator in CLOCK_CONTINUATIONS and BARE_PERCENTILE.fullmatch(clause):
                paired[inherited].update(selected)
                continue
        elif NEGATED_CLOCK.search(clause):
            excluded.update(clocks)
        else:
            shown.update(selected)
            for clock in clocks:
                paired.setdefault(clock, set()).update(selected if len(clocks) == 1 else ())
            if len(clocks) == 1 and selected:
                inherited = next(iter(clocks))
                continue
        inherited = None
    if set(paired) & excluded:
        return ()
    available = tuple(value for value in percentiles if value in shown)
    if not shown and not explicit_percentiles(question):
        available = percentiles
    if not paired:
        return ((GPU_EVENT, available),) if available and not excluded else ()
    if not available:
        return ()
    if len(paired) == 1 or len(available) == 1:
        return tuple((clock, available) for clock, _ in CLOCK_PATTERNS if clock in paired)
    if all(paired.values()) and set.union(*paired.values()) == set(available):
        return tuple((clock, tuple(sorted(paired[clock]))) for clock, _ in CLOCK_PATTERNS if clock in paired)
    assigned = {frozenset(fields) for fields in paired.values() if fields}
    if SHARED_CLOCKS.search(question) and len(assigned) <= 1:
        return tuple((clock, available) for clock, _ in CLOCK_PATTERNS if clock in paired)
    return ()


def named_timing_cohort(question):
    """Bind an explicit catalog ID or an unambiguous project protocol name."""
    text = question.casefold()
    if not explicit_percentiles(text) and not re.search(r"\btiming\b|中位数|计时", text, re.ASCII):
        return None
    matches = list(COHORT_ID.finditer(text))
    if (not matches and not RUN_ID.search(text) and not TIMING_PLATFORM.search(text)
        and len(requested_timing_modes(text)) == 2 and TIMING_COMPARISON.search(text)):
        aliases = list(TIMING_ALIAS.finditer(text))
        kinds = {match.lastgroup for match in aliases}
        if len(kinds) == 1 and not any(COHORT_EXCLUSION.search(text[:match.start()]) for match in aliases):
            return CONTROLLED if kinds == {"controlled"} else LEGACY
    cohorts = {match[0] for match in matches}
    if len(cohorts) != 1 or any(run.split("/", 1)[0] not in cohorts for run in RUN_ID.findall(text)):
        return None
    prefixes = [text[:match.start()] for match in matches]
    if any(COHORT_EXCLUSION.search(prefix) for prefix in prefixes):
        return None
    if any(re.search(r"\b(?:cohort|batch|in|from|using|use|only|for)\b\s*[:=：]?\s*[`\"']?$|"
                     r"(?:批次|在|使用|仅用|仅限)\s*[:=：]?\s*[`\"']?$", prefix, re.ASCII)
           for prefix in prefixes):
        return cohorts.pop()


JOINT_CODE_REQUEST = re.compile(r"\b(?:registered code|source code|old probe|timing (?:probe|script))\b|源码|代码|探针脚本",
                                re.ASCII)
JOINT_DOC_REQUEST = re.compile(
    r"\bpytorch\s+v?2\.7(?![.0-9])\s+(?:official\s+)?(?:docs?\b|documentation\b|document\b|官方文档|文档)"
    r"|官方文档\s*pytorch\s+v?2\.7(?![.0-9])",
    re.ASCII,
)
JOINT_MULTIPLE_VERSIONS = re.compile(
    r"\bpytorch\s+v?\d+\.\d+(?:\.\d+)?\s*(?:/|和|或|与|至|(?:and|or|vs\.?)\b)\s*v?\d+\.\d+"
    r"|\bpytorch\s+v?(?!2\.7(?![.0-9]))\d+\.\d+",
    re.ASCII,
)
JOINT_REPLAY = re.compile(r"\b(?:graph replay|cudagraphlaunch)\b|图重放", re.ASCII)
JOINT_NEGATION = re.compile(
    r"\b(?:without|skip|omit|exclude|ignore|no need for|do not|don't|rather than)\b"
    r"[^.!?;。！？；]{0,40}(?=\b(?:code|probe|pytorch|documentation|docs|graph)\b)"
    r"|(?:无需|忽略|排除|不要|不需要)[^。！？；]{0,32}(?=代码|源码|探针|文档|图重放)",
    re.ASCII,
)


def inferred_joint_scope(question, sources):
    """Read an explicit three-source request which only supplied its prose."""
    if sources:
        return None
    text = question.casefold()
    if (not TIMING_COMPARISON.search(text) or not requested_condition(text)
            or explicit_percentiles(text) != ("p50",) or WALL_BASIS.search(text) or OTHER_TIMING_BASIS.search(text)
            or RUN_ID.search(text) or TIMING_PLATFORM.search(text) or {mode for mode in requested_timing_modes(text)} != {"eager", "graph"}
            or not JOINT_CODE_REQUEST.search(text) or not JOINT_DOC_REQUEST.search(text) or not JOINT_REPLAY.search(text)
            or JOINT_MULTIPLE_VERSIONS.search(text) or JOINT_NEGATION.search(text)
            or any((match[1] or match[2]) != "3090" for match in TIMING_DEVICE.finditer(text))):
        return None
    aliases = list(TIMING_ALIAS.finditer(text))
    cohorts = {match[0] for match in COHORT_ID.finditer(text)}
    kinds = {match.lastgroup for match in aliases}
    if len(kinds) > 1 or any(COHORT_EXCLUSION.search(text[:match.start()]) for match in aliases):
        return None
    # Some requests name Round 2 as the heading, before mentioning eager and Graph later.
    if re.match(r"(?:for |in )?round[ -]2\b", text):
        kinds.add("legacy")
    if len(kinds) > 1 or len(cohorts) > 1 or cohorts - {LEGACY, CONTROLLED}:
        return None
    named = next(iter(cohorts), None)
    alias = LEGACY if kinds == {"legacy"} else CONTROLLED if kinds == {"controlled"} else None
    if (named and alias and named != alias) or (not named and not alias):
        return None
    if any(COHORT_EXCLUSION.search(text[:match.start()]) for match in COHORT_ID.finditer(text)):
        return None
    return {"cohort": named or alias, "document_version": "2.7", "required_sources": sorted(REQUIRED)}


def planned(name, args):
    return {"function": {"name": name, "arguments": args}, "origin": ORIGIN}


@dataclass(frozen=True)
class ScopedExperiment:
    cohort: str
    scope: str
    batch: int
    sequence: int
    precision: str | None
    warmup: int | None
    protocol_only: bool
    percentiles: tuple[str, ...] = ("p50",)
    basis_requests: tuple = ()

    def start(self):
        shape = f"{self.scope}-b{self.batch}-s{self.sequence}"
        filters = {"cohort": self.cohort, "shape": shape, "limit": 18}
        if self.warmup is not None:
            filters["warmup"] = self.warmup
        if self.precision is not None:
            filters["case"] = shape + ("-fp16" if self.precision == "float16" else "")
        return planned("list_runs", filters)

    @staticmethod
    def pair(result):
        if result["status"] != "ok":
            return {}
        data = result["data"]
        if len(data["runs"]) != data["matches"]:
            return {}
        rows = [row for row in data["runs"] if row["mode"] in {"eager", "graph"}]
        if len({(row["case"], row["warmup"], row["protocol"]) for row in rows}) != 1:
            return {}
        pair = {}
        for row in rows:
            pair.setdefault(row["mode"], row)
        return pair if set(pair) == {"eager", "graph"} else {}

    def followups(self, result, trace=()):
        pair = self.pair(result)
        if not pair:
            return []
        eager, graph = pair["eager"]["id"], pair["graph"]["id"]
        if not self.protocol_only:
            return [planned("compare_runs", {"baseline_id": eager, "treatment_id": graph})]
        return [
            *(planned("get_run_config", {"run_id": run_id}) for run_id in (eager, graph)),
            *(planned("search_code", args) for _, args in protocol_queries(self.cohort, graph)),
        ]

    def matches(self, condition, warmup):
        return ((self.warmup is None or warmup == self.warmup)
                and (condition["scope"], condition["batch"], condition["sequence"], condition["warmup"])
                == (self.scope, self.batch, self.sequence, warmup)
                and (self.precision is None or condition["dtype"] == self.precision))

    def timing_receipts(self, trace):
        filters = self.start()["function"]["arguments"]
        position, listing = next(((index, row["result"]) for index, row in enumerate(trace)
                                  if row.get("name") == "list_runs" and arguments(row) == filters), (-1, None))
        pair = self.pair(listing) if listing is not None else {}
        if not pair:
            return
        eager, graph = pair["eager"], pair["graph"]
        for index, row in enumerate(trace[position + 1:], position + 1):
            if row.get("name") != "compare_runs" or row["result"]["status"] != "ok" or "receipt" not in row:
                continue
            condition = row["result"]["data"]["condition"]
            args = arguments(row)
            if ((args["baseline_id"], args["treatment_id"]) == (eager["id"], graph["id"])
                and (condition["cohort"], condition["case"], condition["protocol"])
                == (self.cohort, eager["case"], eager["protocol"])
                and self.matches(condition, eager["warmup"])):
                yield index, row

    def options(self, trace, verifier):
        events = [row for row in trace if row.get("origin") == ORIGIN]
        if not self.protocol_only:
            for _, row in self.timing_receipts(events):
                requests = self.basis_requests or ((GPU_EVENT, self.percentiles),)
                if claims := timing_claims(row, requests):
                    return verified_options(claims, verifier)
            return []
        listing = next((row["result"] for row in events if row["name"] == "list_runs"), None)
        pair = self.pair(listing) if listing else {}
        if not pair:
            return []
        eager, graph = pair["eager"], pair["graph"]
        wanted = {eager["id"], graph["id"]}
        configs = {}
        for row in events:
            if row["name"] == "get_run_config" and "receipt" in row:
                args = row["result"]["data"]["args"]
                config = pair.get(args["mode"])
                if (config and arguments(row)["run_id"] == config["id"]
                    and self.matches(args, config["warmup"])):
                    configs[config["id"]] = args
        if set(configs) != wanted or len({row["dtype"] for row in configs.values()}) != 1:
            return []
        code, refs, _ = pair_proofs(self.cohort, wanted, verifier)
        if set(refs) != wanted:
            return []
        claim = protocol_claim(self.cohort, code, refs, list(refs.values()))
        return verified_options([claim], verifier) if claim else []


@dataclass(frozen=True)
class ComparisonRosters:
    plans: tuple[ScopedExperiment, ScopedExperiment]
    measurement_counts = (2,)

    def start(self):
        return self.plans[0].start()

    def rosters(self, trace):
        checked = []
        for plan in self.plans:
            filters = plan.start()["function"]["arguments"]
            matches = [(index, event["result"]) for index, event in enumerate(trace)
                       if event.get("name") == "list_runs" and arguments(event) == filters]
            if len(matches) != 1:
                return None
            index, result = matches[0]
            if result["status"] == "error" and result["error"]["code"] == "no_runs":
                checked.append((plan, index, {}))
                continue
            if result["status"] != "ok" or len(result["data"]["runs"]) != result["data"]["matches"]:
                return None
            rows = result["data"]["runs"]
            if any(not row["id"].startswith(plan.cohort + "/") or row["case"] != filters["case"]
                   or row["warmup"] != filters["warmup"] for row in rows):
                return None
            pair = plan.pair(result)
            if not pair and {"eager", "graph"} <= {row["mode"] for row in rows}:
                return None
            checked.append((plan, index, pair))
        return checked

    def candidates(self, trace):
        return [(plan, index, pair) for plan, index, pair in self.rosters(trace) or () if pair]

    def followups(self, result, trace):
        if arguments(trace[-1]) == self.start()["function"]["arguments"]:
            return [self.plans[1].start()]
        candidates = self.candidates(trace)
        if len(candidates) in self.measurement_counts:
            return [call for plan, index, _ in candidates for call in plan.followups(trace[index]["result"])]
        return []


class RTX3090Comparison(ComparisonRosters):
    measurement_counts = (1,)

    def options(self, trace, verifier):
        candidates = self.candidates(trace)
        return candidates[0][0].options(trace, verifier) if len(candidates) == 1 else []

    def clarification(self, trace):
        candidates = self.candidates(trace)
        if len(candidates) != 2:
            return None
        choices = [{"cohort": plan.cohort, "trace_index": index, "baseline_id": pair["eager"]["id"],
                    "treatment_id": pair["graph"]["id"]} for plan, index, pair in candidates]
        return render("insufficient_evidence", []) | {
            "answer": (f"RTX 3090 登记了两套符合条件的计时批次。请指定旧协议批次 {LEGACY}"
                       f" 或 P00 批次 {CONTROLLED}，再复算 eager 与 CUDA Graph 的差异。"),
            "refusal_evidence": {"code": AMBIGUOUS_RTX3090_BATCH, "candidates": choices},
        }


def rtx3090_comparison(question, cohort, sources, budget, allowed):
    text = question.casefold()
    devices = list(TIMING_DEVICE.finditer(text))
    if (cohort or sources - {"experiment"} or budget < 2 or not {"list_runs", "compare_runs"} <= allowed
        or {match[1] or match[2] for match in devices} != {"3090"} or len(requested_timing_modes(text)) != 2
        or any(COHORT_EXCLUSION.search(text[:match.start()]) for match in devices)
        or RUN_ID.search(text) or COHORT_ID.search(text) or TIMING_ALIAS.search(text) or TIMING_PLATFORM.search(text)
        or OTHER_SOURCE_REQUEST.search(text) or not TIMING_COMPARISON.search(text)):
        return None
    shape = experiment_shape(text)
    if not shape or shape[-2] is None or shape[-1] is None:
        return None
    plans = [scoped_experiment(question, code, sources, budget, allowed, named=True)
             for code in (LEGACY, CONTROLLED)]
    if all(plans):
        return RTX3090Comparison((plans[0], plans[1]))


def replay_rtx3090_comparison(result, sources, marker):
    route = rtx3090_comparison(result["question"], result["cohort"], set(result["required_sources"]),
                               result["budget"]["max_tools"], {"list_runs", "compare_runs"})
    if not route or result.get("claim_verification") is not True:
        return False
    trace = result["trace"]
    if marker == AMBIGUOUS_RTX3090_BATCH:
        expected = route.clarification(trace)
    else:
        evidence = {key: {name: val for name, val in item.items() if name != "id"} for key, item in sources.items()}
        options = route.options(trace, VerifyClaims(evidence, trace, cohort=result["cohort"], docs_version=result["document_version"]))
        expected = render("answered", options) if options else None
    return (expected is not None and result["stop_reason"] == expected["status"]
            and expected == {key: value for key, value in result["answer"].items() if key != "references"})


def experiment_shape(text):
    scopes = set(re.findall(r"\b(encoder|ffn)\b", text, re.ASCII))
    if "编码器" in text:
        scopes.add("encoder")
    shapes = {(int(b), int(s)) for b, s in re.findall(r"\bb(\d{1,7})\s*[/ -]\s*s(\d{1,7})\b", text, re.ASCII)}
    batches = {int(value) for match in BATCH_SIZE.findall(text) for value in match if value}
    sequences = {int(value) for match in SEQUENCE_LENGTH.findall(text) for value in match if value}
    if len(batches) > 1 or len(sequences) > 1:
        return None
    if any((batches and batch not in batches) or (sequences and sequence not in sequences)
           for batch, sequence in shapes):
        return None
    if batches and sequences:
        shapes.add((next(iter(batches)), next(iter(sequences))))
    warmups = {int(next(value for value in parts if value)) for parts in re.findall(
        r"(\d+)\s*次(?:正式)?预热|(?:正式)?预热\s*(\d+)\s*次|warmup[ =-]*(\d+)\b"
        r"|\b(\d+)\s+warmups?\b|\bw(\d+)\b", text, re.ASCII)}
    precisions = {PRECISION.get(word) for word in re.findall(
        r"\b(?:bfloat\d+|bf\d+|float\d+|fp\d+|tf32|half|double|u?int\d+)\b", text, re.ASCII)}
    if len(scopes) != 1 or len(shapes) != 1 or len(warmups) > 1 or len(precisions) > 1 or None in precisions:
        return None
    batch, sequence = shapes.pop()
    warmup = warmups.pop() if warmups else None
    if batch and sequence and (warmup is None or 1 <= warmup <= 1000):
        return scopes.pop(), batch, sequence, next(iter(precisions), None), warmup


@dataclass(frozen=True)
class CrossComparison:
    filters: tuple[dict, dict]

    def start(self):
        return planned("list_runs", self.filters[0])

    def followups(self, result, trace):
        seen = [item for item in trace if item.get("origin") == ORIGIN and item["name"] == "list_runs"]
        if len(seen) not in (1, 2) or arguments(seen[-1]) != self.filters[len(seen) - 1]:
            return []
        expected = self.filters[len(seen) - 1]
        if result["status"] != "ok":
            return []
        data = result["data"]
        rows = data["runs"]
        if not rows or len(rows) != data["matches"] or any(
            row["mode"] != expected["mode"] or row["case"] != expected["case"]
            or row["warmup"] != expected["warmup"] or not row["id"].startswith(expected["cohort"] + "/")
            for row in rows
        ) or len({row["protocol"] for row in rows}) != 1:
            return []
        if len(seen) == 1:
            return [planned("list_runs", self.filters[1])]
        baseline = seen[0]["result"]["data"]["runs"][0]
        treatment = rows[0]
        if baseline["protocol"] != treatment["protocol"]:
            return [planned("compare_runs", {"baseline_id": baseline["id"], "treatment_id": treatment["id"]})]
        return []

    def refusal(self, trace):
        for index, row in enumerate(trace):
            if row.get("origin") != ORIGIN or row["name"] != "compare_runs":
                continue
            error = row["result"].get("error")
            if error and error["code"] == "config_conflict":
                answer = render("insufficient_evidence", [])
                answer["answer"] = "两条登记运行采用不同的计时协议。比较工具核对配置后拒绝配对，因此不能给出这组运行的有效加速百分比。"
                answer["refusal_evidence"] = {"trace_index": index, "tool": "compare_runs", "code": error["code"],
                                              **arguments(row)}
                return answer


def cross_comparison(question, cohort, sources, budget, allowed):
    if cohort is not None or sources != {"experiment"} or budget < 3 or not {"list_runs", "compare_runs"} <= allowed:
        return None
    text = question.casefold()
    old = re.findall(r"\b(?:round[ -]*0?2|legacy)\s+(eager|(?:cuda\s+)?graph)\b", text, re.ASCII)
    new = re.findall(r"\bp00\s+(eager|(?:cuda\s+)?graph)\b", text, re.ASCII)
    shape = experiment_shape(text)
    if len(old) != 1 or len(new) != 1 or not shape or not re.search(r"compar|speedup|percentage|对比|比较|加速", text):
        return None
    modes = [item.split()[-1] for item in (*old, *new)]
    if set(modes) != {"eager", "graph"} or shape[-1] is None or shape[-2] is None:
        return None
    filters = []
    for batch_id, mode in zip((LEGACY, CONTROLLED), modes):
        listing = ScopedExperiment(batch_id, *shape, protocol_only=False).start()["function"]["arguments"]
        filters.append({**listing, "mode": mode})
    filters.sort(key=lambda row: row["mode"] != "eager")
    return CrossComparison(tuple(filters))


@dataclass(frozen=True)
class ExactComparison:
    baseline_id: str
    treatment_id: str
    percentiles: tuple[str, ...] = ("p50",)
    basis_requests: tuple = ()

    @property
    def pair(self):
        return {"baseline_id": self.baseline_id, "treatment_id": self.treatment_id}

    def start(self):
        return planned("compare_runs", self.pair)

    def options(self, trace, verifier):
        for _, row in self.receipts(trace):
            requests = self.basis_requests or ((GPU_EVENT, self.percentiles),)
            if row["result"]["status"] == "ok" and (claims := timing_claims(row, requests)):
                return verified_options(claims, verifier)
        return []

    def receipts(self, trace, *, scoped=True):
        for index, row in enumerate(trace):
            if (not scoped or row.get("origin") == ORIGIN) and row.get("name") == "compare_runs" and all(
                arguments(row).get(key) == value for key, value in self.pair.items()
            ):
                yield index, row

    def refusal(self, trace):
        for index, row in self.receipts(trace):
            error = row["result"].get("error")
            if error and error["code"] in {"config_conflict", "unknown_run"}:
                answer = render("insufficient_evidence", [])
                metrics = "/".join(value.upper() for value in self.percentiles)
                answer["answer"] = (f"指定运行缺少登记记录，无法计算这组 {metrics} 差异。"
                    if error["code"] == "unknown_run" else
                    f"比较工具拒绝这对运行。指定记录的计时配置或类型不兼容，无法计算可比的 {metrics} 差异。")
                answer["refusal_evidence"] = {"trace_index": index, "tool": "compare_runs",
                                              "code": error["code"], **self.pair}
                return answer
        return None


def exact_comparison(question, cohort, sources, allowed, *, allow_unregistered_metrics=False):
    if (sources - {"experiment"} or "compare_runs" not in allowed
            or (not sources and OTHER_SOURCE_REQUEST.search(question))):
        return None
    text = question.casefold()
    percentiles = explicit_percentiles(text)
    if not re.search(r"compar|对比|比较", text) or not (percentiles or re.search(r"median|中位数", text)):
        return None
    percentiles = percentiles or ("p50",)
    bases = timing_basis_requests(text, percentiles)
    if not bases:
        return None
    percentiles = tuple(sorted({field for _, fields in bases for field in fields}))
    description = RUN_ID.sub("", text)
    if ((not allow_unregistered_metrics
         and (set(percentiles) - set(TIMING_PERCENTILES) or OTHER_TIMING_BASIS.search(description)))
        or re.search(r"\b(?:do not|don't|never) compare\b", text)):
        return None
    identifiers = list(RUN_ID.finditer(text))
    if len(identifiers) != 2 or identifiers[0][0] == identifiers[1][0]:
        return None
    roles = {}
    for match in identifiers:
        before = text[max(0, match.start() - 28):match.start()].rstrip(chr(96) + '"')
        after = text[match.end():match.end() + 32].lstrip(chr(96) + '"')
        found = [name for name, aliases in (("baseline_id", "baseline|基线"), ("treatment_id", "treatment|处理组"))
                 if re.search(rf"(?:{aliases})(?: (?:run|id))?\s*[:=：]?\s*$", before)
                 or re.match(rf"\s+as (?:the )?(?:{aliases})(?![a-z])", after)]
        if len(found) != 1 or found[0] in roles or (cohort and match[0].split("/", 1)[0] != cohort):
            return None
        roles[found[0]] = match[0]
    return ExactComparison(**roles, percentiles=percentiles, basis_requests=bases)


@dataclass(frozen=True)
class ProfileTrace:
    run_id: str

    def start(self):
        return planned("summarize_trace", {"run_id": self.run_id})

    def options(self, trace, verifier):
        for event in trace:
            if event.get("origin") == ORIGIN and (checked := self.checked_receipt(event, verifier)):
                return checked
        return []

    def checked_receipt(self, event, verifier):
        if (event.get("name") != "summarize_trace" or "receipt" not in event
            or arguments(event)["run_id"] != self.run_id):
            return []
        wanted = {f"{self.run_id}/{filename}" for filename in trace_artifacts(self.run_id)}
        refs = [ref for ref in event["reference_ids"] if verifier.evidence[ref]["source_id"] in wanted]
        if len(refs) != len(wanted):
            return []
        return verified_options([{"kind": "trace_summary", "run_id": self.run_id,
                                  "receipt": event["receipt"], "citations": refs}], verifier)


def profile_trace(question, cohort, sources, allowed):
    if sources != {"experiment"} or "summarize_trace" not in allowed:
        return None
    ids = set(RUN_ID.findall(question.casefold()))
    if len(ids) == 1 and re.search(r"profiler|trace|kernel|跟踪", question, re.IGNORECASE):
        run_id = ids.pop()
        batch = run_id.split("/", 1)[0]
        if batch in {LEGACY, CONTROLLED, LAPTOP_COHORT, *NATIVE_PROTOCOLS} and (cohort is None or cohort == batch):
            return ProfileTrace(run_id)


@dataclass(frozen=True)
class NativeTimingScope:
    cohort: str
    selections: tuple[tuple[int | None, str, tuple[str, ...]], ...]
    run_id: str | None = None
    case: str | None = None
    platform_conflict: bool = False

    def start(self):
        if self.run_id:
            return planned("get_run_config", {"run_id":self.run_id})
        return planned("list_runs", {"cohort":self.cohort,"case":self.case,"mode":"eager"})

    def accepts(self, run_id):
        if self.run_id:
            return run_id == self.run_id
        if not isinstance(run_id, str) or not run_id.startswith(self.cohort+"/"):
            return False
        return run_id.split("/",1)[1][4:] == f"{self.case}-eager-w10-p0"

    def followups(self, result, trace=()):
        if result["status"] != "ok":
            return []
        candidates = [row["id"] for row in result["data"]["runs"] if self.accepts(row["id"])]
        return [planned("get_run_config", {"run_id": candidates[0]})] if len(candidates) == 1 else []

    def clock_refusal(self, trace):
        if self.cohort != NATIVE_LAPTOP or self.platform_conflict:
            return None
        requested = {round_ for selection, _, _ in self.selections
                     for round_ in ((0, 1) if selection is None else (selection,))}
        for event in trace:
            if (event.get("name") == "get_run_config" and event.get("receipt")
                    and self.accepts(arguments(event).get("run_id"))):
                excluded = [row for row in event["result"]["data"].get("excluded_timing_rounds", ())
                            if row["round"] in requested and type(row["clock_order_violations"]) is int
                            and row["samples"] == 50 and 0 < row["clock_order_violations"] <= row["samples"]]
                if excluded:
                    rounds = "、".join(str(row["round"] + 1) for row in excluded)
                    return render("insufficient_evidence", []) | {
                        "answer": f"第 {rounds} 轮原始样本存在 GPU Event 与同步墙钟的时钟顺序异常，无法核验这组计时请求。",
                        "citations": event["reference_ids"],
                        "refusal_evidence": {"code": NATIVE_CLOCK_CONFLICT, "run_id": arguments(event)["run_id"],
                                             "excluded_rounds": excluded},
                    }
                break
        return None

    def covers(self, answer):
        expected = {(round_, basis, percentile) for selection, basis, percentiles in self.selections
                    for round_ in ((0, 1) if selection is None else (selection,)) for percentile in percentiles}
        claims = answer["claims"]
        if any(not self.accepts(row["claim"].get("run_id")) or not row.get("native_metrics") for row in claims):
            return False
        actual = [(metric["round"], metric["basis"], metric["percentile"]) for row in claims for metric in row["native_metrics"]]
        return bool(expected) and len(actual) == len(expected) and set(actual) == expected

    def options(self, trace, verifier):
        for event in trace:
            if (event.get("origin") == ORIGIN and event.get("name") == "get_run_config" and event.get("receipt")
                and self.accepts(arguments(event).get("run_id"))):
                claims = [{"kind":"native_timing","run_id":arguments(event)["run_id"],"receipt":event["receipt"],
                           "basis":basis,"percentiles":list(percentiles),"round":round_,
                           "citations":event["reference_ids"]} for round_,basis,percentiles in self.selections]
                return verified_options(claims,verifier) if claims else []
        return []


def native_rounds(text):
    rounds = set()
    for match in NATIVE_ROUND.finditer(unicodedata.normalize("NFKC", text).casefold()):
        if match["index"] is not None:
            rounds.add(int(match["index"]))
        elif match["number"] is not None:
            rounds.add(int(match["number"]) - 1)
        else:
            rounds.update(ROUND_WORDS[word] for word in re.split(r"\s+and\s+", match[match.lastgroup]))
    return rounds


def native_selections(text, percentiles, rounds):
    bases = timing_basis_requests(text, percentiles)
    clauses = []
    for part in TIMING_CLAUSE.split(text):
        local = native_rounds(part)
        metrics = explicit_percentiles(part)
        named_clock = bool(GPU_BASIS.search(part) or WALL_BASIS.search(part))
        if metrics or (local and named_clock):
            clauses.append((part, local, metrics or (percentiles if len(percentiles) == 1 else ()), named_clock))
    paired = {next(iter(local)) for _, local, _, _ in clauses if len(local) == 1}
    if len(paired) < 2:
        round_ = next(iter(rounds)) if len(rounds) == 1 else None
        return tuple((round_, basis, metrics) for basis, metrics in bases)

    # Explicit values in different round clauses must not expand to a cross product.
    by_round = {}
    for clause, local, metrics, named_clock in clauses:
        if len(local) != 1 or not metrics:
            return ()
        if named_clock:
            local_bases = timing_basis_requests(clause, metrics)
        elif len(bases) == 1:
            local_bases = ((bases[0][0], metrics),)
        else:
            return ()
        for basis, selected in local_bases:
            by_round.setdefault((next(iter(local)), basis), set()).update(selected)
    return tuple((round_, basis, tuple(sorted(metrics))) for (round_, basis), metrics in sorted(by_round.items()))


def native_timing_scope(question, cohort, sources, allowed):
    if sources - {"experiment"} or "get_run_config" not in allowed:
        return None
    matches = set(RUN_ID.findall(question.casefold()))
    if len(matches) > 1:
        return None
    text = RUN_ID.sub("",question.casefold())
    percentiles = explicit_percentiles(text)
    if not percentiles:
        return None
    platforms = {platform for platform in ("windows", "wsl") if re.search(rf"\b{platform}\b", text, re.ASCII)}
    devices = set(re.findall(r"\b(?:3090|4070)\b", text, re.ASCII))
    native_shape = None
    run_id = next(iter(matches), None)
    if run_id:
        batch = run_id.split("/",1)[0]
        if batch not in NATIVE_PROTOCOLS or "-eager-" not in run_id or (cohort and cohort != batch):
            return None
    else:
        if len(platforms) > 1 or len(devices) > 1:
            return None
        hint = (NATIVE_LAPTOP if devices == {"4070"} and "graph" not in requested_timing_modes(text)
                else NATIVE_WINDOWS if platforms == {"windows"} else NATIVE_WSL if platforms == {"wsl"} else None)
        batch = cohort or hint
        dimensions = experiment_shape(text)
        if batch not in NATIVE_PROTOCOLS or not dimensions:
            return None
        scope,batch_size,sequence,dtype,warmup = dimensions
        if not dtype or warmup not in (None,10):
            return None
        native_shape = native_case(scope,dtype,batch_size,sequence)
    context = native_context(batch)
    platform_conflict = bool((platforms and context["platform"].casefold() not in platforms)
                             or (devices and not any(device in context["device"] for device in devices)))
    rounds = native_rounds(text)
    if (set(percentiles) - set(TIMING_PERCENTILES) or OTHER_TIMING_BASIS.search(text)
        or any(value not in {0,1} for value in rounds) or re.search(r"speedup|优化收益|加速比",text) or platform_conflict):
        selections = ()
    else:
        selections = native_selections(text, percentiles, rounds)
    return NativeTimingScope(batch, selections, run_id=run_id, case=native_shape, platform_conflict=platform_conflict)


def scoped_experiment(question, cohort, sources, budget, allowed, *, named=False, allow_unregistered_metrics=False):
    if not cohort or (cohort not in {LEGACY, CONTROLLED, LAPTOP_COHORT} and not named):
        return None
    text = question.casefold()
    if re.search(r"\b(?:why|caus\w*|prove)\b|归因|原因|导致|证明", text, re.ASCII):
        return None
    if ((cohort == LEGACY and re.search(r"\bp00\b", text, re.ASCII))
        or (cohort == CONTROLLED and re.search(r"\b(?:round[ -]*0?2|legacy)\b|旧协议", text, re.ASCII))):
        return None
    protocol_only = sources == {"experiment", "code"}
    if protocol_only:
        if cohort not in {LEGACY, CONTROLLED}:
            return None
        tools = {"list_runs", "get_run_config", "search_code"}
        if budget < (5 if cohort == LEGACY else 4) or not tools <= allowed:
            return None
        if not re.search(r"warmups?|preparation|capture|csv|预热|采样|捕获", text):
            return None
    implicit_timing = named and not sources and not OTHER_SOURCE_REQUEST.search(text)
    percentiles = timing_request_percentiles(text)
    if not protocol_only and ((sources != {"experiment"} and not implicit_timing)
          or budget < 2 or not {"list_runs", "compare_runs"} <= allowed
          or len(requested_timing_modes(text)) != 2 or not percentiles
          or not re.search(r"compar|median|相对|比较|中位数", text, re.ASCII)
          or (not allow_unregistered_metrics
              and (set(percentiles) - set(TIMING_PERCENTILES) or OTHER_TIMING_BASIS.search(text)))):
        return None
    shape = experiment_shape(text)
    if shape and (protocol_only or shape[-1] is not None):
        bases = () if protocol_only else timing_basis_requests(text, percentiles)
        if protocol_only or bases:
            return ScopedExperiment(cohort, *shape, protocol_only=protocol_only,
                                    percentiles=("p50",) if protocol_only else percentiles, basis_requests=bases)
    return None
