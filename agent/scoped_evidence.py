"""Resolve explicitly scoped timing and protocol questions against registered runs."""

from dataclasses import dataclass
import re

from .claim_verification import CONTROLLED, LEGACY
from .joint_evidence import (
    arguments, pair_proofs, protocol_claim, protocol_queries, timing_claim, verified_options,
)

ORIGIN = "scoped_experiment"
PRECISION = {"fp32": "float32", "float32": "float32", "fp16": "float16", "float16": "float16"}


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

    def followups(self, result):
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

    def options(self, trace, verifier):
        events = [row for row in trace if row.get("origin") == ORIGIN]
        listing = next((row["result"] for row in events if row["name"] == "list_runs"), None)
        pair = self.pair(listing) if listing else {}
        if not pair:
            return []
        eager, graph = pair["eager"], pair["graph"]
        if not self.protocol_only:
            for row in events:
                if row["name"] != "compare_runs" or "receipt" not in row:
                    continue
                condition = row["result"]["data"]["condition"]
                args = arguments(row)
                if ((args["baseline_id"], args["treatment_id"]) == (eager["id"], graph["id"])
                    and (condition["cohort"], condition["case"], condition["protocol"])
                    == (self.cohort, eager["case"], eager["protocol"])
                    and self.matches(condition, eager["warmup"])):
                    claim = timing_claim(row)
                    if claim:
                        return verified_options([claim], verifier)
            return []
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


def scoped_experiment(question, cohort, sources, budget, allowed):
    if cohort not in {LEGACY, CONTROLLED}:
        return None
    text = question.casefold()
    if re.search(r"\b(?:why|caus\w*|prove)\b|归因|原因|导致|证明", text, re.ASCII):
        return None
    if ((cohort == LEGACY and re.search(r"\bp00\b", text, re.ASCII))
        or (cohort == CONTROLLED and re.search(r"\b(?:round[ -]*0?2|legacy)\b|旧协议", text, re.ASCII))):
        return None
    protocol_only = sources == {"experiment", "code"}
    if protocol_only:
        tools = {"list_runs", "get_run_config", "search_code"}
        if budget < (5 if cohort == LEGACY else 4) or not tools <= allowed:
            return None
        if not re.search(r"warmups?|preparation|capture|csv|预热|采样|捕获", text):
            return None
    elif (sources != {"experiment"} or budget < 2 or not {"list_runs", "compare_runs"} <= allowed
          or not all(re.search(pattern, text, re.ASCII) for pattern in (
              r"\beager\b", r"\bgraph\b", r"\bp50\b", r"compar|median|相对|比较|中位数"))
          or set(re.findall(r"\bp[1-9]\d{0,2}\b", text, re.ASCII)) - {"p50"}
          or re.search(r"\b(?:microseconds?|nanoseconds?|throughput|wall[ -]clock|ttft)\b|微秒|纳秒|吞吐|墙钟",
                       text, re.ASCII)):
        return None
    scopes = set(re.findall(r"\b(encoder|ffn)\b", text, re.ASCII))
    shapes = {(int(b), int(s)) for b, s in re.findall(r"\bb(\d{1,7})\s*[/ -]\s*s(\d{1,7})\b", text, re.ASCII)}
    warmups = {int(next(value for value in parts if value)) for parts in re.findall(
        r"(\d+)\s*次(?:正式)?预热|warmup[ =-]*(\d+)\b|\bw(\d+)\b", text, re.ASCII)}
    precisions = {PRECISION.get(word) for word in re.findall(
        r"\b(?:bfloat\d+|bf\d+|float\d+|fp\d+|tf32|half|double|u?int\d+)\b", text, re.ASCII)}
    if (len(scopes) != 1 or len(shapes) != 1 or len(warmups) > 1
        or (not protocol_only and not warmups) or len(precisions) > 1 or None in precisions):
        return None
    scope = scopes.pop()
    batch, sequence = shapes.pop()
    warmup = warmups.pop() if warmups else None
    if not (batch and sequence and (warmup is None or 1 <= warmup <= 1000)):
        return None
    return ScopedExperiment(cohort, scope, batch, sequence, next(iter(precisions), None), warmup, protocol_only)
