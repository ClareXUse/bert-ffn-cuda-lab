"""Check representative native receipts and platform isolation in release preflight."""

from hashlib import sha256

from .claim_verification import trace_measurements
from .evaluation_snapshot import encode
from .evidence import NATIVE_LAPTOP, NATIVE_WINDOWS, NATIVE_WSL
from .runtime_tools import dispatch


def audit(catalog, corpus):
    receipts, platforms = [], {}

    def invoke(tool, arguments, error=None):
        reply = dispatch(catalog, corpus, tool, arguments)
        actual = reply.error.code if reply.error else None
        if actual != error:
            raise ValueError(f"Unexpected native {tool} response: {actual}")
        receipts.append({"tool":tool,"arguments":arguments,"error":error,
                         "sha256":sha256(encode(reply.model_dump(mode="json"))).hexdigest()})
        return reply.data

    rows = catalog.list_runs()
    for cohort in (NATIVE_WINDOWS, NATIVE_WSL, NATIVE_LAPTOP):
        scoped = [row for row in rows if row["cohort"]==cohort]
        cases = [row for row in scoped if row["mode"]=="eager"]
        profiles = [row for row in scoped if row["mode"]=="profile"]
        if len(cases) != (25 if cohort == NATIVE_LAPTOP else 24) or len(profiles) != (1 if cohort == NATIVE_WINDOWS else 2):
            raise ValueError("Native registry does not cover expected shapes and profiler attempts")
        selected = invoke("list_runs", {"cohort":cohort,"case":"encoder-b1-s128-fp32","mode":"eager"})
        if selected["matches"]!=1:
            raise ValueError("Native timing discovery did not resolve one precise slice")
        run_id = selected["runs"][0]["id"]
        timing = invoke("get_run_config", {"run_id":run_id})
        study = timing["study_context"]
        if [row["samples"] for row in timing["native_timing"]] != [50,50]:
            raise ValueError("Native timing must retain each round and its sample count")
        if any(row["gpu_p95_ms"]==row["wall_p95_ms"] for row in timing["native_timing"]):
            raise ValueError("Representative clock values were not distinguished")
        platforms[cohort] = {"timing_slices":len(cases),"timing_samples":len(cases)*100,
                             "representative_run":run_id,"timing":timing["native_timing"],
                             "profile_captures":[],"context":study}
        invoke("search_code", {"run_id":run_id,"query":"perf_counter_ns","file":"scripts/benchmark.py"},
               "source_version_missing" if study["source_dirty"] else None)
        for probe in profiles:
            args={"run_id":probe["id"]}
            if cohort==NATIVE_WINDOWS:
                report=invoke("get_run_config",args)["profile_capture"]
                if report["status"]!="failed" or report["cuda_kernel_events"]!=0 or not report["cpu_op_events"]:
                    raise ValueError("Failed Windows profiling record was not preserved")
                invoke("summarize_trace",args,"evidence_unavailable")
            else:
                view=invoke("summarize_trace",args)
                metrics,digest=trace_measurements(view)
                report={"metrics":metrics,"original_trace_sha256":digest}
            platforms[cohort]["profile_captures"].append({"run_id":probe["id"],**report})
        if cohort == NATIVE_LAPTOP:
            suspect, recheck = [row["id"] for row in cases if row["case"] == "encoder-b8-s512-fp32"]
            first = invoke("get_run_config", {"run_id": suspect})
            repeated = invoke("get_run_config", {"run_id": recheck})
            excluded = first.get("excluded_timing_rounds")
            if (excluded != [{"round": 1, "samples": 50, "clock_order_violations": 50}]
                or [row["round"] for row in first["native_timing"]] != [0]
                or [row["round"] for row in repeated["native_timing"]] != [0, 1]
                or repeated.get("excluded_timing_rounds") or first["source_commit"] == repeated["source_commit"]):
                raise ValueError("Laptop baseline and independent timer recheck were not kept distinct")
            platforms[cohort]["clock_order_check"] = {"original_run": suspect, "excluded_rounds": excluded,
                                                       "recheck_run": recheck, "recheck_timing": repeated["native_timing"]}
            invoke("search_code", {"run_id": recheck, "query": "perf_counter_ns", "file": "scripts/benchmark.py"})
            invoke("compare_runs", {"baseline_id": suspect, "treatment_id": recheck}, "config_conflict")
    invoke("compare_runs", {"baseline_id":platforms[NATIVE_WINDOWS]["representative_run"],
                           "treatment_id":platforms[NATIVE_WSL]["representative_run"]},"config_conflict")
    return {"platforms":platforms,"representative_receipts":receipts}
