"""Register and recompute the historical single-process native baselines."""

from collections import Counter
from contextlib import closing
import csv
from itertools import product
import json
import math
from pathlib import Path
import re
import sqlite3
from urllib.parse import quote

from scripts.summarize import summarize

from .evidence import (
    Artifact, EvidenceError, GITHUB, LAPTOP_DEVICE, NATIVE_LAPTOP, NATIVE_PROTOCOLS, NATIVE_WINDOWS, NATIVE_WSL,
    Publication, Run, inside, verify,
)


RELEASE = "634b98ba93677284c184c7aabc25cd11716f7eb4"
DEVICE = "NVIDIA GeForce RTX 3090"
SCRIPT = "f5f8e4eaa8d9c54208aec96d6681081cc29970397a153ab0cc455a8bffafed30"
TIMER = "CUDA event stream elapsed (may include host submission gaps) + synchronized wall time; no profiler during samples"
LIMIT = "Two rounds in the same eager process per precision; CUDA Event and synchronized wall are distinct. No matched treatment."
LAPTOP_NATIVE_LIMIT = (
    "Historical RTX 4070 Laptop eager baseline. Two rounds belong to one process per publication slice. "
    "Rounds with recorded clock-order anomalies are excluded from timing claims. No matched treatment."
)
LAPTOP_CLOCK_TOLERANCE_MS = .1
LAPTOP_SCRIPTS = {
    "62b2d44d22d0557a383e96299e8e4ce37752ce78": SCRIPT,
    "afd26f0207e868b34c729d881a994574d727a46c": "1cadcb50a911597466e1397f87643f69d6718fd08ef7d5ea184fa31d55b75b07",
}
LAPTOP_PINS = Path(__file__).with_name("laptop-native-pins.json")
BASELINES = {
    NATIVE_WINDOWS: ("Windows", "dde2488a03a4fe4bc5ad9df0f6fd1484ced0edc6", "2.5.1+cu121", False),
    NATIVE_WSL: ("WSL", "2d52d5813ce86f6b9782c00c782ef14d2e2cd21e", "2.7.1+cu126", True),
}
LAPTOP_PUBLICATION = Publication(
    root="reports/4070-local-validation", commit="962491653fcce7b46e4888248ef2bc053c5f8f0c", cohort=NATIVE_LAPTOP,
)
PUBLICATIONS = tuple(
    Publication(root=f"reports/home-3090-{platform.casefold()}-20261201", commit=RELEASE, cohort=cohort)
    for cohort, (platform, *_) in BASELINES.items()
) + (LAPTOP_PUBLICATION,)
NATIVE_TRACE_METRICS = {"kernel_events", "kernel_duration_sum_us"}
NATIVE_TRACE_ARTIFACTS = ("kernels.json", "metadata.json", "trace-manifest.json")
TIMING_COLUMNS = ("scope", "dtype", "batch", "sequence", "round", "trial", "gpu_ms", "wall_ms", "repeat_max_abs")


def native_context(cohort):
    if cohort == NATIVE_LAPTOP:
        return {"device": LAPTOP_DEVICE, "platform": "WSL", "pytorch": "2.7.1+cu126", "source_dirty": False,
                "protocol": NATIVE_PROTOCOLS[cohort], "protocol_limit": LAPTOP_NATIVE_LIMIT}
    platform, _, torch, dirty = BASELINES[cohort]
    return {"device": DEVICE, "platform": platform, "pytorch": torch, "source_dirty": dirty,
            "protocol": NATIVE_PROTOCOLS[cohort], "protocol_limit": LIMIT}


def metadata_context(cohort, meta):
    expected = native_context(cohort)
    scripts = LAPTOP_SCRIPTS if cohort == NATIVE_LAPTOP else {BASELINES[cohort][1]: SCRIPT}
    env = meta["environment"]
    recorded_script = scripts.get(meta["source_commit"])
    device = env["nvidia_smi"]["stdout"].partition(",")[0]
    recorded_platform = env["platform"].casefold()
    correct_platform = recorded_platform.startswith("windows") if expected["platform"] == "Windows" else "wsl" in recorded_platform
    if (not correct_platform or recorded_script is None or recorded_script != meta["script_sha256"]
        or meta["source_dirty"] is not expected["source_dirty"] or meta["timing"] != TIMER or device != expected["device"]
        or env["packages"]["torch"] != expected["pytorch"] or env["nvidia_smi"]["returncode"] != 0):
        raise EvidenceError("integrity_error", "Native baseline metadata differs from its registered platform and script")
    return expected


def verified_rounds(metadata, raw, saved, *, check_clock_order=False):
    args = metadata["args"]
    if metadata["status"] != "completed" or args["profile"] or args["attention"] != "eager":
        raise EvidenceError("config_conflict", "Baseline timing must come from the unprofiled eager collection")
    reader = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    if tuple(reader.fieldnames or ()) != TIMING_COLUMNS:
        raise EvidenceError("unit_conflict", "Expected baseline sample columns in milliseconds")
    observations = list(reader)
    expected = set(product(args["scopes"], [args["dtype"]], map(str, args["batches"]), map(str, args["lengths"]),
                           map(str, range(args["rounds"])), map(str, range(args["samples"]))))
    identities = {tuple(row[field] for field in TIMING_COLUMNS[:6]) for row in observations}
    if len(identities) != len(observations) or identities != expected:
        raise EvidenceError("integrity_error", "Baseline sampling grid differs from its metadata")
    summary = summarize(observations)
    rows = list(csv.DictReader(saved.decode("utf-8-sig").splitlines()))
    keys = TIMING_COLUMNS[:5]
    by_id = {tuple(row[key] for key in keys): row for row in rows}
    if len(by_id) != len(rows) or len(rows) != len(summary):
        raise EvidenceError("integrity_error", "Incomplete native timing summary")
    for row in summary:
        match = by_id.get(tuple(row[key] for key in keys))
        if not match or any(not math.isclose(float(match[key]), value, rel_tol=1e-10, abs_tol=1e-12)
                            for key,value in row.items() if key not in keys):
            raise EvidenceError("integrity_error", "Native summary differs from raw timing")
    if check_clock_order:
        violations = Counter(tuple(row[key] for key in keys) for row in observations
                             if float(row["gpu_ms"]) - float(row["wall_ms"]) > LAPTOP_CLOCK_TOLERANCE_MS)
        for row in summary:
            if count := violations.get(tuple(row[key] for key in keys)):
                row["clock_order_violations"] = count
    return summary


def native_case(scope, dtype, batch, sequence):
    return f"{scope}-b{batch}-s{sequence}-fp{dtype.removeprefix('float')}"


def index(root, database):
    root = root.resolve()
    counts = {"native_timing_cases":0, "native_timing_samples":0, "native_profiles":0, "native_failed_profiles":0}
    with closing(sqlite3.connect(database)) as connection, connection:
        for publication in PUBLICATIONS:
            cohort = publication.cohort
            early_laptop = cohort == NATIVE_LAPTOP
            manifest_path = LAPTOP_PINS if early_laptop else inside(root, f"{publication.root}/artifact-manifest.json")
            entries = {row["file"]: row for row in json.loads(manifest_path.read_bytes())}
            protocol = NATIVE_PROTOCOLS[cohort]

            def artifact(path, identity):
                entry = entries[path]
                file = f"{publication.root}/{path}"
                return Artifact(id=identity, file=file, bytes=entry["bytes"], sha256=entry["sha256"],
                                url=f"{GITHUB}/{publication.commit}/{quote(file)}")

            def register(run_id, case, mode, warmup, refs, repetition=0):
                for ref in refs.values():
                    connection.execute("INSERT INTO artifacts VALUES (?, ?)", (ref.id, ref.model_dump_json()))
                run = Run(id=run_id, cohort=cohort, case=case, mode=mode, warmup=warmup, repetition=repetition,
                          protocol=protocol, files={label: ref.id for label,ref in refs.items()})
                connection.execute("INSERT INTO runs VALUES (?, ?)", (run.id, run.model_dump_json()))

            position = 0
            timing_paths = ("fp16", "fp32", "timer-recheck") if early_laptop else ("fp16", "fp32")
            for folder in timing_paths:
                repetition = int(folder == "timer-recheck")
                files = {name: verify(root, artifact(f"{folder}/{name}", name)) for name in ("metadata.json","raw.csv","summary.csv")}
                meta = json.loads(files["metadata.json"])
                metadata_context(cohort, meta)
                grouped = verified_rounds(meta, files["raw.csv"], files["summary.csv"], check_clock_order=early_laptop)
                cases = sorted({native_case(row["scope"],row["dtype"],row["batch"],row["sequence"]) for row in grouped})
                for case in cases:
                    run_id = f"{cohort}/{position:03d}-{case}-eager-w{meta['args']['warmup']}-p{repetition}"
                    refs = {name: artifact(f"{folder}/{name}", f"{run_id}/{name}") for name in files}
                    register(run_id, case, "eager", meta["args"]["warmup"], refs, repetition)
                    position += 1
                counts["native_timing_cases"] += len(cases)
                counts["native_timing_samples"] += sum(row["samples"] for row in grouped)

            folder = "profile-native-failed" if cohort == NATIVE_WINDOWS else "profile"
            trace_refs = {name: verify(root, artifact(f"{folder}/{name}", name)) for name in ("metadata.json","trace-manifest.json")}
            meta = json.loads(trace_refs["metadata.json"])
            metadata_context(cohort, meta)
            manifest = json.loads(trace_refs["trace-manifest.json"])
            for scope in (["ffn"] if cohort == NATIVE_WINDOWS else ["encoder", "ffn"]):
                case = native_case(scope, "float32", 1, 128)
                warmup = meta["args"]["warmup"]
                run_id = f"{cohort}/{position:03d}-{case}-profile-w{warmup}-p0"
                refs = {name: artifact(f"{folder}/{name}", f"{run_id}/{name}") for name in trace_refs}
                target = f"{scope}-float32-b1-s128"
                if cohort != NATIVE_WINDOWS:
                    ref = artifact(f"{folder}/{target}.kernels.json", f"{run_id}/kernels.json")
                    profile_data(meta, manifest, target, json.loads(verify(root, ref)), early_laptop=early_laptop)
                    refs["kernels.json"] = ref
                    counts["native_profiles"] += 1
                elif (meta["status"] != "failed" or manifest["cuda_kernel_events"] != 0
                      or meta["profile_cuda_kernel_events"].get(target) != 0 or manifest["cpu_op_events"] <= 0):
                    raise EvidenceError("integrity_error", "Windows profiler failure differs from its published evidence")
                else:
                    counts["native_failed_profiles"] += 1
                register(run_id, case, "profile", warmup, refs)
                position += 1
    return counts


def profile_data(meta, manifest, target, kernels, *, early_laptop=False):
    observation = next((row for row in manifest if row["file"] == target+".trace.json"), None)
    count = meta["profile_cuda_kernel_events"].get(target, 0)
    if early_laptop:
        counts_match = sum(row["calls"] for row in kernels["kernels"]) == count and math.isclose(
            sum(row["total_us"] for row in kernels["kernels"]), kernels["total_kernel_us"], rel_tol=1e-10,
        )
    else:
        counts_match = bool(observation and observation["cpu_op_events"] > 0 and observation["cuda_kernel_events"] == count)
    if (meta["status"] != "completed" or not observation or count <= 0 or not counts_match
        or not re.fullmatch(r"[a-f0-9]{64}", observation["sha256"])
        or kernels["units"] != "microseconds of kernel events; overlaps are not removed"
        or not math.isfinite(kernels["total_kernel_us"]) or kernels["total_kernel_us"] <= 0):
        raise EvidenceError("integrity_error", "WSL profiling capture differs from its published manifest")
    return count, kernels["total_kernel_us"], observation["sha256"]


def run_config(catalog, run):
    ref,meta = catalog._json(run,"metadata.json")
    study = metadata_context(run.cohort, meta)
    match = re.fullmatch(r"(encoder|ffn)-b(\d+)-s(\d+)-fp(16|32)", run.case)
    scope,batch,sequence,precision = match.groups()
    meta_args = meta["args"]
    args = {"mode":run.mode,"scope":scope,"batch":int(batch),"sequence":int(sequence),
            "dtype":f"float{precision}","warmup":run.warmup,"samples":meta_args["samples"]}
    result = {"run":run.model_dump(),"source":ref.model_dump(),"study_context":study,"protocol_limit":study["protocol_limit"],
              "config":{"args":args,"source_commit":meta["source_commit"],"source_dirty":meta["source_dirty"],
                        "model_commit":meta["model_commit"],"timer":TIMER}}
    if run.mode == "profile":
        manifest_ref, manifest = catalog._json(run,"trace-manifest.json")
        if run.cohort == NATIVE_WINDOWS:
            result.update(profile_capture={"status":"failed","cuda_kernel_events":manifest["cuda_kernel_events"],
                                          "cpu_op_events":manifest["cpu_op_events"]},
                          extra_sources=[manifest_ref.model_dump()])
        return result
    raw_ref,raw = catalog._read(run.files["raw.csv"])
    saved_ref,saved = catalog._read(run.files["summary.csv"])
    rows = [row for row in verified_rounds(meta, raw, saved, check_clock_order=run.cohort == NATIVE_LAPTOP)
            if native_case(row["scope"],row["dtype"],row["batch"],row["sequence"]) == run.case]
    fields = ("samples","gpu_p50_ms","gpu_p95_ms","wall_p50_ms","wall_p95_ms")
    result["native_timing"] = [{"round":int(row["round"]), **{field:row[field] for field in fields}}
                               for row in rows if not row.get("clock_order_violations")]
    if excluded := [{"round": int(row["round"]), "samples": row["samples"],
                     "clock_order_violations": row["clock_order_violations"]}
                    for row in rows if row.get("clock_order_violations")]:
        result["excluded_timing_rounds"] = excluded
    result["extra_sources"] = [raw_ref.model_dump(),saved_ref.model_dump()]
    return result


def profile_summary(catalog, run):
    if run.mode != "profile":
        raise EvidenceError("evidence_unavailable", "The native timing slice is not a profiler capture")
    ref,meta = catalog._json(run,"metadata.json")
    study = metadata_context(run.cohort,meta)
    manifest_ref,manifest = catalog._json(run,"trace-manifest.json")
    if run.cohort == NATIVE_WINDOWS:
        raise EvidenceError("evidence_unavailable", "Published Windows profiler attempt recorded CPU activity without CUDA kernel events")
    kernel_ref,kernels = catalog._json(run,"kernels.json")
    scope = run.case.split("-",1)[0]
    count,duration,digest = profile_data(meta,manifest,f"{scope}-float32-b1-s128",kernels,
                                        early_laptop=run.cohort == NATIVE_LAPTOP)
    return {"status":"summary_only","unit":"microseconds","original_trace_sha256":digest,"study_context":study,
            "summaries":{"metadata.json":{"kernel_events":count},"kernels.json":{"total_kernel_us":duration}},
            "sources":{"metadata.json":ref.model_dump(),"trace-manifest.json":manifest_ref.model_dump(),"kernels.json":kernel_ref.model_dump()}}
