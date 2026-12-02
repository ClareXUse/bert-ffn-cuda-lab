"""Register and recompute the historical single-process RTX 3090 baselines."""

from contextlib import closing
import csv
from itertools import product
import json
import math
from pathlib import PurePosixPath
import re
import sqlite3
from urllib.parse import quote

from scripts.summarize import summarize

from .evidence import Artifact, EvidenceError, GITHUB, NATIVE_PROTOCOLS, NATIVE_WINDOWS, NATIVE_WSL, Publication, Run, inside, verify


RELEASE = "634b98ba93677284c184c7aabc25cd11716f7eb4"
DEVICE = "NVIDIA GeForce RTX 3090"
SCRIPT = "f5f8e4eaa8d9c54208aec96d6681081cc29970397a153ab0cc455a8bffafed30"
TIMER = "CUDA event stream elapsed (may include host submission gaps) + synchronized wall time; no profiler during samples"
LIMIT = "Two rounds in the same eager process per precision; CUDA Event and synchronized wall are distinct. No matched treatment."
BASELINES = {
    NATIVE_WINDOWS: ("Windows", "dde2488a03a4fe4bc5ad9df0f6fd1484ced0edc6", "2.5.1+cu121", False),
    NATIVE_WSL: ("WSL", "2d52d5813ce86f6b9782c00c782ef14d2e2cd21e", "2.7.1+cu126", True),
}
PUBLICATIONS = tuple(Publication(root=f"reports/home-3090-{platform.casefold()}-20261201", commit=RELEASE, cohort=cohort)
                     for cohort, (platform, *_) in BASELINES.items())
NATIVE_TRACE_METRICS = {"kernel_events", "kernel_duration_sum_us"}
NATIVE_TRACE_ARTIFACTS = ("kernels.json", "metadata.json", "trace-manifest.json")
TIMING_COLUMNS = ("scope", "dtype", "batch", "sequence", "round", "trial", "gpu_ms", "wall_ms", "repeat_max_abs")


def metadata_context(cohort, meta):
    platform, commit, torch, dirty = BASELINES[cohort]
    env = meta["environment"]
    device = env["nvidia_smi"]["stdout"].partition(",")[0]
    recorded_platform = env["platform"].casefold()
    correct_platform = recorded_platform.startswith("windows") if platform == "Windows" else "wsl" in recorded_platform
    if (not correct_platform or meta["script_sha256"] != SCRIPT or meta["source_commit"] != commit
        or meta["source_dirty"] is not dirty or meta["timing"] != TIMER or device != DEVICE
        or env["packages"]["torch"] != torch or env["nvidia_smi"]["returncode"] != 0):
        raise EvidenceError("integrity_error", "Native baseline metadata differs from its registered platform and script")
    return {"device":device, "platform":platform, "pytorch":torch, "source_dirty":dirty,
            "protocol":NATIVE_PROTOCOLS[cohort], "protocol_limit":LIMIT}


def verified_rounds(metadata, raw, saved):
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
    return summary


def native_case(scope, dtype, batch, sequence):
    return f"{scope}-b{batch}-s{sequence}-fp{dtype.removeprefix('float')}"


def index(root, database):
    root = root.resolve()
    counts = {"native_timing_cases":0, "native_timing_samples":0, "native_profiles":0, "native_failed_profiles":0}
    with closing(sqlite3.connect(database)) as connection, connection:
        for publication in PUBLICATIONS:
            manifest = json.loads(inside(root, f"{publication.root}/artifact-manifest.json").read_bytes())
            entries = {row["file"]: row for row in manifest}
            cohort = publication.cohort
            protocol = NATIVE_PROTOCOLS[cohort]

            def artifact(path, identity):
                entry = entries[path]
                file = f"{publication.root}/{path}"
                return Artifact(id=identity, file=file, bytes=entry["bytes"], sha256=entry["sha256"],
                                url=f"{GITHUB}/{publication.commit}/{quote(file)}")

            def register(run_id, case, mode, warmup, refs):
                for ref in refs.values():
                    connection.execute("INSERT INTO artifacts VALUES (?, ?)", (ref.id, ref.model_dump_json()))
                run = Run(id=run_id, cohort=cohort, case=case, mode=mode, warmup=warmup, repetition=0,
                          protocol=protocol, files={label: ref.id for label,ref in refs.items()})
                connection.execute("INSERT INTO runs VALUES (?, ?)", (run.id, run.model_dump_json()))

            position = 0
            for dtype in ("fp16", "fp32"):
                files = {name: verify(root, artifact(f"{dtype}/{name}", name)) for name in ("metadata.json","raw.csv","summary.csv")}
                meta = json.loads(files["metadata.json"])
                metadata_context(cohort, meta)
                grouped = verified_rounds(meta, files["raw.csv"], files["summary.csv"])
                cases = sorted({native_case(row["scope"],row["dtype"],row["batch"],row["sequence"]) for row in grouped})
                for case in cases:
                    run_id = f"{cohort}/{position:03d}-{case}-eager-w{meta['args']['warmup']}-p0"
                    refs = {name: artifact(f"{dtype}/{name}", f"{run_id}/{name}") for name in files}
                    register(run_id, case, "eager", meta["args"]["warmup"], refs)
                    position += 1
                counts["native_timing_cases"] += len(cases)
                counts["native_timing_samples"] += sum(row["samples"] for row in grouped)

            folder = "profile" if cohort == NATIVE_WSL else "profile-native-failed"
            trace_refs = {name: verify(root, artifact(f"{folder}/{name}", name)) for name in ("metadata.json","trace-manifest.json")}
            meta = json.loads(trace_refs["metadata.json"])
            metadata_context(cohort, meta)
            manifest = json.loads(trace_refs["trace-manifest.json"])
            for scope in (["encoder", "ffn"] if cohort == NATIVE_WSL else ["ffn"]):
                case = native_case(scope, "float32", 1, 128)
                run_id = f"{cohort}/{position:03d}-{case}-profile-w10-p0"
                refs = {name: artifact(f"{folder}/{name}", f"{run_id}/{name}") for name in trace_refs}
                target = f"{scope}-float32-b1-s128"
                if cohort == NATIVE_WSL:
                    ref = artifact(f"{folder}/{target}.kernels.json", f"{run_id}/kernels.json")
                    profile_data(meta, manifest, target, json.loads(verify(root, ref)))
                    refs["kernels.json"] = ref
                    counts["native_profiles"] += 1
                elif (meta["status"] != "failed" or manifest["cuda_kernel_events"] != 0
                      or meta["profile_cuda_kernel_events"].get(target) != 0 or manifest["cpu_op_events"] <= 0):
                    raise EvidenceError("integrity_error", "Windows profiler failure differs from its published evidence")
                else:
                    counts["native_failed_profiles"] += 1
                register(run_id, case, "profile", 10, refs)
                position += 1
    return counts


def profile_data(meta, manifest, target, kernels):
    observation = next((row for row in manifest if row["file"] == target+".trace.json"), None)
    if (meta["status"] != "completed" or not observation or observation["cpu_op_events"] <= 0
        or observation["cuda_kernel_events"] <= 0 or meta["profile_cuda_kernel_events"].get(target) != observation["cuda_kernel_events"]
        or not re.fullmatch(r"[a-f0-9]{64}", observation["sha256"])
        or kernels["units"] != "microseconds of kernel events; overlaps are not removed"
        or not math.isfinite(kernels["total_kernel_us"]) or kernels["total_kernel_us"] <= 0):
        raise EvidenceError("integrity_error", "WSL profiling capture differs from its published manifest")
    return observation["cuda_kernel_events"], kernels["total_kernel_us"], observation["sha256"]


def run_config(catalog, run):
    ref,meta = catalog._json(run,"metadata.json")
    study = metadata_context(run.cohort, meta)
    match = re.fullmatch(r"(encoder|ffn)-b(\d+)-s(\d+)-fp(16|32)", run.case)
    scope,batch,sequence,precision = match.groups()
    meta_args = meta["args"]
    args = {"mode":run.mode,"scope":scope,"batch":int(batch),"sequence":int(sequence),
            "dtype":f"float{precision}","warmup":run.warmup,"samples":meta_args["samples"]}
    result = {"run":run.model_dump(),"source":ref.model_dump(),"study_context":study,"protocol_limit":LIMIT,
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
    rows = verified_rounds(meta,raw,saved)
    fields = ("samples","gpu_p50_ms","gpu_p95_ms","wall_p50_ms","wall_p95_ms")
    result["native_timing"] = [{"round":int(row["round"]), **{field:row[field] for field in fields}}
                               for row in rows if native_case(row["scope"],row["dtype"],row["batch"],row["sequence"]) == run.case]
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
    count,duration,digest = profile_data(meta,manifest,f"{scope}-float32-b1-s128",kernels)
    return {"status":"summary_only","unit":"microseconds","original_trace_sha256":digest,"study_context":study,
            "summaries":{"metadata.json":{"kernel_events":count},"kernels.json":{"total_kernel_us":duration}},
            "sources":{"metadata.json":ref.model_dump(),"trace-manifest.json":manifest_ref.model_dump(),"kernels.json":kernel_ref.model_dump()}}
