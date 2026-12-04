"""Export the registered evidence eligible for independent holdout authoring."""

import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from sqlite3 import DatabaseError
from zipfile import BadZipFile, ZipFile, ZipInfo

from pydantic import TypeAdapter

from .claim_verification import TRACE_METRICS, official_facts, trace_measurements
from .corpus import passages
from .eval_freeze import Case, FreezeError, Label, hash_bytes, read_bundle
from .eval_overlap import registered_coverage
from .evaluation_snapshot import encode
from .evidence import EvidenceCatalog, EvidenceError
from .release_preflight import MANIFEST, checked_file, verify_snapshot
from .runtime_tools import dispatch


FORMAT = "profiler-holdout-authoring/2"
PREVIOUS_FORMAT = "profiler-holdout-authoring/1"
BASE_FILES = {"AUTHORING.md", "evidence.json", "rubric.md", "questions.schema.json", "labels.schema.json"}
MAX_PACKET_BYTES = 4 * 1024 * 1024


def tool_receipt(catalog, corpus, name, arguments):
    result = dispatch(catalog, corpus, name, arguments).model_dump(mode="json")
    return {"tool": name, "arguments": arguments, "result": result, "sha256": hash_bytes(encode(result))}


def checked_documents(corpus, eligible, facts):
    chunks = {row["id"]: row for row in passages(corpus, kind="official_docs")}
    documents = []
    for entry in eligible:
        proofs = facts[entry["fact_id"]]["proofs"]
        for proof in proofs:
            chunk = chunks.get(proof["id"])
            if not chunk or (chunk["url"], chunk["source"]["version"], chunk["source"]["source_digest"],
                             hash_bytes(chunk["body"][:1200].encode("utf-8"))) != (
                proof["url"], entry["version"], proof["source_digest"], proof["excerpt_sha256"]
            ):
                raise FreezeError("An eligible official document proof differs from the registered excerpt")
        documents.append({**entry, "proofs": proofs, "statement": facts[entry["fact_id"]]["text"]})
    return documents


def collect(root, prepared):
    manifest = json.loads(MANIFEST.read_bytes())
    config, rubric = (checked_file(manifest[key]) for key in ("evaluation_config", "rubric"))
    if config != (prepared / "evaluation-config.json").read_bytes() or rubric != (prepared / "rubric.md").read_bytes():
        raise FreezeError("Use the prepared files from the published evaluation configuration")
    development, *_, evidence_keys = read_bundle(prepared / "development/questions.json",
                                                 prepared / "development/labels.json", "development")
    if development != manifest["development_bundle"]:
        raise FreezeError("The prepared development bundle does not match the released split")
    configuration = json.loads(config)
    evidence, database, corpus = verify_snapshot(root, configuration)
    catalog = EvidenceCatalog(evidence, database)
    runs = catalog.list_runs()
    run_by_id = {row["id"]: row for row in runs}
    facts = official_facts()
    inventory = registered_coverage(runs, evidence_keys, facts)
    if inventory != json.loads((prepared / "preflight.json").read_bytes())["holdout_evidence_coverage"]:
        raise FreezeError("Prepared authoring inventory differs from the eligible registered sources")
    documents = checked_documents(corpus, inventory["documentation_facts"]["authoring_sources"], facts)

    selected = {run_id for group in inventory["authoring_groups"] for run_id in group["run_ids"]}
    sources, run_evidence, comparisons = {}, {}, []
    for run_id in sorted(selected):
        run = run_by_id[run_id]
        args = {"run_id": run_id}
        config_receipt = tool_receipt(catalog, corpus, "get_run_config", args)
        if config_receipt["result"]["status"] != "ok":
            raise FreezeError("An eligible run no longer has verified metadata")
        for evidence_id in sorted(run["files"].values()):
            ref, _ = catalog._read(evidence_id)
            sources[evidence_id] = {"url": ref.url, "sha256": ref.sha256, "bytes": ref.bytes}
        item = {"run": run, "config": config_receipt}
        if run["mode"] == "profile":
            trace = tool_receipt(catalog, corpus, "summarize_trace", args)
            item["trace"] = trace
            if trace["result"]["status"] == "ok":
                metrics, digest = trace_measurements(trace["result"]["data"])
                item["trace_metrics"] = metrics
                item["unavailable_trace_fields"] = sorted(set(TRACE_METRICS) - {row["field"] for row in metrics})
                item["original_trace_sha256"] = digest
        run_evidence[run_id] = item

    for group in inventory["authoring_groups"]:
        if group["group_type"] != "experiment_family":
            continue
        modes_by_warmup = defaultdict(dict)
        for run_id in group["run_ids"]:
            run = run_by_id[run_id]
            modes_by_warmup[run["warmup"]].setdefault(run["mode"], run_id)
        for warmup, modes in sorted(modes_by_warmup.items()):
            if {"eager", "graph"} <= modes.keys():
                args = {"baseline_id": modes["eager"], "treatment_id": modes["graph"]}
                comparison = tool_receipt(catalog, corpus, "compare_runs", args)
                result = comparison["result"]
                if result["status"] == "ok" and any(
                    row["id"] not in group["run_ids"]
                    for side in ("baseline", "treatment") for row in result["data"][side]["processes"]
                ):
                    raise FreezeError("A comparison included runs outside the authoring group")
                comparisons.append({"cohort": group["cohort"], "case": group["scope"], "warmup": warmup,
                                    "receipt": comparison})
    verify_snapshot(root, configuration)
    return {"format": FORMAT, "configuration_sha256": hash_bytes(config),
            "rubric_sha256": hash_bytes(rubric), "source_snapshot": configuration["source_snapshot"],
            "groups": inventory["authoring_groups"], "documents": documents,
            "runs": run_evidence, "sources": sources, "comparisons": comparisons}, rubric


def markdown(index):
    lines = ["# 独立留出评测命题资料", "",
             "以原始证据编写留出题和标注。包内收录通过跨集隔离的登记来源、实测工具回执和输入格式。",
             "题目和标签保存在审查端的私有目录。编写后执行正式预检，逐条复核引用、版本、单位、分母和归因。",
             "", "[离线命题页](AUTHORING.html) · [评分口径](rubric.md) · [证据及工具回执](evidence.json) · [题目结构](questions.schema.json) · [标签结构](labels.schema.json)",
             "", "## PyTorch 官方文档", "", "| 事实 ID | 版本 | 登记引用 ID |", "| --- | --- | --- |"]
    for doc in index["documents"]:
        links = " · ".join(f"[`{proof['id']}`]({proof['url']})" for proof in doc["proofs"])
        lines.append(f"| `{doc['fact_id']}` | {doc['version']} | {links} |")
    lines += ["", "## 历史实验来源", "", "| 批次 | 证据分组 | 运行 | 模式 |", "| --- | --- | ---: | --- |"]
    for group in index["groups"]:
        lines.append(f"| `{group['cohort']}` | `{group['scope']}` | {len(group['run_ids'])} | {', '.join(group['modes'])} |")
    lines += ["", "### 原生计时", "", "GPU Event 和同步墙钟分别取值。每行保留一个轮次。误序轮次标成排除并保留原始来源。",
              "", "| 运行及原始 CSV | 轮次 | 样本 | GPU P50 / P95（ms） | 墙钟 P50 / P95（ms） |",
              "| --- | ---: | ---: | --- | --- |"]
    for run_id, item in index["runs"].items():
        data = item["config"]["result"]["data"]
        if "native_timing" not in data:
            continue
        raw_url = index["sources"][item["run"]["files"]["raw.csv"]]["url"]
        link = f"[`{run_id}`]({raw_url})"
        for row in data["native_timing"]:
            gpu = f"{row['gpu_p50_ms']:.6f} / {row['gpu_p95_ms']:.6f}"
            wall = f"{row['wall_p50_ms']:.6f} / {row['wall_p95_ms']:.6f}"
            lines.append(f"| {link} | {row['round']} | {row['samples']} | {gpu} | {wall} |")
        for row in data.get("excluded_timing_rounds", ()):
            lines.append(f"| {link} | {row['round']} | {row['samples']}（排除） | 时钟顺序异常 | 时钟顺序异常 |")

    lines += ["", "### Trace 与配对比较", "", "精确数值和限制见证据回执。GPU kernel 区间与端到端延迟分别判断。", ""]
    for run_id, item in index["runs"].items():
        if "trace" not in item:
            continue
        if item["trace"]["result"]["status"] == "error":
            code = item["trace"]["result"]["error"]["code"]
            lines.append(f"- `{run_id}` 返回 `{code}`。")
            continue
        available = ", ".join(f"{row['field']} = {row['value']} {row['unit']}" for row in item["trace_metrics"])
        missing = ", ".join(item["unavailable_trace_fields"]) or "无"
        lines.append(f"- `{run_id}` 有 {available}。上述登记指标中缺少 {missing}。")
    for row in index["comparisons"]:
        result = row["receipt"]["result"]
        label = f"`{row['cohort']}/{row['case']}` W{row['warmup']}"
        if result["status"] == "error":
            lines.append(f"- {label} 返回 `{result['error']['code']}`。")
        else:
            data = result["data"]
            lines.append(f"- {label} 的已登记 GPU Event P50 相对差为 {data['relative_change_percent']:+.6f}%，"
                         f"eager 分母为 {data['denominator_ms']:.6f} ms。比较限制见回执。")
    return ("\n".join(lines) + "\n").encode("utf-8")


def browser_page(index, questions, labels):
    data = encode({"evidence": index, "questions": json.loads(questions), "labels": json.loads(labels)})
    payload = data.decode("utf-8").replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return template.replace("{{AUTHORING_DATA}}", payload, 1).encode("utf-8")


def file_records(files):
    return {name: {"bytes": len(raw), "sha256": hash_bytes(raw)} for name, raw in sorted(files.items())}


def package(index, rubric):
    files = {"AUTHORING.md": markdown(index), "evidence.json": encode(index), "rubric.md": rubric,
             "questions.schema.json": encode(TypeAdapter(list[Case]).json_schema()),
             "labels.schema.json": encode(TypeAdapter(list[Label]).json_schema())}
    files["AUTHORING.html"] = browser_page(index, files["questions.schema.json"], files["labels.schema.json"])
    files["manifest.json"] = encode({"format": index["format"], "configuration_sha256": index["configuration_sha256"],
                                    "files": file_records(files)})
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, raw in sorted(files.items()):
            entry = ZipInfo(name)
            entry.create_system = 3
            archive.writestr(entry, raw)
    return buffer.getvalue()


def inspect_packet(path, *, expected_sha256=None):
    with path.open("rb") as input_file:
        raw = input_file.read(MAX_PACKET_BYTES + 1)
    if len(raw) > MAX_PACKET_BYTES:
        raise FreezeError("The authoring packet exceeds its size limit")
    digest = hash_bytes(raw)
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise FreezeError("The packet differs from the separately supplied SHA-256")
    with ZipFile(BytesIO(raw)) as archive:
        members = archive.infolist()
        roster = {member.filename for member in members}
        if (roster not in (BASE_FILES | {"manifest.json"}, BASE_FILES | {"manifest.json", "AUTHORING.html"})
                or len(members) != len(roster) or sum(member.file_size for member in members) > MAX_PACKET_BYTES):
            raise FreezeError("Unexpected, duplicated or oversized authoring packet members")
        files = {name: archive.read(name) for name in roster}
    manifest = json.loads(files.pop("manifest.json"))
    index = json.loads(files["evidence.json"])
    expected_format = FORMAT if "AUTHORING.html" in files else PREVIOUS_FORMAT
    if (index["format"] != expected_format
            or manifest != {"format": expected_format, "configuration_sha256": index["configuration_sha256"],
                            "files": file_records(files)}):
        raise FreezeError("An authoring file or packet identity differs from its manifest")
    if hash_bytes(files["rubric.md"]) != index["rubric_sha256"]:
        raise FreezeError("The rubric differs from the index")
    if "AUTHORING.html" in files and files["AUTHORING.html"] != browser_page(
        index, files["questions.schema.json"], files["labels.schema.json"]
    ):
        raise FreezeError("The authoring page differs from its evidence and schemas")
    runs = index["runs"]
    if {run_id for group in index["groups"] for run_id in group["run_ids"]} != set(runs):
        raise FreezeError("Authoring groups differ from the listed evidence runs")
    receipts = [row["config"] for row in runs.values()] + [row["trace"] for row in runs.values() if "trace" in row]
    receipts.extend(row["receipt"] for row in index["comparisons"])
    if any(row["sha256"] != hash_bytes(encode(row["result"])) for row in receipts):
        raise FreezeError("An embedded tool receipt differs from its stored fingerprint")
    return index, files, digest


def inspect_published_packet(path):
    """Check a downloaded packet against the trusted candidate checkout."""
    manifest = json.loads(MANIFEST.read_bytes())
    config = checked_file(manifest["evaluation_config"])
    rubric = checked_file(manifest["rubric"])
    index, files, digest = inspect_packet(path, expected_sha256=manifest["holdout_authoring"]["sha256"])
    if (index["configuration_sha256"] != hash_bytes(config)
            or index["source_snapshot"] != json.loads(config)["source_snapshot"]
            or files["rubric.md"] != rubric):
        raise FreezeError("The authoring packet does not match the candidate's evaluation config, evidence snapshot or rubric")
    return index, files, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prepared"):
        parser.add_argument("--" + name, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Write a fresh authoring packet")
    mode.add_argument("--verify", type=Path, help="Rebuild and check a published packet byte for byte")
    mode.add_argument("--inspect", type=Path, help="Check a packet and its embedded receipts without a prepared workspace")
    parser.add_argument("--sha256", help="Check an independently obtained archive SHA-256 when inspecting")
    parser.add_argument("--published", action="store_true", help="Check the archive identity from this candidate checkout")
    args = parser.parse_args()
    if args.inspect is None and (args.root is None or args.prepared is None):
        parser.error("Use --root and --prepared to build or reproduce an authoring packet.")
    if args.sha256 is not None and args.inspect is None:
        parser.error("Use --inspect with --sha256.")
    if args.published and (args.inspect is None or args.sha256 is not None):
        parser.error("Use --published with --inspect in place of --sha256.")
    try:
        if args.published:
            index, _, digest = inspect_published_packet(args.inspect)
        elif args.inspect is not None:
            index, _, digest = inspect_packet(args.inspect, expected_sha256=args.sha256)
        else:
            index, rubric = collect(args.root, args.prepared)
            data = package(index, rubric)
            digest = hash_bytes(data)
            if args.output:
                with args.output.open("xb") as output:
                    output.write(data)
            elif args.verify.stat().st_size != len(data) or args.verify.read_bytes() != data:
                raise FreezeError("The authoring packet differs from the rebuilt evidence")
    except (FreezeError, EvidenceError, OSError, ValueError, KeyError, TypeError, AttributeError, DatabaseError, BadZipFile) as exc:
        parser.exit(2, f"Authoring evidence check failed: {exc}\n")
    summary = {"runs": len(index["runs"]), "groups": len(index["groups"]), "documents": len(index["documents"]),
               "archive_sha256": digest}
    if args.published:
        summary.update(binding="release_manifest", configuration_sha256=index["configuration_sha256"])
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
