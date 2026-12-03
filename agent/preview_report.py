"""Verify a release preview and render a standalone evidence viewer."""

import argparse
from html import escape
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

from .audit_evidence_rebuild import EAGER, GRAPH
from .comparison_refusals import CODE as COMPARISON_GAP
from .eval_freeze import hash_bytes
from .evaluation_snapshot import encode
from .observability import replay
from .release_evaluation import audit_answer


CASES = {"joint-p00": ("模型三源联合核对", "answered"),
         "partial-trace": ("部分 Trace 指标", "partial_answer"),
         "unregistered-p99": ("未登记的 GPU Event P99", "insufficient_evidence")}
STATUSES = {"answered": "已回答", "partial_answer": "部分回答", "insufficient_evidence": "证据不足"}
KINDS = {"experiment": "实验记录", "official_docs": "官方文档", "code": "固定提交源码",
         "experiment_report": "实验报告", "review_case": "核对案例"}


def local_bytes(root, relative):
    file = (root / relative).resolve(strict=True)
    if not file.is_relative_to(root):
        raise ValueError("Preview data must be inside the preview directory")
    return file.read_bytes()


def checked_receipt(root, entry, name):
    expected = f"receipts/{name}.json"
    if entry["receipt"] != expected:
        raise ValueError("Unexpected receipt path")
    raw = local_bytes(root, expected)
    if hash_bytes(raw) != entry["sha256"]:
        raise ValueError(f"Receipt fingerprint differs from the preview manifest for {name}")
    return json.loads(raw)


def load_preview(root):
    summary = json.loads(local_bytes(root, "preview.json"))
    preflight = json.loads(local_bytes(root, "preflight/preflight.json"))
    config = local_bytes(root, "preflight/evaluation-config.json")
    expected = {"unregistered-p99", "partial-trace"}
    if summary["model_enabled"]:
        expected.add("joint-p00")
    if (summary["format"] != "profiler-reviewer-preview/1" or set(summary["cases"]) != expected
        or summary["independent_cases"] != 0 or summary["human_ratings"] != 0
        or type(summary["evaluator_version"]) is not int or type(summary["public_cases"]) is not int
        or preflight["live_model_config_verified"] != summary["model_enabled"]
        or not preflight["service_verified"] or preflight["service"] != summary["service"]
        or preflight["portable_source_snapshot"] != summary["source_snapshot"]
        or preflight["evaluator_version"] != summary["evaluator_version"]
        or preflight["development_bundle"]["count"] != summary["public_cases"]
        or hash_bytes(config) != preflight["evaluation_config_sha256"]):
        raise ValueError("Preview metadata differs from the verified release preflight")
    comparison = checked_receipt(root, summary["registered_comparison"], "registered-comparison")
    known = {row["sha256"] for row in preflight["tool_receipts"]
             if row["tool"] == "compare_runs" and row["status"] == "ok"
             and row["arguments"] == {"baseline_id": EAGER, "treatment_id": GRAPH}}
    if comparison["status"] != "ok" or hash_bytes(encode(comparison)) not in known:
        raise ValueError("The comparison differs from the registered preflight receipt")
    cases = {}
    for case, (_, state) in CASES.items():
        if case not in expected:
            continue
        entry = summary["cases"][case]
        raw = checked_receipt(root, entry, case)
        result, events = raw["result"], raw["events"]
        event_ids = [row["id"] for row in events]
        metrics = replay(result, require_references=True)["metrics"]
        audit_answer(result)
        if (result["stop_reason"] != state or entry["stop_reason"] != state
            or events[0]["kind"] != "created" or events[-1]["kind"] != entry["sse_end"] or entry["sse_end"] != "finished"
            or event_ids != sorted(set(event_ids))
            or (case == "unregistered-p99" and result["answer"]["refusal_evidence"]["code"] != COMPARISON_GAP)
            or (case == "joint-p00") != (metrics["model_calls"] > 0)
            or any(metrics[name] != entry[name] for name in ("model_calls", "tool_calls"))):
            raise ValueError("Task events or counts differ from its preview entry")
        cases[case] = raw
    if sum(entry["model_calls"] for entry in summary["cases"].values()) != summary["model_calls"]:
        raise ValueError("Preview model count differs from the task receipts")
    return summary, comparison, cases


def detail(label, content):
    return f"<details><summary>{escape(label)}</summary>{content}</details>"


def json_view(value):
    return "<pre>" + escape(json.dumps(value, ensure_ascii=False, indent=2)) + "</pre>"


def references(rows):
    items = []
    for row in rows:
        url = row["url"]
        resolved = urlsplit(url)
        title = escape(row["title"])
        if (resolved.scheme == "https" and resolved.hostname in {"github.com", "pytorch.org", "docs.pytorch.org"}
            and resolved.username is None and resolved.password is None):
            title = f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{title}</a>'
        items.append(f"<li><span class='source-kind'>{escape(KINDS.get(row['kind'], row['kind']))}</span> {title}"
                     f"<code>{escape(row['source_id'])}</code></li>")
    return "<ul class='sources'>" + "".join(items) + "</ul>"


def scenario(case, receipt, entry):
    label, state = CASES[case]
    result, events = receipt["result"], receipt["events"]
    answer = result["answer"]
    # Refusal receipts may use tool sources without making any answer citations.
    selected = answer["references"]
    proof = answer.get("refusal_evidence")
    if proof and not selected:
        selected = result["trace"][proof["trace_index"]]["result"]["sources"]
    tools = [row for row in result["trace"] if row["event"] == "tool"]
    table = "<table><thead><tr><th scope='col'>工具</th><th scope='col'>回执</th></tr></thead><tbody>"
    for row in tools:
        reply = row["result"]
        code = reply["error"]["code"] if reply["error"] else reply["status"]
        table += f"<tr><td><code>{escape(row['name'])}</code></td><td>{escape(code)}</td></tr>"
    table += "</tbody></table>"
    kinds = " → ".join(row["kind"] for row in events)
    timeline = f"<p class='sequence'>{escape(kinds)}</p>{table}"
    return (f"<article id='{case}' class='panel scenario'><div class='section-title'><h2>{escape(label)}</h2>"
            f"<span class='status {state}'>{STATUSES[state]}</span></div>"
            f"<p class='answer'>{escape(answer['answer'])}</p>"
            f"<p class='counts'>工具调用 <strong>{entry['tool_calls']}</strong> · 模型调用 "
            f"<strong>{entry['model_calls']}</strong></p>"
            + detail("原问题", f"<p>{escape(result['question'])}</p>")
            + detail(f"证据来源（{len(selected)}）", references(selected))
            + detail("工具与 SSE 记录", timeline)
            + detail("完整回执", json_view(receipt)) + "</article>")


def comparison_index(receipt):
    data = receipt["data"]
    eager, graph = (data[arm]["process_p50_median"] for arm in ("baseline", "treatment"))
    relative = data["relative_change_percent"]
    if (data["unit"] != "ms" or not all(math.isfinite(value) and value > 0 for value in (eager, graph))
        or not math.isclose(relative, 100 * (graph - eager) / eager, abs_tol=1e-8)
        or data["denominator_ms"] != eager):
        raise ValueError("The registered comparison fields do not reconcile")
    bars = []
    for label, value in (("Eager", eager), ("CUDA Graph", graph)):
        bars.append(f"<div class='bar-row'><span>{label}</span><div class='bar-track' aria-hidden='true'>"
                    f"<div class='bar' style='width:{100 * value / max(eager, graph):.2f}%'></div></div>"
                    f"<strong>{value:.4f} ms</strong></div>")
    return (f"<section id='comparison' class='panel comparison'><p class='eyebrow'>P00 · {escape(data['condition']['case'])}</p>"
            "<h2>Eager 与 CUDA Graph</h2><p class='subtle'>GPU Event，按独立进程 P50 取中位数</p>"
            + "".join(bars)
            + f"<p class='counts'>相对变化 <strong>{relative:+.4f}%</strong> · 分母为 Eager</p>"
            + detail(f"实验来源（{len(receipt['sources'])}）", references(receipt["sources"]))
            + detail("完整比较回执", json_view(receipt)) + "</section>")


def render_page(summary, comparison, cases):
    style = Path(__file__).with_name("preview_report.css").read_text(encoding="utf-8")
    links = "".join(f"<a href='#{case}'>{escape(CASES[case][0])}</a>" for case in cases)
    content = "".join(scenario(case, raw, summary["cases"][case]) for case, raw in cases.items())
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Profiler Agent · 证据预览</title>
<style>{style}</style>
</head>
<body>
<a class="skip" href="#main">跳到证据</a>
<header class="masthead"><div class="wrap">
<p class="eyebrow">BERT BASE / PROFILER AGENT</p>
<h1>性能诊断证据</h1>
<p>从结论查看比较记录、工具轨迹和引用来源。</p>
</div></header>
<nav class="wrap nav" aria-label="证据导航"><a href="#comparison">计时对照</a>{links}</nav>
<main id="main" class="wrap">
<div class="overview">{comparison_index(comparison)}
<aside class="panel summary"><h2>预览范围</h2>
<dl><div><dt>已校验公开开发题</dt><dd>{summary['public_cases']}</dd></div>
<div><dt>已复核诊断场景</dt><dd>{len(cases)}</dd></div>
<div><dt>本次模型调用</dt><dd>{summary['model_calls']}</dd></div>
<div><dt>独立留出题</dt><dd>{summary['independent_cases']}</dd></div></dl>
<p class="subtle">评测版本 v{summary['evaluator_version']}<br>独立人工评分待完成。</p>
</aside></div>
{content}
</main>
<footer class="wrap"><p>证据快照 SHA256</p><code>{escape(summary['source_snapshot'])}</code></footer>
</body></html>
"""


def write_report(root, output):
    page = render_page(*load_preview(root.resolve(strict=True)))
    with output.open("x", encoding="utf-8", newline="\n") as file:
        file.write(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        write_report(args.preview, args.output)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.exit(2, f"Could not render the preview: {exc}\n")
    print(args.output)


if __name__ == "__main__":
    main()
