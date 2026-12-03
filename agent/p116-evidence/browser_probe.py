"""Rehearse two synthetic authoring cases in Chromium with network access disabled."""

import argparse
from contextlib import suppress
import errno
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import ProxyHandler, build_opener
from zipfile import ZipFile

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.eval_freeze import FreezeError
from agent.evaluation_snapshot import encode
from agent.holdout_authoring import file_records, inspect_packet
from agent.holdout_input_check import inspect_inputs
from agent.reviewer_preflight import preflight


def until(check, explanation, *, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(0.05)
    raise ValueError(explanation)


def wait_for_download(path, matches):
    def complete():
        try:
            return matches(json.loads(path.read_bytes()))
        except (OSError, ValueError):
            return False

    # Chromium can create the target path before the download has been committed.
    until(complete, f"The browser did not finish writing {path.name}")


def check_detached(archive, expected_sha256, scratch):
    index, files, digest = inspect_packet(archive, expected_sha256=expected_sha256)
    altered = scratch / "altered.zip"
    with ZipFile(archive) as source, ZipFile(altered, "w") as target:
        members = {name: source.read(name) for name in source.namelist()}
        manifest = json.loads(members.pop("manifest.json"))
        members["AUTHORING.html"] += b"<!-- modified -->"
        manifest["files"] = file_records(members)
        for name, raw in {**members, "manifest.json": encode(manifest)}.items():
            target.writestr(name, raw)
    for fingerprint, message in ((digest, "separately supplied SHA-256"), (None, "page differs from its evidence and schemas")):
        try:
            inspect_packet(altered, expected_sha256=fingerprint)
        except FreezeError as error:
            if message not in str(error):
                raise
        else:
            raise ValueError("A modified authoring page survived detached verification")
    (scratch / "AUTHORING.html").write_bytes(files["AUTHORING.html"])
    return index, digest


def download_listener(socket, folder):
    socket.send(json.dumps({"id": 1, "method": "Browser.setDownloadBehavior", "params": {
        "behavior": "allow", "downloadPath": str(folder), "eventsEnabled": True,
    }}))
    reply = json.loads(socket.recv(timeout=8))
    if reply.get("id") != 1 or "error" in reply:
        raise ValueError(f"Chromium did not enable download events: {reply}")

    def completed(filename):
        guid = None
        deadline = time.monotonic() + 10
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                event = json.loads(socket.recv(timeout=remaining))
            except TimeoutError:
                break
            fields = event.get("params", {})
            if event.get("method") == "Browser.downloadWillBegin" and fields.get("suggestedFilename") == filename:
                guid = fields["guid"]
            if event.get("method") == "Browser.downloadProgress" and guid is not None and fields.get("guid") == guid:
                if fields.get("state") == "completed":
                    return
                if fields.get("state") == "canceled":
                    break
        raise ValueError(f"Chromium did not complete the download of {filename}")

    return completed


def open_browser(socket, scratch, index, download_completed):
    request_id = 0

    def call(method, **params):
        nonlocal request_id
        request_id += 1
        socket.send(json.dumps({"id": request_id, "method": method, "params": params}))
        while True:
            response = json.loads(socket.recv(timeout=8))
            if response.get("id") == request_id:
                if "error" in response:
                    raise ValueError(f"{method}: {response['error']}")
                return response["result"]

    def js(expression):
        reply = call("Runtime.evaluate", expression=expression, returnByValue=True)
        if "exceptionDetails" in reply:
            raise ValueError(reply["result"].get("description", expression))
        return reply["result"].get("value")

    def click(selector):
        js(f"document.querySelector({json.dumps(selector)}).click()")

    def select(term):
        js(f'$("search").value = {json.dumps(term)}; $("search").dispatchEvent(new Event("input"))')
        if js('$("evidence-results").options.length') != 1:
            raise ValueError("Search did not isolate the evidence")

    def add(suffix, question, evidence_group, reviewer_check):
        fields = {"id": "p116-fixture-" + suffix, "question": question, "group": evidence_group,
                  "template": "template:p116-" + suffix, "check": reviewer_check}
        for field, value in fields.items():
            js(f'$("new-{field}").value = {json.dumps(value)}')
        js('$("new-item").requestSubmit()')
        if js('$("active-case").value') != fields["id"]:
            raise ValueError("The browser did not create and select the question")

    call("Network.enable")
    call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
    layout = {}
    for name, width, height in (("desktop", 1366, 900), ("mobile", 390, 844)):
        call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=name == "mobile")
        call("Page.navigate", url=(scratch / "AUTHORING.html").as_uri() + "?" + name)
        until(lambda: js(f'location.search === "?{name}" && Boolean(document.getElementById("evidence-results")?.options.length)'),
              "The local page did not load")
        view = js("""({viewport: innerWidth, width: document.documentElement.clientWidth,
                       content: document.documentElement.scrollWidth, resources: performance.getEntriesByType('resource').length})""")
        if view["viewport"] != width or view["content"] != view["width"] or view["resources"] != 0:
            raise ValueError(f"Unexpected offline {name} layout: {view}")
        layout[name] = {"viewport": width, "no_horizontal_overflow": True, "external_resources": 0}

    run_id, run = next((key, row) for key, row in index["runs"].items()
                       if row["config"]["result"]["data"].get("excluded_timing_rounds"))
    timing, = run["config"]["result"]["data"]["native_timing"]
    select(run_id)
    add("clock", f"For {run_id}, what was GPU Event P95 in round {timing['round']}?", "experiment:p116-fixture",
        "Check the retained round and GPU Event clock.")
    if js('document.querySelector("#evidence-detail .minor:last-of-type").textContent.includes("已排除")') is not True:
        raise ValueError("The retained and excluded timing rounds are not distinguished")
    js('Array.from(document.querySelectorAll(".measure")).find(row => row.textContent.includes("GPU Event P95")).querySelector("button").click()')
    native, = js('JSON.parse($("label-text").value)[0].native_timings')
    if native != {"run_id": run_id, "round": timing["round"], "basis": "gpu_event", "percentile": "p95",
                  "unit": "ms", "value": timing["gpu_p95_ms"]}:
        raise ValueError("The selected native timing differs from the registered value")

    fact = next(row for row in index["documents"] if row["fact_id"] == "benchmark_blocked_autorange")
    select(fact["fact_id"])
    add("doc", "How does blocked_autorange pick the timing block size in PyTorch 2.7?", "document:p116-fixture",
        "Check calibration and timing overhead against the pinned section.")
    click("#evidence-detail button")
    if js('JSON.parse($("label-text").value)[1].source_ids') != [row["id"] for row in fact["proofs"]]:
        raise ValueError("The evidence selection lost a pinned document source")

    text = js('$("label-text").value')
    js('$("label-text").value = "["')
    click("#check")
    if not js('$("status").classList.contains("error")'):
        raise ValueError("Malformed JSON passed the browser checks")
    js(f'$("label-text").value = {json.dumps(text)}')
    click("#save-draft")
    draft = scratch / "authoring-draft.json"
    download_completed(draft.name)
    wait_for_download(draft, lambda value: isinstance(value, dict) and value.get("labels") == text)
    call("Page.reload", ignoreCache=True)
    until(lambda: js('document.getElementById("label-text")?.value === "[]"'), "The authoring page did not reload")
    root = call("DOM.getDocument")["root"]["nodeId"]
    file_input = call("DOM.querySelector", nodeId=root, selector="#draft-file")["nodeId"]
    call("DOM.setFileInputFiles", nodeId=file_input, files=[str(draft)])
    until(lambda: js('$("status").textContent.includes("已载入草稿")'), "The browser did not restore the saved draft")
    click("#check")
    if not js('$("status").textContent.includes("格式检查通过")'):
        raise ValueError(js('$("status").textContent'))
    for name, editor in (("questions", "question-text"), ("labels", "label-text")):
        expected = js(f'JSON.parse($("{editor}").value)')
        click("#download-" + name)
        path = scratch / (name + ".json")
        download_completed(path.name)
        wait_for_download(path, lambda value: value == expected)
    return layout


def browser_endpoint(process, profile, log_path):
    expected = re.compile(r"ws://127\.0\.0\.1:(\d+)/devtools/browser/[a-f0-9-]+")
    port_file = profile / "DevToolsActivePort"

    def discover():
        if process.poll() is not None:
            raise ValueError(f"Chromium exited during startup with status {process.returncode}")
        with suppress(OSError):
            parts = port_file.read_text(encoding="ascii").splitlines()
            if len(parts) == 2 and (match := expected.fullmatch(f"ws://127.0.0.1:{parts[0]}{parts[1]}")):
                return int(match[1]), match[0]
        if match := expected.search(log_path.read_text(encoding="utf-8", errors="replace")):
            return int(match[1]), match[0]
        return None

    try:
        return until(discover, "Chromium did not publish its local debugging endpoint", seconds=25)
    except ValueError as exc:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:].strip()
        raise ValueError(f"{exc}. Browser startup log: {tail or '(empty)'}") from exc


def run(args, scratch):
    index, digest = check_detached(args.packet, args.sha256, scratch)
    profile = scratch / "chromium"
    log_path = scratch / "chromium.log"
    linux_options = ["--disable-dev-shm-usage"] if sys.platform.startswith("linux") else []
    with log_path.open("wb") as log:
        process = subprocess.Popen([str(args.chrome.resolve(strict=True)), "--headless=new", "--remote-debugging-port=0",
                                    f"--user-data-dir={profile}", "--no-first-run", "--disable-extensions",
                                    "--disable-gpu", "--disable-background-networking", *linux_options, "about:blank"],
                                   stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        port, browser_url = browser_endpoint(process, profile, log_path)
        with build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
            targets = json.load(response)
        page = next(row for row in targets if row["type"] == "page")
        with connect(browser_url, proxy=None, open_timeout=5) as browser, connect(
            page["webSocketDebuggerUrl"], proxy=None, open_timeout=5,
        ) as socket:
            try:
                layout = open_browser(socket, scratch, index, download_listener(browser, scratch))
            finally:
                # Close the browser through DevTools so background processes finish with the profile.
                with suppress(ConnectionClosed, TimeoutError):
                    browser.send(json.dumps({"id": 2, "method": "Browser.close"}))
                    browser.recv(timeout=2)
    finally:
        try:
            process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
    questions, labels = (scratch / name for name in ("questions.json", "labels.json"))
    schema = inspect_inputs(questions.read_bytes(), labels.read_bytes())
    if not schema["format_passed"]:
        raise ValueError(schema)
    commitment = scratch / "fixture-freeze.json"
    review = preflight(args.root, args.prepared, questions, labels, scratch / "fixture-report.json", freeze=commitment)
    if not review["ready"] or review["holdout_cases"] != 2 or not commitment.is_file():
        raise ValueError("The two browser exports did not pass formal preflight")
    return {"archive_sha256": digest, "run_records": len(index["runs"]), "document_facts": len(index["documents"]),
            "evidence_groups": len(index["groups"]), "offline_layout": layout, "clock_and_document_selection": True,
            "modified_page_rejected_with_recomputed_manifest": True, "malformed_draft_rejected": True,
            "draft_saved_and_restored": True, "python_preflight_rehearsal_cases": review["holdout_cases"],
            "independent_holdout_cases": 0, "new_model_generations": 0, "new_gpu_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chrome", "packet", "root", "prepared", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    scratch = TemporaryDirectory(prefix="profiler-authoring-ui-")
    try:
        result = run(args, Path(scratch.name))
    finally:
        deadline = time.monotonic() + 5
        while True:
            try:
                scratch.cleanup()
                break
            except OSError as exc:
                if exc.errno not in {errno.ENOTEMPTY, errno.EBUSY, errno.EACCES} or time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
    with args.output.open("xb") as output:
        output.write(encode(result))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
