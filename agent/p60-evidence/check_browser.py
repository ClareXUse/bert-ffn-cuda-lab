"""Open the portable report in headless Chrome and verify desktop and mobile behavior."""

import argparse
import base64
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.request import ProxyHandler, build_opener

from websockets.sync.client import connect


def inspect(socket, html, work):
    identifier = 0

    def call(method, **params):
        nonlocal identifier
        identifier += 1
        socket.send(json.dumps({"id": identifier, "method": method, "params": params}))
        while True:
            message = json.loads(socket.recv(timeout=8))
            if message.get("id") == identifier:
                if "error" in message:
                    raise ValueError(f"Chrome did not complete {method}: {message['error']}")
                return message["result"]

    def evaluate(expression):
        reply = call("Runtime.evaluate", expression=expression, returnByValue=True)
        if "exceptionDetails" in reply:
            raise ValueError("Browser probe raised an exception")
        return reply["result"]["value"]

    call("Network.enable")
    call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
    views = {}
    for name, width, height in (("desktop", 1366, 900), ("mobile", 390, 844)):
        call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=name == "mobile")
        call("Page.navigate", url=html.as_uri())
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if evaluate("document.readyState === 'complete' && Boolean(document.querySelector('article#partial-trace'))"):
                break
            time.sleep(.05)
        else:
            raise ValueError("The local report did not load offline")
        view = evaluate("""({
            viewport: innerWidth,
            width: document.documentElement.clientWidth,
            contentWidth: document.documentElement.scrollWidth,
            cases: [...document.querySelectorAll('article')].map(row => row.id),
            networkResources: performance.getEntriesByType('resource').length,
            details: document.querySelectorAll('details').length
        })""")
        if (view["viewport"] != width or view["contentWidth"] != view["width"] or view["networkResources"] != 0
            or view["cases"] != ["joint-p00", "partial-trace", "unregistered-p99"]):
            raise ValueError(f"Unexpected offline {name} layout: {view}")
        overview = call("Page.captureScreenshot", format="png")["data"]
        (work / f"{name}-overview.png").write_bytes(base64.b64decode(overview))
        evaluate("""document.querySelector("nav a[href='#partial-trace']").click(); true""")
        if not evaluate("location.hash === '#partial-trace'"):
            raise ValueError("Case navigation did not update the document location")
        focused = evaluate("""(() => {
            const summary = document.querySelector('#partial-trace details:nth-of-type(2) summary');
            summary.focus();
            return document.activeElement === summary;
        })()""")
        if not focused:
            raise ValueError("Evidence disclosure could not take keyboard focus")
        call("Input.dispatchKeyEvent", type="keyDown", key=" ", code="Space", text=" ", windowsVirtualKeyCode=32)
        call("Input.dispatchKeyEvent", type="keyUp", key=" ", code="Space", windowsVirtualKeyCode=32)
        if not evaluate("document.querySelector('#partial-trace details:nth-of-type(2)').open"):
            raise ValueError("Evidence disclosure did not open from the keyboard")
        evaluate("document.querySelector('#partial-trace details:last-child summary').click(); true")
        if not evaluate("""document.querySelector('#partial-trace details:last-child').open &&
                            document.documentElement.scrollWidth === document.documentElement.clientWidth"""):
            raise ValueError("Opening a raw receipt makes the page overflow")
        screenshot = call("Page.captureScreenshot", format="png")["data"]
        (work / f"{name}.png").write_bytes(base64.b64decode(screenshot))
        views[name] = {**view, "keyboard_disclosure": True, "case_anchor": True, "raw_receipt_fits": True}
    return views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chrome", "report", "workdir", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    args.workdir.mkdir()
    with TemporaryDirectory(prefix="profiler-viewer-") as user_data:
        process = subprocess.Popen([str(args.chrome), "--headless=new", "--remote-debugging-port=0",
                                    f"--user-data-dir={user_data}", "--no-first-run", "--disable-extensions",
                                    "--disable-background-networking", "about:blank"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            active = Path(user_data) / "DevToolsActivePort"
            deadline = time.monotonic() + 12
            while not active.is_file() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(.05)
            port = int(active.read_text().splitlines()[0])
            with build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
                targets = json.load(response)
            page = next(item for item in targets if item["type"] == "page")
            with connect(page["webSocketDebuggerUrl"], proxy=None, open_timeout=5) as socket:
                result = inspect(socket, args.report.resolve(strict=True), args.workdir)
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
