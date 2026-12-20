# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Screenshot a local page in headless Google Chrome with JavaScript execution disabled.

Chrome is driven through the DevTools protocol: Emulation.setScriptExecutionDisabled is
the same switch as "Disable JavaScript" in DevTools. A throw-away profile is used, the
user's own Chrome is not touched.
"""
import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import websocket

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


class Cdp:
    def __init__(self, url):
        self.ws = websocket.create_connection(url, timeout=30, suppress_origin=True)
        self.n = 0

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError("%s: %s" % (method, msg["error"]))
                return msg.get("result", {})

    def wait_event(self, name, timeout=20):
        end = time.time() + timeout
        while time.time() < end:
            msg = json.loads(self.ws.recv())
            if msg.get("method") == name:
                return msg
        raise TimeoutError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("page")
    ap.add_argument("out")
    ap.add_argument("--width", type=int, default=1240)
    ap.add_argument("--height", type=int, default=1040)
    a = ap.parse_args()
    if not os.path.exists(CHROME):
        print("Google Chrome not found, skipped", file=sys.stderr)
        return 3
    profile = tempfile.mkdtemp(prefix="shapernet-chrome-")
    proc = subprocess.Popen(
        [CHROME, "--headless=new", "--no-first-run", "--no-default-browser-check", "--hide-scrollbars",
         "--remote-debugging-port=0", "--user-data-dir=" + profile, "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        port_file = os.path.join(profile, "DevToolsActivePort")
        for _ in range(100):
            if os.path.exists(port_file) and open(port_file).read().strip():
                break
            time.sleep(0.1)
        port = int(open(port_file).read().split("\n")[0])
        version = json.load(urllib.request.urlopen("http://127.0.0.1:%d/json/version" % port))
        targets = json.load(urllib.request.urlopen("http://127.0.0.1:%d/json/list" % port))
        page = next(t for t in targets if t["type"] == "page")
        cdp = Cdp(page["webSocketDebuggerUrl"])
        cdp.call("Page.enable")
        cdp.call("Emulation.setScriptExecutionDisabled", value=True)
        cdp.call("Emulation.setDeviceMetricsOverride", width=a.width, height=a.height,
                 deviceScaleFactor=1, mobile=False)
        cdp.call("Page.navigate", url="file://" + os.path.abspath(a.page))
        cdp.wait_event("Page.loadEventFired")
        time.sleep(1.5)                                    # web font decode + layout
        shot = cdp.call("Page.captureScreenshot", format="png")
        with open(a.out, "wb") as f:
            f.write(base64.b64decode(shot["data"]))
        print(json.dumps({"engine": "Google Chrome headless (Blink + HarfBuzz)", "version": version["Browser"],
                          "javascript_enabled": False,
                          "how": "DevTools Emulation.setScriptExecutionDisabled(true)",
                          "png": os.path.abspath(a.out), "pixels": [a.width, a.height]}))
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
