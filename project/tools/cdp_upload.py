"""Upload local files through a page's file input, via the Chrome DevTools Protocol.

Needed because the DSH browser tools cannot set an ``<input type=file>`` value and
Google Drive creates that input only inside its own upload flow. This drives the
stealth Chrome the browser-agent plugin launched: it reads the ephemeral debug
port from the plugin's profile, attaches to the page target, intercepts the file
chooser, clicks the page's own upload control (real CDP mouse events, so the
menu opens) and hands the chosen files to the input Chrome just created.

    python tools/cdp_upload.py --match drive.google.com \
        --trigger "New|File upload" --file out/upload/sigs2_code.zip

``--trigger`` is a ``|``-separated chain of labels to click in order, matched
against a button/menuitem's text or aria-label (prefix match).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import struct
import sys
import time
import urllib.request
from pathlib import Path


class WS:
    """Minimal RFC 6455 text-frame client (masked client frames, fragments)."""

    def __init__(self, url: str, timeout_s: float = 30.0):
        assert url.startswith("ws://")
        rest = url[5:]
        hostport, _, path = rest.partition("/")
        path = "/" + path
        host, _, port = hostport.partition(":")
        self.sock = socket.create_connection((host, int(port or 80)), timeout=timeout_s)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {hostport}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("websocket handshake closed")
            buf += chunk
        head, _, self._buf = buf.partition(b"\r\n\r\n")
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise RuntimeError("websocket handshake failed: " + head.decode(errors="replace"))
        self._id = 0

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        header = bytearray([0x80 | opcode])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", n)
        mask = os.urandom(4)
        header += mask
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("websocket closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def recv(self) -> dict:
        frag = b""
        while True:
            b0, b1 = self._read_exact(2)
            fin = b0 & 0x80
            opcode = b0 & 0x0F
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._read_exact(8))[0]
            if b1 & 0x80:
                mask = self._read_exact(4)
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(self._read_exact(length)))
            else:
                data = self._read_exact(length)
            if opcode == 0x9:  # ping
                self._send_frame(0xA, data)
                continue
            if opcode == 0x8:
                raise RuntimeError("websocket closed by peer")
            frag += data
            if fin:
                return json.loads(frag.decode())

    def call(self, method: str, params: dict | None = None, timeout_s: float = 30.0) -> dict:
        self._id += 1
        mid = self._id
        self._send_frame(0x1, json.dumps({"id": mid, "method": method, "params": params or {}}).encode())
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            msg = self.recv()
            if msg.get("id") == mid:
                return msg
        raise TimeoutError(f"no reply to {method}")

    def wait_event(self, method: str, timeout_s: float = 20.0) -> dict:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            msg = self.recv()
            if msg.get("method") == method:
                return msg
        raise TimeoutError(f"no {method} event")


def debug_port(profile: Path) -> int:
    port_file = profile / "DevToolsActivePort"
    for _ in range(50):
        if port_file.exists():
            text = port_file.read_text().strip().splitlines()
            if text and text[0].strip():
                return int(text[0].strip())
        time.sleep(0.2)
    raise RuntimeError(f"{port_file} has no port")


def page_target(port: int, match: str) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=10) as fh:
        targets = json.load(fh)
    pages = [t for t in targets if t.get("type") == "page" and match in t.get("url", "")]
    if not pages:
        raise RuntimeError(f"no page target matching {match!r}: " +
                           ", ".join(t.get("url", "?") for t in targets))
    return pages[0]


LOCATE_JS = """
(label) => {
  const want = label.toLowerCase();
  const norm = s => (s || '').replace(/\\s+/g, ' ').trim();
  const els = [...document.querySelectorAll('button,[role="button"],[role="menuitem"]')];
  const el = els.find(e => norm(e.textContent).toLowerCase().startsWith(want) ||
                           norm(e.getAttribute('aria-label')).toLowerCase().startsWith(want));
  if (!el) return {ok: false, visible: els.map(e => norm(e.textContent)).filter(Boolean).slice(0, 30)};
  const r = el.getBoundingClientRect();
  if (!r.width || !r.height) return {ok: false, reason: 'zero-size'};
  return {ok: true, x: r.x + r.width / 2, y: r.y + r.height / 2, text: norm(el.textContent)};
}
"""


def click_label(ws: WS, label: str) -> str:
    res = ws.call("Runtime.evaluate", {
        "expression": f"({LOCATE_JS})({json.dumps(label)})",
        "returnByValue": True,
    })
    val = res.get("result", {}).get("result", {}).get("value") or {}
    if not val.get("ok"):
        raise RuntimeError(f"cannot find {label!r}: {val}")
    x, y = val["x"], val["y"]
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        params = {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1}
        if kind == "mouseMoved":
            params.pop("button")
            params.pop("clickCount")
        ws.call("Input.dispatchMouseEvent", params)
        time.sleep(0.05)
    return val.get("text", label)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default=str(Path.home() / ".dsh" / "browser-stealth-profile"))
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--match", default="drive.google.com")
    ap.add_argument("--trigger", default="New|File upload")
    ap.add_argument("--file", action="append", required=True)
    ap.add_argument("--settle", type=float, default=4.0)
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between trigger clicks")
    args = ap.parse_args(argv)

    files = [str(Path(f).resolve()) for f in args.file]
    for f in files:
        if not Path(f).exists():
            print(f"missing file: {f}", file=sys.stderr)
            return 2
    port = args.port or debug_port(Path(args.profile))
    target = page_target(port, args.match)
    print(f"attached: {target['url']}")

    ws = WS(target["webSocketDebuggerUrl"])
    ws.call("Page.enable")
    ws.call("Page.bringToFront")
    try:
        ws.call("Emulation.setFocusEmulationEnabled", {"enabled": True})
    except Exception:
        pass
    for kind in ("keyDown", "keyUp"):
        ws.call("Input.dispatchKeyEvent", {
            "type": kind, "key": "Escape", "code": "Escape",
            "windowsVirtualKeyCode": 27, "nativeVirtualKeyCode": 27,
        })
    time.sleep(0.4)
    ws.call("Page.setInterceptFileChooserDialog", {"enabled": True})
    for label in args.trigger.split("|"):
        print(f"click {label!r} -> {click_label(ws, label)}")
        time.sleep(args.delay)
    ev = ws.wait_event("Page.fileChooserOpened", 20)
    backend = ev["params"]["backendNodeId"]
    print("file chooser intercepted, backendNodeId", backend)
    print(ws.call("DOM.setFileInputFiles", {"files": files, "backendNodeId": backend}))
    time.sleep(args.settle)
    print("done (upload runs in the page; check Drive)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
