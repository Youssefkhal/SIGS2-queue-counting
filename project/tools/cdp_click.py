"""Click page elements by label with real CDP mouse events (focus emulation on).

    python tools/cdp_click.py --match colab --label Runtime --label "Run all"

Useful where browser_click's actionability check hangs (Colab) or where a menu
needs a trusted mousedown (Google Drive's New button).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.cdp_upload import WS, click_label, debug_port, page_target  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=str(Path.home() / ".dsh" / "browser-stealth-profile"))
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--match", default="colab")
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--at", default=None, help="x,y click coordinates")
    ap.add_argument("--delay", type=float, default=0.8)
    ap.add_argument("--escape-first", action="store_true")
    args = ap.parse_args(argv)

    port = args.port or debug_port(Path(args.profile))
    target = page_target(port, args.match)
    print("attached:", target["url"])
    ws = WS(target["webSocketDebuggerUrl"])
    ws.call("Page.enable")
    ws.call("Page.bringToFront")
    try:
        ws.call("Emulation.setFocusEmulationEnabled", {"enabled": True})
    except Exception:
        pass
    if args.escape_first:
        for kind in ("keyDown", "keyUp"):
            ws.call("Input.dispatchKeyEvent", {"type": kind, "key": "Escape", "code": "Escape",
                                               "windowsVirtualKeyCode": 27, "nativeVirtualKeyCode": 27})
        time.sleep(0.4)
    for label in args.label:
        try:
            print(f"click {label!r} -> {click_label(ws, label)}")
        except RuntimeError as exc:
            print(f"FAILED {label!r}: {exc}", file=sys.stderr)
            return 1
        time.sleep(args.delay)
    if args.at:
        x, y = (float(v) for v in args.at.split(","))
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            params = {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1}
            if kind == "mouseMoved":
                params.pop("button")
                params.pop("clickCount")
            ws.call("Input.dispatchMouseEvent", params)
            time.sleep(0.05)
        print(f"clicked at {x},{y}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
