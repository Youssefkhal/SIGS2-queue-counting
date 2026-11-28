"""Scroll the page with CDP mouse-wheel events (Colab's notebook scroller)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.cdp_upload import WS, debug_port, page_target  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="colab")
    ap.add_argument("--dy", type=int, default=600, help="wheel delta (positive scrolls down)")
    ap.add_argument("--times", type=int, default=1)
    ap.add_argument("--x", type=float, default=900)
    ap.add_argument("--y", type=float, default=600)
    args = ap.parse_args(argv)

    port = debug_port(Path.home() / ".dsh" / "browser-stealth-profile")
    target = page_target(port, args.match)
    ws = WS(target["webSocketDebuggerUrl"])
    ws.call("Page.bringToFront")
    try:
        ws.call("Emulation.setFocusEmulationEnabled", {"enabled": True})
    except Exception:
        pass
    for _ in range(args.times):
        ws.call("Input.dispatchMouseEvent", {
            "type": "mouseWheel", "x": args.x, "y": args.y,
            "deltaX": 0, "deltaY": args.dy, "button": "none",
        })
        time.sleep(0.25)
    print("scrolled", args.dy * args.times)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
