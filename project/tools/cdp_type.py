"""Type text (and optionally Enter) into the focused page element via CDP."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.cdp_upload import WS, debug_port, page_target  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=str(Path.home() / ".dsh" / "browser-stealth-profile"))
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--match", default="colab")
    ap.add_argument("--text", required=True)
    ap.add_argument("--enter", action="store_true")
    ap.add_argument("--insert", action="store_true", help="use Input.insertText instead of char events")
    args = ap.parse_args(argv)

    port = args.port or debug_port(Path(args.profile))
    target = page_target(port, args.match)
    ws = WS(target["webSocketDebuggerUrl"])
    ws.call("Page.bringToFront")
    try:
        ws.call("Emulation.setFocusEmulationEnabled", {"enabled": True})
    except Exception:
        pass
    if args.insert:
        ws.call("Input.insertText", {"text": args.text})
    else:
        for ch in args.text:
            ws.call("Input.dispatchKeyEvent", {"type": "char", "text": ch})
            time.sleep(0.01)
    time.sleep(0.3)
    if args.enter:
        for kind in ("keyDown", "keyUp"):
            ws.call("Input.dispatchKeyEvent", {"type": kind, "key": "Enter", "code": "Enter",
                                               "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 13})
    print("sent", repr(args.text), "enter" if args.enter else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
