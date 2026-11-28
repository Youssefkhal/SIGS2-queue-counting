"""Type into the focused element with real key events (works with xterm.js)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.cdp_upload import WS, debug_port, page_target  # noqa: E402

SPECIAL = {
    " ": ("Space", 32, 0),
    "/": ("Slash", 191, 0),
    "-": ("Minus", 189, 0),
    ".": ("Period", 190, 0),
    "_": ("Minus", 189, 8),
    ":": ("Semicolon", 186, 8),
    "|": ("Backslash", 220, 8),
    "=": ("Equal", 187, 0),
    "(": ("Digit9", 57, 8),
    ")": ("Digit0", 48, 8),
    "[": ("BracketLeft", 219, 0),
    "]": ("BracketRight", 221, 0),
    ",": ("Comma", 188, 0),
    "'": ("Quote", 222, 0),
    '"': ("Quote", 222, 8),
    "*": ("Digit8", 56, 8),
    "!": ("Digit1", 49, 8),
    "%": ("Digit5", 53, 8),
    "+": ("Equal", 187, 8),
}


def send_char(ws, ch: str) -> None:
    if ch.isalpha() and ch.isascii():
        up = ch.upper()
        key, code, vk, mods = ch, "Key" + up, ord(up), 0
    elif ch.isdigit():
        key, code, vk, mods = ch, "Digit" + ch, ord(ch), 0
    elif ch in SPECIAL:
        code, vk, mods = SPECIAL[ch]
        key = ch
    else:
        key, code, vk, mods = ch, "", 0, 0
    ws.call("Input.dispatchKeyEvent", {
        "type": "keyDown", "key": key, "code": code, "text": ch,
        "unmodifiedText": ch, "windowsVirtualKeyCode": vk,
        "nativeVirtualKeyCode": vk, "modifiers": mods,
    })
    ws.call("Input.dispatchKeyEvent", {
        "type": "keyUp", "key": key, "code": code,
        "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk, "modifiers": mods,
    })
    time.sleep(0.02)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="colab")
    ap.add_argument("--text", required=True)
    ap.add_argument("--enter", action="store_true")
    args = ap.parse_args(argv)

    port = debug_port(Path.home() / ".dsh" / "browser-stealth-profile")
    target = page_target(port, args.match)
    ws = WS(target["webSocketDebuggerUrl"])
    ws.call("Page.bringToFront")
    try:
        ws.call("Emulation.setFocusEmulationEnabled", {"enabled": True})
    except Exception:
        pass
    for ch in args.text:
        send_char(ws, ch)
    if args.enter:
        for kind in ("keyDown", "keyUp"):
            ws.call("Input.dispatchKeyEvent", {"type": kind, "key": "Enter", "code": "Enter",
                                               "windowsVirtualKeyCode": 13,
                                               "nativeVirtualKeyCode": 13})
    print("sent", repr(args.text), "enter" if args.enter else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
