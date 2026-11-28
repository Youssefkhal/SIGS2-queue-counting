"""Save a PNG of the shared page via CDP, so the image can be read locally.

    python tools/cdp_shot.py --out out/shot.png [--full] [--match colab]

browser_screenshot returns a data URL that never lands on disk; this attaches to
the same Chrome the plugin drives (stealth profile) and writes the capture.
"""

from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.cdp_upload import WS, debug_port, page_target  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=str(Path.home() / ".dsh" / "browser-stealth-profile"))
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--match", default="")
    ap.add_argument("--out", default="out/shot.png")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args(argv)

    port = args.port or debug_port(Path(args.profile))
    target = page_target(port, args.match)
    ws = WS(target["webSocketDebuggerUrl"])
    params = {"format": "png"}
    if args.full:
        params["captureBeyondViewport"] = True
    res = ws.call("Page.captureScreenshot", params, 30)
    data = res["result"]["data"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(base64.b64decode(data))
    print(out, out.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
