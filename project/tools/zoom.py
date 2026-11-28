"""Crop and upscale a region of a video frame, for reading coordinates by eye.

    python tools/zoom.py --cam ch9 --time 300 --crop 300,0,900,560 --zoom 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from roi_tool import frame_at  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", required=True)
    ap.add_argument("--time", type=float, default=300)
    ap.add_argument("--crop", required=True, help="x0,y0,x1,y1 in 1920x1080")
    ap.add_argument("--zoom", type=float, default=2.0)
    ap.add_argument("--grid", action="store_true", help="50 px grid, labelled in video coords")
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    from PIL import Image, ImageDraw

    x0, y0, x1, y1 = (int(float(v)) for v in args.crop.split(","))
    out = Path(args.out or f".work/roi/{args.cam}_zoom_{x0}_{y0}.png")
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    raw = frame_at(args.cam, args.time, out.with_name(out.stem + "_raw.png"))
    im = Image.open(raw).convert("RGB").crop((x0, y0, x1, y1))
    im = im.resize((int(im.width * args.zoom), int(im.height * args.zoom)), Image.LANCZOS)
    d = ImageDraw.Draw(im)

    if args.grid:
        step = 50
        for vx in range(0, 1921, step):
            if not (x0 <= vx <= x1):
                continue
            px = (vx - x0) * args.zoom
            d.line([(px, 0), (px, im.height)], fill=(255, 210, 0), width=1)
            if vx % 100 == 0:
                d.text((px + 2, 2), str(vx), fill=(255, 210, 0))
        for vy in range(0, 1081, step):
            if not (y0 <= vy <= y1):
                continue
            py = (vy - y0) * args.zoom
            d.line([(0, py), (im.width, py)], fill=(255, 210, 0), width=1)
            if vy % 100 == 0:
                d.text((2, py + 1), str(vy), fill=(255, 210, 0))

    im.save(out)
    print("wrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
