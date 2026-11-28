"""Draw candidate queue polygons on real 1080p frames and save annotated PNGs.

The blue line only exists in three 1329x683 screenshots; everything the pipeline
uses must be in 1920x1080 video coordinates. This tool is how a polygon gets
from one to the other without guessing.

Examples:
    # the brief's screenshot box, projected into video pixels, for comparison
    python tools/roi_tool.py --cam ch9 --time 300 --box 324,14,584,297 --out .work/roi/ch9_box.png

    # a hand-drawn polygon with a coordinate grid
    python tools/roi_tool.py --cam ch9 --time 300 --poly "470,60 830,60 860,470 470,470" --grid
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

SHOT_W, SHOT_H = 1329, 683
VID_W, VID_H = 1920, 1080
SX, SY = VID_W / SHOT_W, VID_H / SHOT_H  # 1.4447, 1.5813


def ffmpeg_exe() -> str:
    local = ROOT / ".tools" / "ffmpeg"
    if local.exists():
        sys.path.insert(0, str(local))
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil

        exe = shutil.which("ffmpeg")
        if not exe:
            raise SystemExit("no ffmpeg")
        return exe


def find_clip(cam: str) -> Path:
    for d in ("B-9-10", "B-11-12"):
        for p in (ROOT / d).glob("*.mp4"):
            if f"{cam}_" in p.name:
                return p
    raise SystemExit(f"no clip for {cam}")


def frame_at(cam: str, t: float, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    clip = find_clip(cam)
    last_err = ""
    for attempt in (t, max(0.0, t - 0.5), max(0.0, t - 1.0)):
        cmd = [
            ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y",
            "-ss", f"{attempt:.3f}", "-i", str(clip),
            "-frames:v", "1", str(out),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and out.exists():
            return out
        last_err = r.stderr.strip()
    raise SystemExit(f"ffmpeg could not grab {cam} at {t}s: {last_err[:300]}")


def parse_poly(s: str):
    pts = []
    for chunk in s.replace(";", " ").split():
        x, y = chunk.split(",")
        pts.append((float(x), float(y)))
    return pts


def from_box(s: str):
    x0, y0, x1, y1 = (float(v) for v in s.split(","))
    return [(x0 * SX, y0 * SY), (x1 * SX, y0 * SY), (x1 * SX, y1 * SY), (x0 * SX, y1 * SY)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", required=True)
    ap.add_argument("--time", type=float, default=300)
    ap.add_argument("--poly", help='"x,y x,y ..." in 1920x1080 video pixels')
    ap.add_argument("--box", help='"x0,y0,x1,y1" in 1329x683 screenshot pixels (upscaled for you)')
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--fill", action="store_true", help="translucent fill, to see who is inside")
    ap.add_argument("--out")
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)

    from PIL import Image, ImageDraw

    pts = parse_poly(args.poly) if args.poly else from_box(args.box) if args.box else None
    out = Path(args.out or f".work/roi/{args.cam}_t{int(args.time)}.png")
    if not out.is_absolute():
        out = ROOT / out

    raw = frame_at(args.cam, args.time, out.with_name(out.stem + "_raw.png"))
    im = Image.open(raw).convert("RGB")
    d = ImageDraw.Draw(im)

    if args.grid:
        for x in range(0, VID_W, 100):
            d.line([(x, 0), (x, VID_H)], fill=(255, 210, 0), width=1)
            if x % 200 == 0:
                d.text((x + 3, 4), str(x), fill=(255, 210, 0))
        for y in range(0, VID_H, 100):
            d.line([(0, y), (VID_W, y)], fill=(255, 210, 0), width=1)
            if y % 200 == 0:
                d.text((4, y + 2), str(y), fill=(255, 210, 0))

    if pts:
        if getattr(args, "fill", False):
            layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
            ImageDraw.Draw(layer).polygon(pts, fill=(0, 220, 120, 70))
            im = Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")
            d = ImageDraw.Draw(im)
        d.polygon(pts, outline=(0, 220, 120), width=4)
        for i, (x, y) in enumerate(pts):
            d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(255, 40, 40))
            d.text((x + 9, y - 9), f"{i}:{int(x)},{int(y)}", fill=(255, 220, 0))

    if args.label:
        d.text((20, 1060), args.label, fill=(0, 255, 120))

    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    print("wrote", out.relative_to(ROOT) if out.is_relative_to(ROOT) else out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
