"""Verify the per-camera clock offset from the burned-in OSD.

Extracts the top-right OSD strip at chosen timestamps from each clip, stacks the
four cameras for each timestamp into one image, and writes it to .work/osd/.
Reading the result is the point: the offset is a fact about the pixels, not
something to infer from file names.

    python tools/osd_check.py --times 10 300 595
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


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
            raise SystemExit(
                "No ffmpeg. Install it, or: pip install --target .tools/ffmpeg imageio-ffmpeg"
            )
        return exe


def find_clips() -> dict:
    clips = {}
    for d in ("B-9-10", "B-11-12"):
        for p in (ROOT / d).glob("*.mp4"):
            for n in (9, 10, 11, 12):
                if f"ch{n}_" in p.name or f"ch{n}." in p.name:
                    clips.setdefault(f"ch{n}", p)
    return dict(sorted(clips.items()))


def grab(ffmpeg: str, clip: Path, t: float, out: Path, crop: str, scale: float) -> bool:
    vf = f"crop={crop},scale=iw*{scale}:ih*{scale}:flags=lanczos"
    cmd = [
        ffmpeg, "-nostdin", "-loglevel", "error", "-y",
        "-ss", f"{t}", "-i", str(clip),
        "-frames:v", "1", "-vf", vf, str(out),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  ffmpeg failed for {clip.name} @ {t}s: {r.stderr.strip()[:200]}")
        return False
    return out.exists()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--times", type=float, nargs="+", default=[10, 300, 595])
    ap.add_argument("--crop", default="1420:8:490:104", help="x:y:w:h in the 1920x1080 frame")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--out", default=".work/osd")
    args = ap.parse_args(argv)

    from PIL import Image, ImageDraw

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ffmpeg = ffmpeg_exe()
    clips = find_clips()
    if not clips:
        raise SystemExit("no clips found in B-9-10/ or B-11-12/")
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    tiles = {}
    for t in args.times:
        for cam, clip in clips.items():
            p = outdir / f"{cam}_{int(t):04d}.png"
            if not grab(ffmpeg, clip, t, p, args.crop, args.scale):
                continue
            tiles[(t, cam)] = Image.open(p).convert("RGB")

    if not tiles:
        raise SystemExit("no frames extracted")

    w = max(im.width for im in tiles.values())
    h = max(im.height for im in tiles.values())
    label_h = 26

    # One image per timestamp, cameras stacked vertically: the four OSD clocks
    # for the same seek time, directly comparable at a glance.
    made = []
    for t in args.times:
        ims = [(cam, tiles[(t, cam)]) for cam in clips if (t, cam) in tiles]
        if not ims:
            continue
        H = (h + label_h) * len(ims)
        canvas = Image.new("RGB", (w + 130, H), (18, 18, 18))
        d = ImageDraw.Draw(canvas)
        for i, (cam, im) in enumerate(ims):
            y = i * (h + label_h)
            d.text((6, y + h // 2 - 4), f"{cam} +{t:.0f}s", fill=(0, 220, 120))
            canvas.paste(im, (128, y))
        p = outdir / f"osd_t{int(t):03d}.png"
        canvas.save(p)
        made.append(p)
        print("wrote", p.relative_to(ROOT))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
