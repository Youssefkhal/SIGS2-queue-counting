"""Build the ground-truth annotation sheets (§7.1).

21 timestamps every 30 s is the evaluation set. This tool extracts those frames,
draws the queue polygon on each, and lays them out as numbered contact sheets
plus a CSV template. A human then counts the people *inside the green polygon*
and fills the CSV — that CSV is the number every accuracy claim is measured
against, so it is deliberately produced by a human and not by the pipeline.

    python tools/gt_sheet.py --cams ch9 ch11 --every 30
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from roi_tool import frame_at  # noqa: E402
from src.config import load_any  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", nargs="+", default=["ch9", "ch11"])
    ap.add_argument("--every", type=float, default=30.0)
    ap.add_argument("--end", type=float, default=600.0)
    ap.add_argument("--per-sheet", type=int, default=6)
    ap.add_argument("--rois", default="calib/rois.json")
    ap.add_argument("--out", default="out/gt")
    ap.add_argument("--zoom", type=float, default=0.62)
    args = ap.parse_args(argv)

    from PIL import Image, ImageDraw

    rois = load_any(ROOT / args.rois)["rois"]
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    times = []
    t = 0.0
    while t <= args.end + 1e-9:
        times.append(round(t, 3))
        t += args.every

    made = []
    for cam in args.cams:
        if cam not in rois:
            print(f"skip {cam}: no polygon")
            continue
        poly = rois[cam]["polygon"]
        tiles = []
        for i, ts in enumerate(times):
            tagname = f"{cam}_t{int(ts):03d}_raw.png"
            raw = frame_at(cam, ts, outdir / tagname)
            im = Image.open(raw).convert("RGB")
            d = ImageDraw.Draw(im)
            d.polygon([tuple(p) for p in poly], outline=(0, 230, 120), width=5)
            im = im.resize((int(im.width * args.zoom), int(im.height * args.zoom)), Image.LANCZOS)
            dd = ImageDraw.Draw(im)
            dd.rectangle([0, 0, 250, 34], fill=(0, 0, 0))
            dd.text((8, 9), f"#{i:02d}  t={ts:.0f}s  {cam}", fill=(0, 255, 140))
            tiles.append(im)
            raw.unlink(missing_ok=True)

        per = args.per_sheet
        for s in range(0, len(tiles), per):
            chunk = tiles[s : s + per]
            w, h = chunk[0].size
            sheet = Image.new("RGB", (w * 2, h * ((len(chunk) + 1) // 2)), (15, 15, 15))
            for k, im in enumerate(chunk):
                sheet.paste(im, ((k % 2) * w, (k // 2) * h))
            p = outdir / f"{cam}_sheet_{s // per + 1}.png"
            sheet.save(p)
            made.append(p)
            print("wrote", p.relative_to(ROOT))

    csv_path = outdir / "counts_template.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["index", "seconds", *[f"n_{c}" for c in args.cams], "adjudicated", "notes"]
        )
        for i, ts in enumerate(times):
            w.writerow([i, f"{ts:.0f}", *["" for _ in args.cams], "", ""])
    print("wrote", csv_path.relative_to(ROOT))
    print(
        f"\n{len(times)} timestamps, {len(made)} sheets.\n"
        "Count the passengers whose feet are inside the green polygon, per camera,\n"
        "and fill the n_<cam> columns. Staff exclusion is open question Q2; until it is\n"
        "answered, record them separately in notes rather than silently including them."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
