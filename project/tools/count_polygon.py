"""Count people inside each camera's polygon with YOLO26 — no tracking.

One decode pass per clip at `--fps`, one inference per frame, count = number of
person boxes whose foot point (bottom-centre) falls inside the polygon. This is
the direct answer to "how many people are in the queue", without the tracker.

    python tools/count_polygon.py --cams ch9 ch10 ch11 ch12 --fps 1 \
        --clips-dir /content/clips --out /content/drive/MyDrive/SIGS2/reports/polygon_counts

Writes counts_<cam>.csv (t, n) and summary.json; prints a one-line-per-camera table.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_any  # noqa: E402
from src.detect.detector import RoiCrop  # noqa: E402
from src.geom.zones import points_inside, zone_from_config  # noqa: E402
from src.io.frames import FrameReader  # noqa: E402


def find_clip(cam: str, clips_dir: Path | None) -> Path:
    if clips_dir and clips_dir.exists():
        for p in sorted(clips_dir.glob("*.mp4")):
            if f"{cam}.mp4" == p.name or f"{cam}_" in p.name:
                return p
    for d in ("B-9-10", "B-11-12", "Playable"):
        for p in (ROOT / d).glob("*.mp4"):
            if f"{cam}_" in p.name:
                return p
    raise SystemExit(f"no clip for {cam}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cams", nargs="+", default=["ch9", "ch10", "ch11", "ch12"])
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--target-width", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--clips-dir", default=None)
    ap.add_argument("--rois", default="calib/rois.json")
    ap.add_argument("--out", default="out/polygon_counts")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    rois = load_any(ROOT / args.rois).get("rois", {})
    clips_dir = Path(args.clips_dir) if args.clips_dir else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)

    summary = {"fps": args.fps, "weights": args.weights, "imgsz": args.imgsz,
               "conf": args.conf, "cameras": {}}
    for cam in args.cams:
        if cam not in rois:
            print(f"{cam}: no polygon in {args.rois}", file=sys.stderr)
            continue
        clip = find_clip(cam, clips_dir)
        reader = FrameReader(clip)
        cfg = rois[cam]
        zone = zone_from_config(cfg, name=cam)
        poly = zone.poly
        crop = RoiCrop.around([poly], (reader.height, reader.width), margin=80)

        counts: list[tuple[float, int]] = []
        buf: list[tuple[float, np.ndarray, float]] = []
        t0 = time.time()

        def flush():
            if not buf:
                return
            results = model.predict(
                [b[1] for b in buf], imgsz=args.imgsz, conf=args.conf,
                classes=[0], verbose=False,
            )
            for (t, _img, scale), res in zip(buf, results):
                boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.empty((0, 4))
                n = 0
                if len(boxes):
                    full = crop.to_frame(boxes, scale)
                    feet = np.column_stack([(full[:, 0] + full[:, 2]) / 2.0, full[:, 3]])
                    n = int(points_inside(poly, feet).sum())
                counts.append((float(t), n))
            buf.clear()

        for t, _pts, frame in reader.grid(args.fps, stop=args.max_seconds):
            c, scale = crop.apply(frame, target_width=args.target_width)
            buf.append((t, c, scale))
            if len(buf) >= args.batch:
                flush()
        flush()

        elapsed = time.time() - t0
        with open(out / f"counts_{cam}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "n"])
            w.writerows(counts)

        ns = np.array([n for _, n in counts], dtype=float)
        summary["cameras"][cam] = {
            "clip": clip.name,
            "frames": len(counts),
            "seconds": round(elapsed, 1),
            "n_mean": round(float(ns.mean()), 2) if len(ns) else 0,
            "n_max": int(ns.max()) if len(ns) else 0,
            "n_min": int(ns.min()) if len(ns) else 0,
            "n_median": float(np.median(ns)) if len(ns) else 0,
            "counts": [{"t": t, "n": n} for t, n in counts],
        }
        print(f"{cam:5s} {clip.name[-30:]:32s} frames={len(counts):4d} "
              f"mean={ns.mean():5.1f} median={np.median(ns):5.1f} max={int(ns.max()) if len(ns) else 0:3d} "
              f"({elapsed:.1f}s)")

    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("wrote", out / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
