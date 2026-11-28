"""Detect + number every person, and write an annotated mp4 per camera.

    python tools/annotate_video.py --cams ch9 ch10 ch11 ch12 --fps 5 \
        --clips-dir /content/clips --out-dir /content/drive/MyDrive/SIGS2/videos

For each sampled frame YOLO26 detects people, ByteTrack keeps an id per person,
and the frame is drawn with: a circle + box per person, `#id`, the number
currently inside the polygon, and the cumulative total of unique ids seen.
The mp4 is written to `--out-dir`; the weights used are copied next to it.
"""

from __future__ import annotations

import argparse
import json
import shutil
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

GREEN = (60, 220, 90)
AMBER = (40, 170, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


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
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--target-width", type=int, default=1280)
    ap.add_argument("--out-width", type=int, default=960, help="output video width (0 = source)")
    ap.add_argument("--half", action="store_true", default=True, help="FP16 inference on GPU")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--clips-dir", default=None)
    ap.add_argument("--rois", default="calib/rois.json")
    ap.add_argument("--out-dir", default="out/videos")
    args = ap.parse_args(argv)

    import cv2
    from ultralytics import YOLO

    rois = load_any(Path(args.rois) if Path(args.rois).is_absolute() else ROOT / args.rois).get("rois", {})
    clips_dir = Path(args.clips_dir) if args.clips_dir else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"weights": args.weights, "fps": args.fps, "imgsz": args.imgsz, "conf": args.conf, "cameras": {}}

    for cam in args.cams:
        if cam not in rois:
            print(f"{cam}: no polygon", file=sys.stderr)
            continue
        clip = find_clip(cam, clips_dir)
        reader = FrameReader(clip)
        zone = zone_from_config(rois[cam], name=cam)
        poly = zone.poly.astype(np.int32)
        crop = RoiCrop.around([poly], (reader.height, reader.width), margin=80)

        ow = args.out_width or reader.width
        oh = int(round(reader.height * ow / reader.width))
        out_path = out_dir / f"{cam}_numbered.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 args.fps, (ow, oh))
        if not writer.isOpened():
            print(f"cannot open writer for {out_path}", file=sys.stderr)
            continue

        model = YOLO(args.weights)  # fresh tracker state per camera
        seen_ids: set[int] = set()
        n_frames = 0
        n_in_max = 0
        t0 = time.time()

        for t, _pts, frame in reader.grid(args.fps, stop=args.max_seconds):
            c, scale = crop.apply(frame, target_width=args.target_width)
            r = model.track(c, imgsz=args.imgsz, conf=args.conf, classes=[0],
                            half=args.half, persist=True, tracker="bytetrack.yaml",
                            verbose=False)[0]

            vis = frame.copy()
            cv2.polylines(vis, [poly], True, GREEN, 3)
            in_queue = 0
            if r.boxes is not None and len(r.boxes):
                xyxy = r.boxes.xyxy.detach().cpu().numpy()
                ids = r.boxes.id
                ids = ids.detach().cpu().numpy().astype(int) if ids is not None else None
                full = crop.to_frame(xyxy, scale)
                feet = np.column_stack([(full[:, 0] + full[:, 2]) / 2.0, full[:, 3]])
                inside = points_inside(zone.poly, feet)
                for k, box in enumerate(full):
                    x1, y1, x2, y2 = [int(v) for v in box]
                    tid = int(ids[k]) if ids is not None else None
                    ins = bool(inside[k])
                    if ins:
                        in_queue += 1
                        if tid is not None:
                            seen_ids.add(tid)
                    colour = GREEN if ins else AMBER
                    # circle around the person's head/shoulders + the box
                    cx = (x1 + x2) // 2
                    rad = max(12, (x2 - x1) // 2 + 6)
                    cv2.circle(vis, (cx, y1 + (y2 - y1) // 3), rad, colour, 3)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), colour, 2)
                    label = f"#{tid}" if tid is not None else "#?"
                    ty = max(18, y1 - 8)
                    cv2.rectangle(vis, (x1, ty - 16), (x1 + 8 * len(label) + 8, ty + 4), BLACK, -1)
                    cv2.putText(vis, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
            n_in_max = max(n_in_max, in_queue)

            if ow != reader.width:
                vis = cv2.resize(vis, (ow, oh), interpolation=cv2.INTER_AREA)
            cv2.putText(vis, f"{cam}  in queue: {in_queue}   total detected: {len(seen_ids)}",
                        (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, BLACK, 5, cv2.LINE_AA)
            cv2.putText(vis, f"{cam}  in queue: {in_queue}   total detected: {len(seen_ids)}",
                        (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, GREEN, 2, cv2.LINE_AA)
            cv2.putText(vis, f"t={t:6.1f}s", (24, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
            writer.write(vis)
            n_frames += 1

        writer.release()
        summary["cameras"][cam] = {
            "clip": clip.name,
            "video": str(out_path),
            "frames": n_frames,
            "unique_ids": len(seen_ids),
            "max_in_queue": n_in_max,
            "seconds": round(time.time() - t0, 1),
        }
        print(f"{cam}: {n_frames} frames, {len(seen_ids)} unique ids, "
              f"peak in queue {n_in_max}, {time.time() - t0:.0f}s -> {out_path.name}")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    # save the weights next to the videos so the exact model travels with them
    wpath = Path(args.weights)
    if wpath.exists():
        shutil.copy2(wpath, out_dir / wpath.name)
    print("wrote", out_dir / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
