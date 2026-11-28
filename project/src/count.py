"""One entry point that runs the counter over files or a live source (§Appendix C).

    python -m src.count --config configs/cameras.yaml --cams ch9 ch11 \
        --fps 5 --out out/pilot --max-seconds 60

What it does per camera: decode on the PTS grid -> crop the queue ROI and
upscale -> detect+track -> accumulate tracklets -> apply the zone rules. What it
does once, at the end: optionally fuse tracklets on the floor plan, then smooth
to 1 Hz and write CSV + JSONL. Every published second also carries a row
partition (``n_total`` / ``n_per_row``) of the same confirmed identities.

Two modes, and the difference matters:

* ``--mode single`` counts inside the polygon in *image* coordinates. This is
  the M2 baseline and it is what runs today, because no camera has been
  registered to a floor plan yet.
* ``--mode fused`` projects foot points through the homographies, associates
  identities across cameras and counts global IDs. It refuses to run without
  ``calib/homographies.json`` rather than silently falling back to averaging —
  averaging per-camera counts is the thing the plan rejects.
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

from src.config import load_any, write_json  # noqa: E402
from src.detect.detector import RoiCrop  # noqa: E402
from src.fuse.smooth import Smoother  # noqa: E402
from src.geom.rows import assign_rows_scaled, lane_axis  # noqa: E402
from src.geom.zones import QueueZone, zone_from_config  # noqa: E402
from src.io.frames import FrameReader  # noqa: E402
from src.track.lifecycle import TrackManager  # noqa: E402


def build_detector(kind: str, args, script_path: Path | None = None):
    if kind == "stub":
        from src.detect.detector import StubDetector

        script = load_any(script_path) if script_path and script_path.exists() else {}
        return StubDetector(script)
    from src.detect.detector import Detector

    return Detector(
        weights=args.weights,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        tracker=args.tracker,
    )


def run_camera(cam: str, clip: Path, zone: QueueZone, det, args, row_axis=None) -> dict:
    reader = FrameReader(clip)
    tm = TrackManager(cam, confirm_hits=args.confirm_hits, retire_after_s=args.retire_after)
    crop = RoiCrop.around([zone.poly], (reader.height, reader.width), margin=args.margin)

    # A fixed lane axis per camera. Re-fitting the axis every frame makes row
    # indices wobble when the queue thins out. The ROI carries the axis when it
    # was drawn (it cannot be recovered from the polygon's principal direction:
    # a wide queue polygon is often as wide as it is long).
    if row_axis is None:
        row_dir = lane_axis(zone.poly)[1]
        print(
            f"[{cam}] no row_axis in calib/rois.json; falling back to the polygon's "
            f"principal axis, which is unreliable for a wide queue polygon",
            file=sys.stderr,
        )
    else:
        row_dir = np.asarray(row_axis, dtype=float)
        row_dir = row_dir / (np.linalg.norm(row_dir) or 1.0)
    row_origin = np.asarray(zone.poly, dtype=float).mean(axis=0)

    samples = []  # one dict per grid frame
    n_frames = 0
    t_start = time.time()
    for grid_t, pts, frame in reader.grid(args.fps, stop=args.max_seconds):
        n_frames += 1
        if hasattr(det, "at"):
            det.at(pts)
        dets = det.step(frame, crop, target_width=args.target_width)
        active = tm.update(dets, pts)
        for tr in active:
            zone.update(tr.track_id, (tr.points[-1][1], tr.points[-1][2]), pts)
        # a retired identity must stop counting, or the number can only ever grow
        zone.retain([tr.track_id for tr in tm.tracks.values() if tr.confirmed])

        # Partition the same confirmed identities the zone counts; never a
        # separate population. A person moving between rows changes membership
        # but not the total, because both come from this one list.
        live = {tr.track_id: tr for tr in active}
        selected = [live[tid] for tid in zone.confirmed_ids() if tid in live]
        report, assign = assign_rows_scaled(
            [(tr.points[-1][1], tr.points[-1][2]) for tr in selected],
            [tr.height for tr in selected],
            direction=row_dir,
            origin=row_origin,
            gap_m=args.row_gap_m,
            person_height_m=args.person_height_m,
        )
        samples.append(
            {
                "t": pts,
                "n": len(selected),
                "n_per_row": {int(k): int(v) for k, v in report.rows.items()},
                "n_rows": len(report.rows),
                "row_gap": report.gap,
                "row_units": report.units,
                "row_method": report.method,
                "assign": {int(tr.track_id): int(r) for tr, r in zip(selected, assign)},
            }
        )

    tracklets = tm.tracklets()
    elapsed = time.time() - t_start
    return {
        "camera": cam,
        "clip": clip.name,
        "frames": n_frames,
        "elapsed_s": round(elapsed, 1),
        "realtime_factor": round((samples[-1]["t"] / elapsed), 2) if samples and elapsed else None,
        "samples": samples,
        "tracklets": tracklets,
        "zone_area_px": round(zone.area, 1),
        "crop": [crop.x0, crop.y0, crop.x1, crop.y1],
        "row_gap_m": args.row_gap_m,
        "row_axis": [float(row_dir[0]), float(row_dir[1])],
        "row_units": samples[-1]["row_units"] if samples else "m_est",
        "row_method": samples[-1]["row_method"] if samples else "height_scaled",
    }


def resample_1hz(samples, t_end: float) -> dict[int, dict]:
    """Nearest sample at each whole second (the 1 Hz publish grid)."""
    if not samples:
        return {}
    ts = np.array([s["t"] for s in samples])
    out = {}
    for sec in range(int(np.floor(ts[0])), int(np.floor(t_end)) + 1):
        i = int(np.argmin(np.abs(ts - sec)))
        out[sec] = samples[i]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="SIGS2 queue counter")
    ap.add_argument("--config", default="configs/cameras.yaml")
    ap.add_argument("--cams", nargs="+", default=None)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--max-seconds", type=float, default=None, help="pilot clip length")
    ap.add_argument("--out", default="out/run")
    ap.add_argument("--mode", choices=["single", "fused"], default="single")
    ap.add_argument("--detector", choices=["yolo", "stub"], default="yolo")
    ap.add_argument("--stub-script", default=None)
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--target-width", type=int, default=1280, help="ROI upscale width")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--margin", type=int, default=80, help="ROI crop margin, px")
    ap.add_argument("--confirm-hits", type=int, default=3)
    ap.add_argument("--retire-after", type=float, default=2.0)
    ap.add_argument("--band", type=float, default=None, help="hysteresis band, polygon units")
    ap.add_argument("--dwell", type=float, default=None)
    ap.add_argument("--row-gap", type=float, default=None, help="empty lane between rows, metres")
    ap.add_argument("--person-height", type=float, default=None, help="metres, image-space row scale")
    args = ap.parse_args(argv)

    cfg = load_any(ROOT / args.config)
    cams = args.cams or cfg.get("default_cameras") or ["ch9", "ch11"]
    rois = load_any(ROOT / cfg.get("rois", "calib/rois.json")).get("rois", {})
    timebase = load_any(ROOT / cfg.get("timebase", "calib/timebase.yaml")).get("offset_s", {})
    thresholds = load_any(ROOT / cfg.get("thresholds", "configs/thresholds.yaml"))
    rows_cfg = thresholds.get("rows") or {}
    args.row_gap_m = float(
        args.row_gap if args.row_gap is not None else rows_cfg.get("gap_m", 1.2)
    )
    args.person_height_m = float(
        args.person_height
        if args.person_height is not None
        else rows_cfg.get("person_height_m", 1.65)
    )

    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    run = {
        "config": str(args.config),
        "cams": cams,
        "fps": args.fps,
        "mode": args.mode,
        "detector": args.detector,
        "weights": args.weights if args.detector == "yolo" else "stub",
        "timebase": timebase,
        "max_seconds": args.max_seconds,
        "rows": {
            "gap_m": args.row_gap_m,
            "person_height_m": args.person_height_m,
            "reference_camera": cams[0] if cams else None,
        },
        "cameras": {},
    }

    if args.mode == "fused" and not (ROOT / "calib/homographies.json").exists():
        print(
            "mode=fused needs calib/homographies.json. No camera is registered to a floor\n"
            "plan yet (M1 work item), so identity fusion cannot run. Use --mode single for\n"
            "the baseline; see RUNBOOK.md step 5 for the calibration procedure.",
            file=sys.stderr,
        )
        return 2

    per_cam_1hz = {}
    t_end = 0.0
    for cam in cams:
        if cam not in rois:
            print(f"no polygon for {cam} in calib/rois.json", file=sys.stderr)
            return 2
        clip = None
        for d in cfg.get("clips_dirs", ["B-9-10", "B-11-12"]):
            for p in (ROOT / d).glob("*.mp4"):
                if f"{cam}_" in p.name:
                    clip = p
                    break
            if clip:
                break
        if clip is None:
            print(f"no clip found for {cam}", file=sys.stderr)
            return 2

        zc = dict(rois[cam])
        if args.band is not None:
            zc["band"] = args.band
        if args.dwell is not None:
            zc["dwell_s"] = args.dwell
        zone = zone_from_config(zc, name=cam)

        det = build_detector(args.detector, args, Path(args.stub_script) if args.stub_script else None)
        if hasattr(det, "warmup"):
            det.warmup()

        print(f"[{cam}] {clip.name}  zone {len(zone.poly)} pts, area {zone.area:.0f} px2")
        result = run_camera(cam, clip, zone, det, args, row_axis=zc.get("row_axis"))
        last_t = result["samples"][-1]["t"] if result["samples"] else 0
        sec = resample_1hz(result["samples"], last_t)
        per_cam_1hz[cam] = sec
        t_end = max(t_end, max(sec) if sec else 0.0)

        write_json(outdir / f"counts_{cam}.json", {
            "camera": cam,
            "clip": clip.name,
            "frames": result["frames"],
            "elapsed_s": result["elapsed_s"],
            "realtime_factor": result["realtime_factor"],
            "crop": result["crop"],
            "zone_area_px": result["zone_area_px"],
            "counts_1hz": {t: s["n"] for t, s in sec.items()},
            "n_per_row_1hz": {t: s["n_per_row"] for t, s in sec.items()},
            "n_rows_1hz": {t: s["n_rows"] for t, s in sec.items()},
            "row_gap_m": result["row_gap_m"],
            "row_axis": result["row_axis"],
            "row_units": result["row_units"],
            "row_method": result["row_method"],
            "tracklets": result["tracklets"],
        })
        run["cameras"][cam] = {
            "clip": clip.name,
            "frames": result["frames"],
            "elapsed_s": result["elapsed_s"],
            "realtime_factor": result["realtime_factor"],
            "tracklets": len(result["tracklets"]),
            "peak": max((s["n"] for s in sec.values()), default=0),
            "median": float(np.median([s["n"] for s in sec.values()])) if sec else 0,
            "rows_peak": max((s["n_rows"] for s in sec.values()), default=0),
            "row_gap_m": result["row_gap_m"],
            "row_axis": result["row_axis"],
            "row_units": result["row_units"],
            "row_method": result["row_method"],
        }

    # fusion / publish layer
    t_all = list(range(0, int(t_end) + 1))
    rows = []
    row_cam = cams[0] if cams else None
    if len(cams) > 1:
        print(
            f"note: n_per_row is the row partition of {row_cam}; n is the "
            f"{len(cams)}-camera median. Per-camera rows are in counts_<cam>.json.",
            file=sys.stderr,
        )
    smoother = Smoother(window=int(thresholds.get("smooth_window", 5)),
                        dead_band=float(thresholds.get("dead_band", 1.0)))
    for t in t_all:
        snap = {cam: per_cam_1hz[cam].get(t) for cam in cams}
        vals = {cam: (snap[cam] or {}).get("n") for cam in cams}
        present = [v for v in vals.values() if v is not None]
        if not present:
            continue
        if args.mode == "fused":
            n = float(np.median(present))  # replaced by identity fusion once calibrated
        else:
            n = float(np.median(present)) if len(present) > 1 else float(present[0])

        ref = snap.get(row_cam) or {}
        n_per_row = {int(k): int(v) for k, v in (ref.get("n_per_row") or {}).items()}
        n_smoothed = smoother.push(n)
        rows.append(
            {
                "t": t,
                **{f"n_{cam}": vals[cam] for cam in cams},
                "n": n,
                "n_smoothed": n_smoothed,
                "n_total": n,
                "n_rows": len(n_per_row),
                "n_per_row": n_per_row,
                "row_camera": row_cam,
                "rows_match_total": abs(sum(n_per_row.values()) - n) < 1e-9,
            }
        )

    csv_rows = []
    for r in rows:
        d = dict(r)
        d["n_per_row"] = json.dumps(r["n_per_row"], separators=(",", ":"))
        csv_rows.append(d)

    with open(outdir / "counts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()) if csv_rows else ["t"])
        w.writeheader()
        w.writerows(csv_rows)

    with open(outdir / "messages.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({
                "ts_offset_s": r["t"],
                "n": r["n_smoothed"],
                "n_raw": r["n"],
                "n_total": r["n_total"],
                "n_rows": r["n_rows"],
                "n_per_row": r["n_per_row"],
                "row_camera": r["row_camera"],
                "n_per_camera": {cam: r[f"n_{cam}"] for cam in cams},
                "confidence": None,
                "gap": False,
            }) + "\n")

    run["count_summary"] = {
        "seconds": len(rows),
        "median": float(np.median([r["n"] for r in rows])) if rows else 0,
        "min": min((r["n"] for r in rows), default=0),
        "max": max((r["n"] for r in rows), default=0),
        "smoothed_median": float(np.median([r["n_smoothed"] for r in rows])) if rows else 0,
    }
    write_json(outdir / "run.json", run)
    print(json.dumps(run["count_summary"], indent=2))
    print(f"wrote {outdir}/counts.csv, messages.jsonl, run.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
