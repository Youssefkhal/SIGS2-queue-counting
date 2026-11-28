"""Automatic floor homography between two fixed cameras (SIFT + RANSAC).

Instead of clicking the same physical point in two views, match the floor
texture (tile grout lines, decals) with SIFT, then let RANSAC keep only the
matches consistent with ONE plane — which is the floor, since people and bins
sit off it at different depths and cannot fit a single homography.

Usage:
    python tools/auto_calib.py --a ch9 --b ch10 --time 0300 --out out/auto_ch9_ch10.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(cam: str, t: str) -> np.ndarray:
    p = ROOT / "out" / "frames" / f"{cam}_{t}.png"
    if not p.exists():
        raise SystemExit(f"missing frame {p}")
    return cv2.imread(str(p))


def roi_mask(shape, roi):
    """roi = (x0, y0, x1, y1) in pixels; everything outside is ignored."""
    m = np.zeros(shape[:2], np.uint8)
    if roi:
        x0, y0, x1, y1 = [int(v) for v in roi]
        m[y0:y1, x0:x1] = 255
    else:
        m[:] = 255
    return m


def poly_mask(shape, poly):
    m = np.zeros(shape[:2], np.uint8)
    if poly:
        cv2.fillPoly(m, [np.asarray(poly, np.int32)], 255)
    else:
        m[:] = 255
    return m


def match(img_a: np.ndarray, img_b: np.ndarray, *, keep: int = 4000, roi_a=None, roi_b=None,
          poly_a=None, poly_b=None):
    sift = cv2.SIFT_create(nfeatures=keep)
    ma = poly_mask(img_a.shape, poly_a) if poly_a else roi_mask(img_a.shape, roi_a)
    mb = poly_mask(img_b.shape, poly_b) if poly_b else roi_mask(img_b.shape, roi_b)
    ka, da = sift.detectAndCompute(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY), ma)
    kb, db = sift.detectAndCompute(cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY), mb)
    if da is None or db is None:
        return np.empty((0, 2)), np.empty((0, 2)), [], []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw = bf.knnMatch(db, da, k=2)  # B -> A
    good = [m for m, n in (p for p in raw if len(p) == 2) if m.distance < 0.75 * n.distance]
    pts_b = np.float32([kb[m.queryIdx].pt for m in good])
    pts_a = np.float32([ka[m.trainIdx].pt for m in good])
    return pts_a, pts_b, good, (ka, kb)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", default="ch9")
    ap.add_argument("--b", default="ch10")
    ap.add_argument("--time", default="0300")
    ap.add_argument("--out", default=None, help="pair JSON for tools/fit_pairs.py")
    ap.add_argument("--vis", default=None, help="write a match visualization PNG")
    ap.add_argument("--ransac", type=float, default=4.0)
    ap.add_argument("--keep", type=int, default=4000)
    ap.add_argument("--roi-a", default=None, help="x0,y0,x1,y1 floor region in A")
    ap.add_argument("--roi-b", default=None, help="x0,y0,x1,y1 floor region in B")
    ap.add_argument("--rois", default=None, help="calib/rois.json: use each camera's polygon as mask")
    ap.add_argument("--warp", default=None, help="write B warped into A's frame (blend)")
    args = ap.parse_args(argv)

    roi_a = [float(v) for v in args.roi_a.split(",")] if args.roi_a else None
    roi_b = [float(v) for v in args.roi_b.split(",")] if args.roi_b else None
    poly_a = poly_b = None
    if args.rois:
        rois = json.loads((ROOT / args.rois).read_text(encoding="utf-8"))["rois"]
        poly_a = rois[args.a]["polygon"]
        poly_b = rois[args.b]["polygon"]
        print(f"using polygons: {args.a} {len(poly_a)} pts, {args.b} {len(poly_b)} pts")
    ia, ib = load(args.a, args.time), load(args.b, args.time)
    pts_a, pts_b, good, (ka, kb) = match(ia, ib, keep=args.keep, roi_a=roi_a, roi_b=roi_b,
                                         poly_a=poly_a, poly_b=poly_b)
    print(f"{args.a} <-> {args.b}: {len(good)} ratio-test matches")

    A = pts_a.reshape(-1, 1, 2)
    B = pts_b.reshape(-1, 1, 2)
    H, mask = cv2.findHomography(B, A, cv2.RANSAC, args.ransac)
    if H is None or mask is None:
        print("no homography found")
        return 1
    mask = mask.ravel().astype(bool)
    n_in = int(mask.sum())
    print(f"inliers: {n_in}/{len(good)}")
    if n_in < 8:
        print("too few inliers — the two views may not share enough floor")
        return 1

    pa = cv2.perspectiveTransform(B[mask].astype(np.float64), H).reshape(-1, 2)
    err = np.linalg.norm(pa - A[mask].reshape(-1, 2), axis=1)
    rms, mx = float(np.sqrt((err ** 2).mean())), float(err.max())
    print(f"reprojection: RMS {rms:.2f} px, max {mx:.1f} px")
    print("gate (<8 px):", "PASS" if rms < 8 else "FAIL")

    pairs = [[list(map(float, a)), list(map(float, b))] for a, b in zip(A[mask].reshape(-1, 2), B[mask].reshape(-1, 2))]
    if args.out:
        dest = ROOT / args.out
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps({"left": args.a, "right": args.b, "time": args.time, "pairs": pairs, "auto": True}, indent=1))
        print(f"wrote {dest} ({len(pairs)} pairs)")

    if args.vis:
        vis = cv2.drawMatches(ib, kb, ia, ka, [good[i] for i in np.where(mask)[0]], None,
                              matchColor=(0, 255, 0), singlePointColor=(0, 0, 255), flags=2)
        vis = cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2))
        p = ROOT / args.vis
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), vis)
        print(f"wrote {p}")

    if args.warp:
        # blend B warped into A: if the floor is right, the tiles line up
        warped = cv2.warpPerspective(ib, H, (ia.shape[1], ia.shape[0]))
        blend = cv2.addWeighted(ia, 0.5, warped, 0.5, 0)
        p = ROOT / args.warp
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), blend)
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
