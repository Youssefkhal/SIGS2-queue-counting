"""Turn clicked control-point pairs into calib/homographies.json.

A pair file is what tools/calib_pairs.html exports:
    {"left": "ch9", "right": "ch10", "time": "0300",
     "pairs": [[[x_left,y_left],[x_right,y_right]], ...]}

Each pair means: the same physical floor point, seen in both cameras. The
fitted homography maps the RIGHT camera's image pixels onto the LEFT camera's
image pixels (restricted to the floor plane). Chaining pairs back to a
reference camera puts every camera in one common frame.

Usage:
    python tools/fit_pairs.py --ref ch9 --out calib/homographies.json \
        out/calib_pairs_ch9_ch10.json out/calib_pairs_ch10_ch11.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.geom.homography import estimate_homography, reprojection_error

ROOT = Path(__file__).resolve().parents[1]


def load_pair_files(paths: list[Path]) -> dict[str, dict]:
    """camera -> {parent, H (parent frame), rms_px, n_points}."""
    edges: dict[str, dict] = {}
    for p in paths:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        left, right = doc["left"], doc["right"]
        pairs = np.asarray(doc["pairs"], dtype=float)
        if len(pairs) < 4:
            raise SystemExit(f"{p}: only {len(pairs)} pairs, need >= 4")
        src = pairs[:, 1, :]  # right camera pixels
        dst = pairs[:, 0, :]  # left camera pixels (parent)
        H = estimate_homography(src, dst)
        err = reprojection_error(H, src, dst)
        print(
            f"{left} <- {right}: {len(pairs)} points, RMS {err['rms_px']:.2f} px, "
            f"max {err['max_px']:.2f} px"
            + ("  ** FAILS the 8 px gate **" if err["rms_px"] >= 8.0 else "")
        )
        edges[right] = {
            "parent": left,
            "H": H,
            "rms_px": float(err["rms_px"]),
            "max_px": float(err["max_px"]),
            "n_points": int(len(pairs)),
            "time": doc.get("time"),
        }
    return edges


def identity() -> np.ndarray:
    return np.eye(3)


def chain_to_ref(cam: str, ref: str, edges: dict[str, dict]) -> tuple[np.ndarray, list[str]]:
    """Compose H(cam -> ref) by walking parents; returns (H, path)."""
    if cam == ref:
        return identity(), [ref]
    H = identity()
    path = [cam]
    cur = cam
    seen = set()
    while cur != ref:
        if cur in seen:
            raise SystemExit(f"cycle while chaining {cam} -> {ref}")
        seen.add(cur)
        if cur not in edges:
            raise SystemExit(
                f"no pair file registers {cur}; need a chain {cam} -> ... -> {ref}"
            )
        e = edges[cur]
        # e["H"] maps cur -> parent; multiply on the right of what we have
        H = H @ e["H"]
        cur = e["parent"]
        path.append(cur)
    return H, path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", default="ch9")
    ap.add_argument("--out", default="calib/homographies.json")
    ap.add_argument("--cams", nargs="+", default=None, help="cameras to emit (default: all seen)")
    ap.add_argument("files", nargs="+")
    args = ap.parse_args(argv)

    paths = [Path(f) if Path(f).is_absolute() else ROOT / f for f in args.files]
    edges = load_pair_files([Path(p) for p in paths])

    cams = args.cams or sorted({args.ref, *edges.keys()})
    out: dict[str, dict] = {}
    for cam in cams:
        H, path = chain_to_ref(cam, args.ref, edges)
        e = edges.get(cam)
        out[cam] = {
            "camera": cam,
            "H": H.tolist(),
            "path": path,
            "direct_rms_px": (e["rms_px"] if e else 0.0),
            "n_points": (e["n_points"] if e else 0),
            "accepted": bool(e is None or e["rms_px"] < 8.0),
        }
        kind = "identity" if cam == args.ref else f"{e['n_points']} pts, {e['rms_px']:.2f} px"
        print(f"{cam:5s} -> {args.ref}: {kind}  path {' <- '.join(path)}")

    doc = {
        "frame": f"{args.ref} image pixels (floor plane)",
        "method": "pairwise DLT, chained to reference camera",
        "reference": args.ref,
        "cameras": out,
    }
    dest = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
