"""Floor-plane homography: image pixels -> one shared metric floor plan (§5.5).

Everything about cross-camera de-duplication rests on this: two cameras agree
that they are looking at the same person only if the person's *feet* land at the
same metric coordinates after projection.

Deliberately plain DLT with Hartley normalisation — no OpenCV. That keeps the
module testable on a machine without cv2, and the error metric it reports
(reprojection RMS in pixels) is the acceptance gate the plan asks for: < 8 px
over the control-point set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _normalise(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation: centre on the centroid, scale to mean distance sqrt(2)."""
    c = pts.mean(axis=0)
    shifted = pts - c
    d = np.sqrt((shifted ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / d if d > 0 else 1.0
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    return (T @ pts_h.T).T[:, :2], T


def estimate_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares DLT. src, dst: (N, 2) with N >= 4."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("src and dst must both be (N, 2)")
    n = len(src)
    if n < 4:
        raise ValueError(f"need at least 4 point pairs, got {n}")

    sn, Ts = _normalise(src)
    dn, Td = _normalise(dst)

    A = np.zeros((2 * n, 9))
    for i in range(n):
        x, y = sn[i]
        u, v = dn[i]
        A[2 * i] = [-x, -y, -1, 0, 0, 0, u * x, u * y, u]
        A[2 * i + 1] = [0, 0, 0, -x, -y, -1, v * x, v * y, v]

    _, _, vt = np.linalg.svd(A)
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Project (N, 2) points; returns (N, 2) or a single (2,) point."""
    pts = np.asarray(pts, dtype=float)
    single = pts.ndim == 1
    P = np.atleast_2d(pts)
    Ph = np.hstack([P, np.ones((len(P), 1))])
    out = (H @ Ph.T).T
    w = out[:, 2:3]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("point projects to infinity (behind the horizon?)")
    res = out[:, :2] / w
    return res[0] if single else res


def reprojection_error(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> dict:
    """RMS / max / per-point error of H(src) against the control points."""
    projected = apply_homography(H, src)
    err = np.linalg.norm(projected - np.asarray(dst, dtype=float), axis=1)
    return {
        "rms_px": float(np.sqrt((err ** 2).mean())),
        "max_px": float(err.max()),
        "per_point": [float(e) for e in err],
        "n": int(len(err)),
    }


@dataclass
class Calibration:
    """A camera's registration to the shared floor plan."""

    camera: str
    H: np.ndarray
    control_image: np.ndarray
    control_floor: np.ndarray
    error: dict

    @property
    def accepted(self) -> bool:
        return self.error["rms_px"] < 8.0

    def to_floor(self, pts: np.ndarray) -> np.ndarray:
        return apply_homography(self.H, pts)

    def to_dict(self) -> dict:
        return {
            "camera": self.camera,
            "H": self.H.tolist(),
            "error": self.error,
            "accepted": self.accepted,
        }


def calibrate(
    camera: str, image_pts, floor_pts, *, max_rms_px: float = 8.0
) -> Calibration:
    """Fit and check a calibration; raises if the gate is not met."""
    img = np.asarray(image_pts, dtype=float)
    flo = np.asarray(floor_pts, dtype=float)
    H = estimate_homography(img, flo)
    err = reprojection_error(H, img, flo)
    cal = Calibration(camera=camera, H=H, control_image=img, control_floor=flo, error=err)
    if err["rms_px"] > max_rms_px:
        raise ValueError(
            f"{camera}: reprojection RMS {err['rms_px']:.1f} px exceeds {max_rms_px} px "
            "— add or correct control points rather than accepting this fit"
        )
    return cal


def foot_points(boxes: np.ndarray) -> np.ndarray:
    """Bottom-centre of each (x1, y1, x2, y2) box — the point that touches the floor."""
    b = np.asarray(boxes, dtype=float)
    return np.column_stack([(b[:, 0] + b[:, 2]) / 2.0, b[:, 3]])
