"""Detect the queue ribbons (the blue belts between posts) as lines, not blobs.

This is the "detected barrier" layer the client asked for, done without a
trained class, because COCO YOLO has no `barrier`/`ribbon`/`stanchion` class.
The ribbon is a saturated cyan band a few pixels thick; colour finds it well
(â‰ˆ3 % of the frame) but also fires on signage, glass reflections and the OSD
clock. The geometry does the rest:

1. colour mask, then a horizontal dilation so a belt broken by a walking person
   reconnects into one component;
2. connected components, each reduced by PCA to a line: centroid + direction;
3. keep candidates that are long and thin, drop the rest (signs, clocks);
4. merge near-collinear fragments into one ribbon;
5. return ribbons sorted along a common normal, so "which lane" is an index.

A trained `ribbon` class would replace steps 1â€“4 later; the interface is the
same, which is why the lane code does not care where the lines came from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class Ribbon:
    """A detected belt, as a line segment."""

    p0: np.ndarray  # a point on the line, (x, y)
    p1: np.ndarray  # furthest end of the supporting pixels
    support: int  # number of mask pixels behind it
    length: float

    @property
    def direction(self) -> np.ndarray:
        d = self.p1 - self.p0
        n = np.linalg.norm(d)
        return d / n if n else np.array([1.0, 0.0])

    @property
    def normal(self) -> np.ndarray:
        d = self.direction
        return np.array([-d[1], d[0]])

    def signed_distance(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        return (pts - self.p0) @ self.normal

    def midpoint(self) -> np.ndarray:
        return (self.p0 + self.p1) / 2.0


def _rgb(frame: np.ndarray) -> tuple:
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("expected an HxWx3 frame")
    f = frame[..., :3].astype(np.int16)
    return f[..., 0], f[..., 1], f[..., 2]


def ribbon_mask(frame: np.ndarray, *, min_saturation: int = 55) -> np.ndarray:
    """Boolean mask of cyan/blue belt pixels.

    Tuned against ch9 at t=300: the belts read as (r<120, g 90-180, b 140-210),
    mid-saturation. Painted signs are brighter and less saturated; the floor is
    grey; dark barriers are all channels low.
    """
    r, g, b = _rgb(frame)
    blue = (b > 90) & (b > r + 30) & (g > r + 5) & (g < b + 30)
    cyan = (g > 95) & (b > 110) & (g - r > 30) & (b - r > 40)
    saturated = (b > 110) & (b - r > 60) & (b - g > 20)
    bright = b + g + r > 150  # drop the near-black barrier bodies
    return (blue | cyan | saturated) & bright


def _dilate(mask: np.ndarray, kx: int = 15, ky: int = 3) -> np.ndarray:
    """Box dilation with numpy only (no cv2/scipy)."""
    out = mask.copy()
    if kx > 1:
        acc = out.copy()
        half = kx // 2
        for shift in range(1, half + 1):
            acc[:, shift:] |= out[:, :-shift]
            acc[:, :-shift] |= out[:, shift:]
        out = acc
    if ky > 1:
        acc = out.copy()
        half = ky // 2
        for shift in range(1, half + 1):
            acc[shift:, :] |= out[:-shift, :]
            acc[:-shift, :] |= out[shift:, :]
        out = acc
    return out


def _components(mask: np.ndarray, min_pixels: int = 120) -> list[list[tuple[int, int]]]:
    """Connected components by run-length flood fill (4-connected)."""
    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    comps: list[list[tuple[int, int]]] = []
    for y in range(h):
        row = mask[y]
        if not row.any():
            continue
        xs = np.nonzero(row & ~seen[y])[0]
        for x0 in xs:
            if seen[y, x0]:
                continue
            stack = [(y, x0)]
            seen[y, x0] = True
            pts = []
            while stack:
                cy, cx = stack.pop()
                pts.append((cy, cx))
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(pts) >= min_pixels:
                comps.append(pts)
    return comps


def _fit_line(points: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA fit: returns (centroid, direction, all_points_xy)."""
    xy = np.asarray([(x, y) for y, x in points], dtype=float)
    c = xy.mean(axis=0)
    centred = xy - c
    cov = np.cov(centred.T) if len(xy) > 2 else np.eye(2)
    vals, vecs = np.linalg.eigh(cov)
    d = vecs[:, int(np.argmax(vals))]
    return c, d, xy


def hough_lines(
    mask: np.ndarray,
    *,
    theta_step: int = 1,
    rho_step: int = 2,
    min_votes: int = 45,
    max_lines: int = 20,
) -> list[tuple[int, int, int]]:
    """Accumulator-based Hough transform. Returns peaks as (theta, rho, votes).

    Belts are long straight runs of a few hundred pixels, broken every time
    someone walks past. Connected components cannot survive those breaks (a
    blob of belt + bin + sign merges), but a Hough vote accrues across breaks,
    which is exactly the robustness this needs.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    # subsample: 1/2 of the pixels still gives tens of thousands of votes
    if len(xs) > 30000:
        idx = np.linspace(0, len(xs) - 1, 30000).astype(int)
        xs, ys = xs[idx], ys[idx]

    thetas = np.arange(0, 180, theta_step)
    cos_t = np.cos(np.radians(thetas))
    sin_t = np.sin(np.radians(thetas))
    diag = int(np.hypot(mask.shape[0], mask.shape[1]))
    n_rho = int(2 * diag / rho_step) + 1

    acc = np.zeros((len(thetas), n_rho), dtype=np.int32)
    for i in range(len(thetas)):
        rho = xs * cos_t[i] + ys * sin_t[i]
        bins = ((rho + diag) / rho_step).astype(np.int32)
        np.add.at(acc[i], bins, 1)

    peaks: list[tuple[int, int, int]] = []
    work = acc.copy()
    for _ in range(max_lines):
        idx = int(np.argmax(work))
        ti, ri = np.unravel_index(idx, work.shape)
        votes = int(work[ti, ri])
        if votes < min_votes:
            break
        peaks.append((int(thetas[ti]), int(ri * rho_step - diag), votes))
        t0, t1 = max(0, ti - 4), min(len(thetas), ti + 5)
        r0, r1 = max(0, ri - 6), min(n_rho, ri + 7)
        work[t0:t1, r0:r1] = 0
    return peaks


def _line_support(mask: np.ndarray, theta_deg: int, rho: float, *, tol: int = 3) -> float:
    """Fraction of the in-frame line that lands on mask pixels."""
    h, w = mask.shape
    t = np.radians(theta_deg)
    n = np.array([np.cos(t), np.sin(t)])
    d = np.array([-np.sin(t), np.cos(t)])
    p0 = n * rho
    # parameter range where the line is inside the image
    ts = np.linspace(-2000, 2000, 400)
    pts = p0[None, :] + ts[:, None] * d[None, :]
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    if inside.sum() < 50:
        return 0.0
    pts = pts[inside]
    xi = pts[:, 0].astype(int)
    yi = pts[:, 1].astype(int)
    hit = np.zeros(len(xi), dtype=bool)
    for dy in range(-tol, tol + 1):
        for dx in range(-tol, tol + 1):
            yy = np.clip(yi + dy, 0, h - 1)
            xx = np.clip(xi + dx, 0, w - 1)
            hit |= mask[yy, xx]
    return float(hit.mean())


def detect_ribbons(
    frame: np.ndarray,
    *,
    roi: tuple[int, int, int, int] | None = None,
    min_support: float = 0.22,
    min_votes: int = 45,
    max_lines: int = 10,
    angle_tol_deg: float = 25.0,
) -> list[Ribbon]:
    """Detect ribbon belts as lines, sorted along their common normal.

    A line is kept when a good fraction of its visible length sits on ribbon
    pixels â€” that rejects the OSD clock, painted signs and reflections, which
    cast votes but are not long straight belts.
    """
    mask = ribbon_mask(frame)
    if roi is not None:
        x0, y0, x1, y1 = roi
        keep = np.zeros_like(mask)
        keep[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        mask = keep

    peaks = hough_lines(mask, min_votes=min_votes, max_lines=max_lines * 2)
    ribbons: list[Ribbon] = []
    for theta, rho, votes in peaks:
        support = _line_support(mask, theta, rho)
        if support < min_support:
            continue
        t = np.radians(theta)
        n = np.array([np.cos(t), np.sin(t)])
        d = np.array([-np.sin(t), np.cos(t)])
        p0 = n * rho
        # clip the infinite line to the frame for drawing
        seg = _clip_to_frame(p0, d, mask.shape)
        if seg is None:
            continue
        a, b = seg
        ribbons.append(
            Ribbon(p0=a, p1=b, support=int(support * 1000), length=float(np.linalg.norm(b - a)))
        )

    ribbons.sort(key=lambda r: r.length, reverse=True)
    ribbons = _merge_parallel(ribbons, angle_deg=angle_tol_deg, dist_px=25.0)
    return order_ribbons(ribbons[:max_lines])


def _clip_to_frame(p0, d, shape):
    h, w = shape
    lo, hi = -1e6, 1e6
    for axis, bound in ((0, w), (1, h)):
        if abs(d[axis]) < 1e-9:
            if not (0 <= p0[axis] <= bound):
                return None
            continue
        t1 = (0 - p0[axis]) / d[axis]
        t2 = (bound - p0[axis]) / d[axis]
        lo = max(lo, min(t1, t2))
        hi = min(hi, max(t1, t2))
    if hi <= lo:
        return None
    return p0 + d * lo, p0 + d * hi


def _merge_parallel(ribbons: list[Ribbon], *, angle_deg: float, dist_px: float) -> list[Ribbon]:
    keep: list[Ribbon] = []
    for r in ribbons:
        if any(
            np.degrees(np.arccos(np.clip(abs(float(r.direction @ k.direction)), -1, 1))) < angle_deg
            and abs(float(k.signed_distance(r.midpoint())[0])) < dist_px
            for k in keep
        ):
            continue
        keep.append(r)
    return keep


def order_ribbons(ribbons: Iterable[Ribbon]) -> list[Ribbon]:
    """Sort ribbons along their shared normal (back of the queue first)."""
    rs = list(ribbons)
    if len(rs) < 2:
        return rs
    normals = np.asarray([r.normal for r in rs])
    # align all normals to a common sense before averaging
    ref = normals[0]
    aligned = np.asarray([n if n @ ref >= 0 else -n for n in normals])
    mean_n = aligned.mean(axis=0)
    mean_n /= np.linalg.norm(mean_n)
    return sorted(rs, key=lambda r: float(r.midpoint() @ mean_n))
