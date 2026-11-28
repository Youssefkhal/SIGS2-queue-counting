"""Rows inside the queue: group people into the segments the client circled.

The client's green loops are not the gaps between two painted belts — they are
the stretches of one serpentine lane, each holding a handful of people. Detecting
a belt per row is the hard, fragile way to find them (belts are short, curved,
and constantly broken by the people standing next to them).

This module takes the other route: **rows are clusters of people along the lane**.
The lane gives a 1-D axis (the direction of travel); people project onto it; and
a row is a run of projections with no gap wider than a person's spacing. That is
robust to belt occlusion, works on any camera without re-tuning, and degrades
gracefully — if a row of 9 has one person hidden, the row is 8, not a lost row.

Delimitation is separate and stays with the barriers: the queue as a whole is
bounded by the back ribbon and the front barrier (see `src/detect/ribbons.py`),
and nothing outside those bounds is clustered at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n else np.array([1.0, 0.0])


@dataclass
class RowModel:
    """1-D clustering of foot points along a lane axis."""

    origin: np.ndarray
    direction: np.ndarray
    gap: float = 1.2  # metres of empty lane that separates two rows

    def __post_init__(self) -> None:
        self.origin = np.asarray(self.origin, dtype=float)
        self.direction = _unit(np.asarray(self.direction, dtype=float))

    def project(self, points) -> np.ndarray:
        p = np.atleast_2d(np.asarray(points, dtype=float))
        return (p - self.origin) @ self.direction

    def assign(self, points) -> list[int]:
        """Row index per point; rows are ordered along the lane axis."""
        s = np.sort(self.project(points))
        if len(s) == 0:
            return []
        # row boundaries: midpoints of every gap at least `gap` wide
        cuts = (s[:-1] + s[1:]) / 2.0
        width = np.diff(s)
        boundaries = cuts[width >= self.gap]
        proj = self.project(points)
        idx = np.searchsorted(boundaries, proj, side="right")
        return [int(i) for i in idx]

    def counts(self, points) -> dict[int, int]:
        out: dict[int, int] = {}
        for i in self.assign(points):
            out[i] = out.get(i, 0) + 1
        return dict(sorted(out.items()))

    def segments(self, points) -> list[tuple[float, float, int]]:
        """(start, end, count) along the axis, for drawing the rows."""
        if len(points) == 0:
            return []
        proj = self.project(points)
        idx = np.asarray(self.assign(points))
        out = []
        for row in sorted(set(idx.tolist())):
            sel = proj[idx == row]
            out.append((float(sel.min()), float(sel.max()), int(len(sel))))
        return out


def estimate_gap(points, *, multiplier: float = 1.9, fallback: float = 1.2) -> float:
    """Choose a row gap from the data: typical spacing between neighbours × k.

    A queue is dense, so nearest-neighbour spacing is a good proxy for one
    person's footprint; rows are separated by distinctly more than that.
    """
    p = np.atleast_2d(np.asarray(points, dtype=float))
    if len(p) < 4:
        return fallback
    d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    return float(max(np.median(nn) * multiplier, 1e-3))


def lane_axis(points) -> tuple[np.ndarray, np.ndarray]:
    """Principal direction of a set of foot points, plus their centroid."""
    p = np.atleast_2d(np.asarray(points, dtype=float))
    c = p.mean(axis=0)
    if len(p) < 2:
        return c, np.array([1.0, 0.0])
    cov = np.cov((p - c).T)
    vals, vecs = np.linalg.eigh(cov)
    return c, _unit(vecs[:, int(np.argmax(vals))])


@dataclass
class RowReport:
    rows: dict = field(default_factory=dict)
    total: int = 0
    axis: np.ndarray | None = None
    origin: np.ndarray | None = None
    gap: float = 1.2
    units: str = "m"
    method: str = "metric"

    def to_dict(self) -> dict:
        return {
            "n_total": self.total,
            "n_per_row": {int(k): v for k, v in self.rows.items()},
            "rows_detected": len(self.rows),
            "row_gap": round(float(self.gap), 3),
            "row_units": self.units,
            "row_method": self.method,
        }


def count_rows(points, *, gap: float | None = None, direction=None, origin=None) -> RowReport:
    """Group queue members into rows and count each.

    ``points`` must already be in the units of ``gap``. Callers with image
    pixels should use :func:`count_rows_scaled`, which converts each person's
    along-lane offset to metres using their bounding-box height as the local
    scale reference.
    """
    arr = np.asarray(points, dtype=float)
    if arr.size == 0:
        return RowReport(rows={}, total=0, gap=float(gap or 1.2))
    p = np.atleast_2d(arr)
    if p.shape[1] != 2:
        raise ValueError("points must be (N, 2)")
    if origin is None or direction is None:
        c, d = lane_axis(p)
        origin = c if origin is None else origin
        direction = d if direction is None else direction
    g = estimate_gap(p) if gap is None else float(gap)
    model = RowModel(origin=origin, direction=direction, gap=g)
    counts = model.counts(p)
    return RowReport(
        rows=counts,
        total=int(len(p)),
        axis=model.direction,
        origin=model.origin,
        gap=g,
        units="input",
        method="pixel_fallback" if gap is None else "metric",
    )


PERSON_HEIGHT_M = 1.65


def scaled_along(
    points,
    heights,
    *,
    direction,
    origin=None,
    person_height_m: float = PERSON_HEIGHT_M,
) -> tuple[np.ndarray, str]:
    """Along-lane offsets in approximate metres, using each box's height scale.

    A monocular camera gives pixels, not metres. A standing person's box height
    is proportional to 1/depth, and so is a ground-plane offset along the lane at
    that depth, so dividing the pixel offset by ``height / person_height_m``
    removes the first-order perspective change. It is an approximation (people
    differ in height, and it assumes the lane runs roughly across the image), but
    it is far better than one constant px/m for a lane that recedes.

    Returns ``(offsets, units)`` where units is ``"m_est"`` or ``"px"`` when no
    usable height was supplied.
    """
    p = np.atleast_2d(np.asarray(points, dtype=float))
    if p.size == 0:
        return np.empty(0), "px"
    if p.shape[1] != 2:
        raise ValueError("points must be (N, 2)")
    d = _unit(np.asarray(direction, dtype=float))
    o = p.mean(axis=0) if origin is None else np.asarray(origin, dtype=float)
    proj = (p - o) @ d

    h = np.asarray([] if heights is None else heights, dtype=float).reshape(-1)
    if h.size != len(p):
        raise ValueError("need one box height per point")
    ok = np.isfinite(h) & (h > 1.0)
    if not ok.any():
        return proj, "px"
    h = np.where(ok, h, float(np.median(h[ok])))
    return proj * (float(person_height_m) / h), "m_est"


def assign_rows_scaled(
    points,
    heights,
    *,
    direction,
    gap_m: float = 1.2,
    origin=None,
    person_height_m: float = PERSON_HEIGHT_M,
) -> tuple[RowReport, list[int]]:
    """Cluster points along the lane in approximate metres.

    Returns the report and one row index per input point (same order), which is
    what an overlay needs to colour each person. Row indices are positional:
    ``0`` is the row furthest back along the chosen axis. They are recomputed
    every frame, so a row label can shift when a row empties; the *person* count
    does not, because the total and the partition come from the same track IDs.
    """
    p = np.atleast_2d(np.asarray(points, dtype=float))
    if p.size == 0:
        return (
            RowReport(rows={}, total=0, axis=_unit(np.asarray(direction, dtype=float)),
                      origin=None, gap=float(gap_m), units="m_est", method="height_scaled"),
            [],
        )
    if p.shape[1] != 2:
        raise ValueError("points must be (N, 2)")

    s, units = scaled_along(
        p, heights, direction=direction, origin=origin, person_height_m=person_height_m
    )
    if units == "px":
        # No usable heights: fall back to a data-driven pixel gap. This is not
        # the 1.2 m rule and is labelled as such in the report.
        gap = estimate_gap(np.column_stack([s, np.zeros_like(s)]))
        method = "pixel_fallback"
    else:
        gap = float(gap_m)
        method = "height_scaled"

    line = np.column_stack([s, np.zeros_like(s)])
    model = RowModel(origin=(0.0, 0.0), direction=(1.0, 0.0), gap=gap)
    idx = model.assign(line)
    counts: dict[int, int] = {}
    for i in idx:
        counts[i] = counts.get(i, 0) + 1

    o = p.mean(axis=0) if origin is None else np.asarray(origin, dtype=float)
    report = RowReport(
        rows=dict(sorted(counts.items())),
        total=int(len(p)),
        axis=_unit(np.asarray(direction, dtype=float)),
        origin=o,
        gap=gap,
        units=units,
        method=method,
    )
    return report, idx


def count_rows_scaled(
    points,
    heights,
    *,
    direction,
    gap_m: float = 1.2,
    origin=None,
    person_height_m: float = PERSON_HEIGHT_M,
) -> RowReport:
    """Convenience wrapper around :func:`assign_rows_scaled`."""
    report, _ = assign_rows_scaled(
        points,
        heights,
        direction=direction,
        gap_m=gap_m,
        origin=origin,
        person_height_m=person_height_m,
    )
    return report

