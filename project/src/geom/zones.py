"""Queue zones: polygon membership with the dwell and hysteresis rules from §5.6.

Why this is not just `point_in_polygon`:

* **Hysteresis.** A person standing on the painted edge makes a naive test
  flicker on and off every frame. Entering uses the polygon proper; leaving
  requires being outside it by a band (~0.5 m on the floor plan), so a foot
  point that wobbles across the line stays counted.
* **Dwell.** Someone who clips the corner of the polygon while walking past is
  not queueing. A track counts only after it has been inside for `dwell_s`.
* **Zones.** A person walking from tail to head stays one person. The zone label
  is published for diagnostics, but never splits an identity.

Coordinates are whatever the caller uses — image pixels for a per-camera
polygon, metres once a homography is applied. The band is in the same units, so
an image-space polygon needs a pixel band and a floor-space one a metre band.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

Point = tuple[float, float]


def _as_poly(points: Iterable[Sequence[float]]) -> np.ndarray:
    p = np.asarray(list(points), dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 3:
        raise ValueError("a polygon needs at least 3 (x, y) points")
    return p


def signed_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def area(poly: np.ndarray) -> float:
    return abs(signed_area(poly))


def centroid(poly: np.ndarray) -> Point:
    return float(poly[:, 0].mean()), float(poly[:, 1].mean())


def bbox(poly: np.ndarray) -> tuple[float, float, float, float]:
    return (
        float(poly[:, 0].min()),
        float(poly[:, 1].min()),
        float(poly[:, 0].max()),
        float(poly[:, 1].max()),
    )


def points_inside(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Vectorised even-odd ray cast. pts is (N, 2), returns (N,) bool."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (x2 - x1) * (y - y1) / (y2 - y1) + x1
        inside ^= cond & (x < xint)
    return inside


def distance_to_boundary(poly: np.ndarray, pt: Sequence[float]) -> float:
    """Shortest distance from a point to the polygon's edges (always >= 0)."""
    p = np.asarray(pt, dtype=float)
    best = np.inf
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        ab = b - a
        denom = float(ab @ ab)
        t = 0.0 if denom == 0 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
        proj = a + t * ab
        best = min(best, float(np.hypot(*(p - proj))))
    return best


@dataclass
class ZoneState:
    """Per-track membership state for one zone."""

    inside: bool = False
    inside_since: float | None = None
    confirmed: bool = False
    last_inside_t: float | None = None


class QueueZone:
    """A polygon plus the rules that decide whether a track is 'in the queue'."""

    def __init__(
        self,
        name: str,
        polygon: Iterable[Sequence[float]],
        *,
        band: float = 0.5,
        dwell_s: float = 0.5,
        units: str = "m",
    ) -> None:
        self.name = name
        self.poly = _as_poly(polygon)
        self.band = float(band)
        self.dwell_s = float(dwell_s)
        self.units = units
        self._states: dict = {}

    # -- geometry -------------------------------------------------------
    @property
    def area(self) -> float:
        return area(self.poly)

    @property
    def is_clockwise(self) -> bool:
        return signed_area(self.poly) < 0

    def contains(self, pt: Sequence[float]) -> bool:
        return bool(points_inside(self.poly, np.asarray(pt, dtype=float)[None, :])[0])

    def crop_box(self, margin: float = 0.0) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = bbox(self.poly)
        return (
            int(np.floor(x0 - margin)),
            int(np.floor(y0 - margin)),
            int(np.ceil(x1 + margin)),
            int(np.ceil(y1 + margin)),
        )

    # -- membership -----------------------------------------------------
    def update(self, track_id, pt: Sequence[float], t: float) -> ZoneState:
        """Advance one track's membership at time t (seconds)."""
        st = self._states.setdefault(track_id, ZoneState())
        p = np.asarray(pt, dtype=float)
        inside_now = self.contains(p)

        if not st.inside:
            if inside_now:
                st.inside = True
                st.inside_since = t
            else:
                # Re-entry tolerance: still "inside" if within the band and we
                # were inside recently (prevents edge flicker on exit).
                if (
                    st.last_inside_t is not None
                    and t - st.last_inside_t <= self.band_timeout
                    and distance_to_boundary(self.poly, p) <= self.band
                ):
                    st.inside = True
                    st.inside_since = st.inside_since if st.inside_since is not None else t
        else:
            if not inside_now and distance_to_boundary(self.poly, p) > self.band:
                st.inside = False
                st.inside_since = None
                st.confirmed = False

        if st.inside:
            st.last_inside_t = t
            if st.inside_since is not None and (t - st.inside_since) >= self.dwell_s:
                st.confirmed = True
        return st

    @property
    def band_timeout(self) -> float:
        """How long a track may sit in the hysteresis band before it leaves."""
        return max(1.0, self.dwell_s * 2)

    def forget(self, track_id) -> None:
        self._states.pop(track_id, None)

    def retain(self, live_ids) -> int:
        """Drop membership state for tracks that no longer exist.

        Without this the count only ever grows: a person who left keeps a
        confirmed state long after the tracker retired their identity.
        Returns how many states were dropped.
        """
        live = set(live_ids)
        stale = [tid for tid in self._states if tid not in live]
        for tid in stale:
            del self._states[tid]
        return len(stale)

    def confirmed_ids(self) -> list:
        return [tid for tid, st in self._states.items() if st.confirmed]

    def count(self) -> int:
        return len(self.confirmed_ids())


def zone_from_config(cfg: dict, name: str | None = None) -> QueueZone:
    return QueueZone(
        name or cfg.get("name", "queue"),
        cfg["polygon"],
        band=float(cfg.get("band", 0.5)),
        dwell_s=float(cfg.get("dwell_s", 0.5)),
        units=str(cfg.get("units", "m")),
    )


def dilate_towards(poly: np.ndarray, pt: Sequence[float], factor: float) -> np.ndarray:
    """Scale a polygon about `pt` (test helper, not used at runtime)."""
    c = np.asarray(pt, dtype=float)
    return c + (poly - c) * factor
