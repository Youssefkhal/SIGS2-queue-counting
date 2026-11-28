"""Conservation self-check (§5.8).

The count is an estimate; entries and exits across a virtual line at the head of
the queue are an independent measurement of the same physical quantity. If they
disagree over a minute, something is being double counted or lost — and because
the check is per zone, the discrepancy says *where*.

    N(t) ≈ N(t0) + in(t) − out(t)

This is the artefact that answers "how do you know?" without appealing to the
detector's own confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def side_of_line(pt, p0, p1) -> float:
    """Signed side (>0 left of p0->p1). Zero means on the line."""
    a = np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)
    b = np.asarray(pt, dtype=float) - np.asarray(p0, dtype=float)
    return float(a[0] * b[1] - a[1] * b[0])


@dataclass
class Crossing:
    track_id: int
    t: float
    direction: int  # +1 = entered queue side, -1 = left it


def crossings_for_track(points, p0, p1, *, track_id: int = -1, min_step_m: float = 0.05) -> list[Crossing]:
    """Crossings of the segment p0-p1 by one track's floor path."""
    out = []
    if len(points) < 2:
        return out
    prev_side = None
    for t, x, y in points:
        s = side_of_line((x, y), p0, p1)
        if prev_side is not None and (prev_side > 0) != (s > 0) and abs(s - prev_side) > min_step_m:
            out.append(Crossing(track_id=track_id, t=float(t), direction=+1 if s > 0 else -1))
        prev_side = s
    return out


@dataclass
class ConservationCheck:
    line_p0: tuple
    line_p1: tuple
    n0: float = 0.0
    t0: float = 0.0
    entries: int = 0
    exits: int = 0
    history: list = field(default_factory=list)  # [(t, n_observed, n_expected)]

    def crossing_direction(self, points) -> list[Crossing]:
        """Crossings of this line by a floor path, tagged with the track id."""
        return crossings_for_track(points, self.line_p0, self.line_p1)

    def observe(self, t: float, n_observed: float) -> dict:
        expected = self.n0 + self.entries - self.exits
        resid = n_observed - expected
        self.history.append((t, n_observed, expected))
        return {
            "t": t,
            "n_observed": n_observed,
            "n_expected": expected,
            "residual": resid,
            "drift_per_min": self.drift_per_min(),
        }

    def drift_per_min(self) -> float:
        """Residual growth rate, a better alarm than the instantaneous residual."""
        if len(self.history) < 2:
            return 0.0
        t_first, _, e_first = self.history[0]
        t_last, n_last, _ = self.history[-1]
        dt = t_last - t_first
        if dt <= 0:
            return 0.0
        resid = n_last - e_first
        return float(resid / (dt / 60.0))

    def status(self, drift_threshold: float = 2.0) -> str:
        d = abs(self.drift_per_min())
        if d <= drift_threshold:
            return "ok"
        return "warn" if d <= 2 * drift_threshold else "fail"
