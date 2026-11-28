"""Track lifecycle and tracklet accumulation (§5.4).

The tracker itself (ByteTrack / BoT-SORT, via ultralytics or boxmot) only does
data association frame to frame. What makes a *count* is the lifecycle on top:

* a track is **confirmed** after 3 detections — one stray detection is not a person;
* it is **retired** after 2 s without a detection, generous enough to survive a
  walk behind a barrier post;
* its foot points are accumulated into a tracklet, which is what fusion receives.

Retirement is by *time*, not by missed frames: ch10 has two 120 ms holes, and a
frame-counted buffer would treat a 3-frame hole as a lost person.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


@dataclass
class Track:
    track_id: int
    camera: str
    first_t: float
    last_t: float
    hits: int = 0
    misses: int = 0
    confirmed: bool = False
    conf: float = 0.0
    points: list = field(default_factory=list)  # [(t, x, y), ...] in image px
    floor_points: list = field(default_factory=list)  # [(t, X, Y), ...] metres
    heights: list = field(default_factory=list)  # recent bbox heights, px

    def add(self, t: float, x: float, y: float, conf: float, height: float | None = None) -> None:
        self.points.append((t, x, y))
        if height is not None and float(height) > 0:
            self.heights.append(float(height))
        self.hits += 1
        self.last_t = t
        self.conf = max(self.conf, conf)
        if self.hits >= 3:
            self.confirmed = True

    @property
    def height(self) -> float:
        """Median of the last few box heights, 0 when the detector gave none.

        Used only as a local metric scale for row clustering; it is not a
        physical measurement.
        """
        if not self.heights:
            return 0.0
        return float(np.median(self.heights[-5:]))


    def add_floor(self, t: float, X: float, Y: float) -> None:
        self.floor_points.append((t, X, Y))

    @property
    def duration(self) -> float:
        return self.last_t - self.first_t

    def median_floor(self, t0: float | None = None, t1: float | None = None):
        pts = [p for p in self.floor_points if (t0 is None or p[0] >= t0) and (t1 is None or p[0] <= t1)]
        if not pts:
            return None
        a = np.asarray(pts, dtype=float)
        return (float(np.median(a[:, 1])), float(np.median(a[:, 2])))

    def to_tracklet(self) -> dict:
        return {
            "camera": self.camera,
            "track_id": self.track_id,
            "t0": self.first_t,
            "t1": self.last_t,
            "hits": self.hits,
            "conf": self.conf,
            "points": self.floor_points,
        }


class TrackManager:
    """Owns confirmation, retirement, and the live tracklet set."""

    def __init__(self, camera: str, *, confirm_hits: int = 3, retire_after_s: float = 2.0):
        self.camera = camera
        self.confirm_hits = confirm_hits
        self.retire_after_s = retire_after_s
        self.tracks: dict[int, Track] = {}
        self.retired: list[Track] = []

    def update(self, detections: Iterable, t: float) -> list[Track]:
        """Feed one frame's tracked detections: [{track_id, box, conf}, ...].

        Boxes are (x1, y1, x2, y2) in image pixels; the foot point is
        bottom-centre, per §5.4.
        """
        seen = set()
        for det in detections:
            tid = det.get("track_id")
            if tid is None:
                continue
            seen.add(tid)
            box = np.asarray(det["box"], dtype=float)
            x = float((box[0] + box[2]) / 2.0)
            y = float(box[3])
            conf = float(det.get("conf", 0.0))
            tr = self.tracks.get(tid)
            if tr is None:
                tr = Track(track_id=int(tid), camera=self.camera, first_t=t, last_t=t)
                self.tracks[tid] = tr
            tr.add(t, x, y, conf, height=float(box[3] - box[1]))

        # retire on elapsed time, not missed frames
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            if tid not in seen:
                tr.misses += 1
            if t - tr.last_t > self.retire_after_s:
                self.retired.append(self.tracks.pop(tid))
        return self.active(confirmed_only=True)

    def active(self, confirmed_only: bool = True) -> list[Track]:
        return [t for t in self.tracks.values() if t.confirmed or not confirmed_only]

    def flush(self) -> list[Track]:
        """End of stream: everything still alive becomes a tracklet."""
        out = list(self.tracks.values()) + self.retired
        self.tracks.clear()
        self.retired.clear()
        return out

    def tracklets(self, min_hits: int | None = None) -> list[dict]:
        mh = self.confirm_hits if min_hits is None else min_hits
        out = []
        for tr in list(self.tracks.values()) + self.retired:
            if tr.hits >= mh and tr.floor_points:
                out.append(tr.to_tracklet())
        return out
