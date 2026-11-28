"""Cross-camera association: the core of the answer (§5.7, Level 2).

Counting per camera and averaging is wrong for a structural reason — the same
person is visible in two views, so the duplication is systematic, not noise.
Averaging two biased counts leaves a biased count.

So identities are reconciled, not numbers. Each camera contributes tracklets
projected onto the shared floor plan; two tracklets are the same person when
their floor positions agree within a gate and their lifetimes overlap. Matching
is a *global* assignment (Hungarian) per time window, never greedy nearest
neighbour — greedy matching on a crowded floor swaps identities, and a swap
turns one person into two.

Appearance (a Re-ID embedding) is used only as a gate, never as the key: in a
queue most people are dressed alike and geometry is far more reliable than
clothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

try:  # Colab / normal install
    from scipy.optimize import linear_sum_assignment as _lsa
except Exception:  # pragma: no cover - pure Python fallback
    _lsa = None


BIG = 1e6


def hungarian(cost: np.ndarray) -> tuple[list[int], list[int]]:
    """Minimum-cost assignment for a square/rectangular matrix.

    Uses scipy when available; otherwise a compact implementation of the
    Kuhn–Munkres algorithm with potentials (O(n^3)).
    """
    c = np.asarray(cost, dtype=float)
    if c.ndim != 2:
        raise ValueError("cost must be 2-D")
    if _lsa is not None:
        rows, cols = _lsa(c)
        return list(rows), list(cols)

    n, m = c.shape
    size = max(n, m)
    a = np.full((size, size), BIG, dtype=float)
    a[:n, :m] = c

    u = np.zeros(size + 1)
    v = np.zeros(size + 1)
    p = np.zeros(size + 1, dtype=int)
    way = np.zeros(size + 1, dtype=int)
    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = np.full(size + 1, np.inf)
        used = np.zeros(size + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, size + 1):
                if not used[j]:
                    cur = a[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    rows, cols = [], []
    for j in range(1, size + 1):
        if p[j] and p[j] <= n and j <= m and a[p[j] - 1, j - 1] < BIG / 2:
            rows.append(p[j] - 1)
            cols.append(j - 1)
    return rows, cols


@dataclass
class Tracklet:
    camera: str
    track_id: int
    t0: float
    t1: float
    points: list  # [(t, X, Y)] floor metres
    hits: int = 0
    conf: float = 0.0
    embedding: np.ndarray | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "Tracklet":
        return cls(
            camera=d["camera"],
            track_id=int(d["track_id"]),
            t0=float(d["t0"]),
            t1=float(d["t1"]),
            points=[tuple(p) for p in d.get("points", [])],
            hits=int(d.get("hits", 0)),
            conf=float(d.get("conf", 0.0)),
            embedding=np.asarray(d["embedding"]) if d.get("embedding") is not None else None,
        )

    def position(self, t0: float | None = None, t1: float | None = None):
        pts = [p for p in self.points if (t0 is None or p[0] >= t0) and (t1 is None or p[0] <= t1)]
        if not pts:
            return None
        a = np.asarray(pts, dtype=float)
        return float(np.median(a[:, 1])), float(np.median(a[:, 2]))

    def overlap(self, other: "Tracklet") -> float:
        return min(self.t1, other.t1) - max(self.t0, other.t0)


@dataclass
class GlobalIdentity:
    gid: int
    members: dict = field(default_factory=dict)  # camera -> track_id
    t0: float = 0.0
    t1: float = 0.0
    points: list = field(default_factory=list)

    def add(self, tr: Tracklet) -> None:
        self.members[tr.camera] = tr.track_id
        if not self.points:
            self.t0, self.t1 = tr.t0, tr.t1
        self.t0 = min(self.t0, tr.t0)
        self.t1 = max(self.t1, tr.t1)
        self.points.extend(tr.points)

    def position(self, t0: float | None = None, t1: float | None = None):
        pts = [p for p in self.points if (t0 is None or p[0] >= t0) and (t1 is None or p[0] <= t1)]
        if not pts:
            return None
        a = np.asarray(pts, dtype=float)
        return float(np.median(a[:, 1])), float(np.median(a[:, 2]))

    @property
    def n_views(self) -> int:
        return len(self.members)


class _UF:
    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _gate_ok(a: Tracklet, b: Tracklet, gate_m: float, min_overlap_s: float) -> bool:
    if a.camera == b.camera:
        return False
    ov = a.overlap(b)
    if ov < min_overlap_s:
        return False
    pa = a.position(max(a.t0, b.t0), min(a.t1, b.t1))
    pb = b.position(max(a.t0, b.t0), min(a.t1, b.t1))
    if pa is None or pb is None:
        return False
    return float(np.hypot(pa[0] - pb[0], pa[1] - pb[1])) <= gate_m


def associate(
    tracklets: Sequence[Tracklet],
    *,
    gate_m: float = 0.8,
    min_overlap_s: float = 0.5,
    appearance_gate: float | None = None,
) -> list[GlobalIdentity]:
    """Cluster tracklets from different cameras into global identities."""
    tracklets = list(tracklets)
    uf = _UF()
    for i, tr in enumerate(tracklets):
        uf.find(i)

    cams = sorted({tr.camera for tr in tracklets})
    for ci in range(len(cams)):
        for cj in range(ci + 1, len(cams)):
            left = [(i, tr) for i, tr in enumerate(tracklets) if tr.camera == cams[ci]]
            right = [(j, tr) for j, tr in enumerate(tracklets) if tr.camera == cams[cj]]
            if not left or not right:
                continue

            cost = np.full((len(left), len(right)), BIG, dtype=float)
            for row, (_, a) in enumerate(left):
                for col, (_, b) in enumerate(right):
                    if not _gate_ok(a, b, gate_m, min_overlap_s):
                        continue
                    if appearance_gate is not None and a.embedding is not None and b.embedding is not None:
                        dist = float(np.linalg.norm(a.embedding - b.embedding))
                        if dist > appearance_gate:
                            continue
                    ov0, ov1 = max(a.t0, b.t0), min(a.t1, b.t1)
                    pa = a.position(ov0, ov1)
                    pb = b.position(ov0, ov1)
                    d = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
                    # prefer the pair that agrees best *and* overlaps longest
                    cost[row, col] = d - 0.01 * (ov1 - ov0)
            if not np.any(cost < BIG):
                continue
            rows, cols = hungarian(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] >= BIG:
                    continue
                uf.union(left[r][0], right[c][0])

    groups: dict = {}
    for i in range(len(tracklets)):
        groups.setdefault(uf.find(i), []).append(tracklets[i])

    identities = []
    for gid, group in enumerate(sorted(groups.values(), key=lambda g: min(t.t0 for t in g)), start=1):
        ident = GlobalIdentity(gid=gid)
        for tr in sorted(group, key=lambda t: t.t0):
            ident.add(tr)
        identities.append(ident)
    return identities


def duplicate_rate(tracklets: Sequence[Tracklet], identities: Sequence[GlobalIdentity]) -> dict:
    """How much double counting the association removed, per camera pair."""
    n_tracklets = len(tracklets)
    n_ids = len(identities)
    multi = [i for i in identities if i.n_views > 1]
    return {
        "tracklets": n_tracklets,
        "global_ids": n_ids,
        "merged_ids": len(multi),
        "tracklets_absorbed": n_tracklets - n_ids,
        "duplicate_rate": (n_tracklets - n_ids) / n_tracklets if n_tracklets else 0.0,
    }
