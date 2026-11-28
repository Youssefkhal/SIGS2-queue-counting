"""ISO-BMFF (MP4) timing, read from the container rather than from the pixels.

The plan's rule is *align by PTS and wall clock, never by frame index*. To do
that the pipeline needs the real per-sample presentation timestamps, including
where they are irregular — ch10 has two 120 ms holes at 595.4 s and 596.4 s and
40 fewer samples than its neighbours.

ffprobe would answer this, but not everywhere, and an `stts` expansion is exact
and dependency-free. The same numbers this module returns were checked against
ffprobe during data triage; see reports/container_probe.json.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path


def _boxes(buf: bytes, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size = struct.unpack(">I", buf[pos : pos + 4])[0]
        btype = buf[pos + 4 : pos + 8]
        header = 8
        if size == 1:
            if pos + 16 > end:
                return
            size = struct.unpack(">Q", buf[pos + 8 : pos + 16])[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            return
        yield btype, pos + header, pos + size
        pos += size


def _find(buf: bytes, start: int, end: int, path: tuple[str, ...]):
    lo, hi = start, end
    for want in path:
        found = None
        for btype, ps, pe in _boxes(buf, lo, hi):
            if btype == want.encode():
                found = (ps, pe)
                break
        if found is None:
            return None
        lo, hi = found
    return lo, hi


@dataclass
class VideoTiming:
    path: Path
    fourcc: str = ""
    width: int = 0
    height: int = 0
    timescale: int = 0
    sample_count: int = 0
    pts_s: list = field(default_factory=list)  # presentation time of each sample
    deltas_ticks: list = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.pts_s[-1] + (self.deltas_ticks[-1][1] / self.timescale) if self.pts_s else 0.0

    @property
    def nominal_delta(self) -> float:
        return max(set(d for _, d in self.deltas_ticks), key=[d for _, d in self.deltas_ticks].count) / self.timescale

    @property
    def fps(self) -> float:
        d = self.nominal_delta
        return 1.0 / d if d else 0.0

    def gaps(self, tolerance_s: float = 0.001) -> list[dict]:
        """Intervals where the sample spacing exceeds the nominal frame interval."""
        d = self.nominal_delta
        out = []
        for i, (_, delta_ticks) in enumerate(self.deltas_ticks):
            dt = delta_ticks / self.timescale
            if dt > d + tolerance_s:
                out.append(
                    {
                        "after_index": i,
                        "at_s": self.pts_s[i],
                        "gap_s": dt,
                        "extra_s": dt - d,
                    }
                )
        return out

    def index_at(self, t: float) -> int:
        """Index of the sample closest to time t (seconds)."""
        if not self.pts_s:
            raise ValueError(f"{self.path.name}: no samples")
        lo, hi = 0, len(self.pts_s) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self.pts_s[mid] < t:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0 and abs(self.pts_s[lo - 1] - t) <= abs(self.pts_s[lo] - t):
            return lo - 1
        return lo

    def grid(self, fps: float, t_start: float = 0.0, t_end: float | None = None) -> list[tuple[float, int]]:
        """Uniform decimation grid: [(t, sample_index)], matching §5.2's 5 fps.

        Gaps are handled by *repeating* the nearest earlier sample rather than
        silently shifting the clock, and the caller can see the gap mask via
        `gaps()`.
        """
        if not self.pts_s:
            return []
        t_end = self.pts_s[-1] if t_end is None else t_end
        step = 1.0 / fps
        out = []
        t = t_start
        while t <= t_end + 1e-9:
            out.append((round(t, 6), self.index_at(t)))
            t += step
        return out


def read_timing(path: str | Path) -> VideoTiming:
    p = Path(path)
    buf = p.read_bytes()
    moov = _find(buf, 0, len(buf), ("moov",))
    if moov is None:
        raise ValueError(f"{p.name}: no moov box")

    timing = VideoTiming(path=p)
    for btype, ps, pe in _boxes(buf, *moov):
        if btype != b"trak":
            continue
        mdia = _find(buf, ps, pe, ("mdia",))
        if mdia is None:
            continue
        hdlr = _find(buf, *mdia, ("hdlr",))
        if hdlr is None or buf[hdlr[0] + 8 : hdlr[0] + 12] != b"vide":
            continue

        mdhd = _find(buf, *mdia, ("mdhd",))
        if mdhd:
            timing.timescale = struct.unpack(
                ">I", buf[mdhd[0] + (20 if buf[mdhd[0]] == 1 else 12) : mdhd[0] + (24 if buf[mdhd[0]] == 1 else 16)]
            )[0]

        stbl = _find(buf, *mdia, ("minf", "stbl"))
        if stbl is None:
            continue
        stsd = _find(buf, *stbl, ("stsd",))
        if stsd:
            entry = stsd[0] + 8
            timing.fourcc = buf[entry + 4 : entry + 8].decode("latin-1")
            timing.width, timing.height = struct.unpack(">HH", buf[entry + 32 : entry + 36])

        stts = _find(buf, *stbl, ("stts",))
        if stts:
            pos = stts[0] + 4
            count = struct.unpack(">I", buf[pos : pos + 4])[0]
            pos += 4
            clock = 0
            for _ in range(count):
                n, delta = struct.unpack(">II", buf[pos : pos + 8])
                pos += 8
                for _ in range(n):
                    timing.pts_s.append(clock / timing.timescale)
                    timing.deltas_ticks.append((n, delta))
                    clock += delta
                timing.sample_count += n
        break
    if not timing.timescale:
        raise ValueError(f"{p.name}: no video timescale")
    return timing
