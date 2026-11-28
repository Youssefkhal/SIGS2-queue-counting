"""PTS-driven frame reading (§5.2).

Two things make this different from `cv2.VideoCapture` and a for-loop:

* every frame is delivered with its **PTS**, decoded in order by ffmpeg and
  paired with the timestamp table from the container, so nothing is inferred
  from a frame counter;
* the pipeline consumes a **uniform 5 fps grid** rather than every frame — a
  queue does not change meaningfully in 40 ms — and where a camera has a hole
  the nearest earlier frame is repeated rather than the clock being shifted.

Raw frames are piped as bgr24, so this needs no OpenCV. numpy is enough.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .mp4 import VideoTiming, read_timing

ROOT = Path(__file__).resolve().parents[2]


def _passthrough_args(ffmpeg: str) -> list[str]:
    """Rate control that does not invent or drop frames.

    Without it ffmpeg applies CFR to the rawvideo output, which would silently
    paper over ch10's holes and desynchronise the PTS pairing. `-vsync 0` was
    removed in ffmpeg 6, `-fps_mode` does not exist before 5.1, so pick by
    version rather than guessing.
    """
    try:
        out = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, timeout=20).stdout
        line = out.splitlines()[0] if out else ""
        token = next((w for w in line.split() if w[:1].isdigit()), "0")
        major = int("".join(ch for ch in token.split(".")[0] if ch.isdigit()) or 0)
    except Exception:
        major = 0
    return ["-fps_mode", "passthrough"] if major >= 6 else ["-vsync", "0"]


def ffmpeg_exe(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    local = ROOT / ".tools" / "ffmpeg"
    if local.exists():
        sys.path.insert(0, str(local))
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError(
                "ffmpeg not found. pip install --target .tools/ffmpeg imageio-ffmpeg"
            )
        return exe


class FrameReader:
    def __init__(self, path: str | Path, *, ffmpeg: str | None = None):
        self.path = Path(path)
        self.timing: VideoTiming = read_timing(self.path)
        self.ffmpeg = ffmpeg_exe(ffmpeg)
        self.width = self.timing.width
        self.height = self.timing.height
        self._frame_bytes = self.width * self.height * 3
        self._rate_args = _passthrough_args(self.ffmpeg)

    # -- raw sequential decode -----------------------------------------
    def frames(self, start: float = 0.0, stop: float | None = None):
        """Yield (index, pts, frame) for every sample in [start, stop)."""
        cmd = [
            self.ffmpeg, "-nostdin", "-loglevel", "error",
            "-i", str(self.path),
            "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", *self._rate_args, "-",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=self._frame_bytes)
        assert proc.stdout is not None
        idx = 0
        try:
            while True:
                buf = proc.stdout.read(self._frame_bytes)
                if not buf or len(buf) < self._frame_bytes:
                    break
                if idx < len(self.timing.pts_s):
                    t = self.timing.pts_s[idx]
                else:  # container lied; fall back to nominal spacing
                    t = idx / self.timing.fps
                idx += 1
                if t < start:
                    continue
                if stop is not None and t >= stop:
                    break
                frame = np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 3)
                yield idx - 1, t, frame
        finally:
            proc.stdout.close()
            proc.wait(timeout=30)

    # -- decimated grid -------------------------------------------------
    def grid(self, fps: float = 5.0, start: float = 0.0, stop: float | None = None):
        """Yield (grid_t, pts, frame) at `fps`.

        When the rate divides the source rate (25/5 = 5, the case in §5.2) the
        decimation is pushed into ffmpeg's `select` filter, so four out of five
        frames are never decoded or copied. Timestamps still come from the
        container table, indexed by decoded order, so ch10's holes are
        faithfully carried rather than papered over.
        """
        ratio = self.timing.fps / fps if fps else 0
        step = int(round(ratio)) if ratio else 0
        if step > 1 and abs(ratio - step) < 1e-6:
            yield from self._grid_select(step, start, stop)
            return
        yield from self._grid_nearest(fps, start, stop)

    def _grid_select(self, step: int, start: float, stop: float | None):
        cmd = [
            self.ffmpeg, "-nostdin", "-loglevel", "error",
            "-i", str(self.path),
            "-map", "0:v:0", "-vf", f"select=not(mod(n\\,{step}))",
            "-f", "rawvideo", "-pix_fmt", "bgr24", *self._rate_args, "-",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=self._frame_bytes)
        assert proc.stdout is not None
        k = 0
        try:
            while True:
                buf = proc.stdout.read(self._frame_bytes)
                if not buf or len(buf) < self._frame_bytes:
                    break
                src_index = k * step
                k += 1
                if src_index >= len(self.timing.pts_s):
                    break
                pts = self.timing.pts_s[src_index]
                if pts < start:
                    continue
                if stop is not None and pts >= stop:
                    break
                frame = np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 3)
                yield pts, pts, frame
        finally:
            try:
                proc.stdout.close()
            finally:
                proc.wait(timeout=30)

    def _grid_nearest(self, fps: float, start: float, stop: float | None):
        wanted = self.timing.grid(fps, start, stop)
        if not wanted:
            return
        target = 0
        last = None
        for idx, pts, frame in self.frames(start, stop):
            last = (pts, frame)
            while target < len(wanted) and wanted[target][0] <= pts:
                yield wanted[target][0], pts, frame
                target += 1
            if target >= len(wanted):
                return
        while target < len(wanted) and last is not None:
            yield wanted[target][0], last[0], last[1]
            target += 1

    # -- helpers --------------------------------------------------------
    def grab_many(self, times) -> dict[float, np.ndarray]:
        """One decode pass, returning the frame nearest each requested time.

        ``grab`` restarts the decode for every call, so a 21-timestamp sweep
        decodes the clip 21 times (the reason the M2 count sweep stalled).
        This walks the clip once and keeps the frame at/after each timestamp.
        """
        wanted = sorted({float(t) for t in times})
        out: dict[float, np.ndarray] = {}
        if not wanted:
            return out
        j = 0
        for _i, pts, frame in self.frames():
            while j < len(wanted) and pts >= wanted[j]:
                out[wanted[j]] = frame
                j += 1
            if j >= len(wanted):
                break
        return out

    def grab(self, t: float) -> np.ndarray | None:
        """Single frame nearest time t (decodes from the start; deterministic)."""
        idx = self.timing.index_at(t)
        for i, pts, frame in self.frames(max(0.0, self.timing.pts_s[idx] - 1.0)):
            if i == idx or pts >= self.timing.pts_s[idx]:
                return frame
        return None

    def summary(self) -> dict:
        return {
            "file": self.path.name,
            "codec": self.timing.fourcc,
            "size": f"{self.width}x{self.height}",
            "samples": self.timing.sample_count,
            "fps": round(self.timing.fps, 3),
            "duration_s": round(self.timing.duration, 3),
            "gaps": self.timing.gaps(),
        }
