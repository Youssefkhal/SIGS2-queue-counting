"""Person detection + tracking on an ROI crop (§5.3, §5.4).

Two decisions from the plan are encoded here:

* **Crop, then upscale.** A passenger at the far end of the queue is ~40 px
  tall; fed a full 1080p frame, a detector misses them. The detector therefore
  sees only the union of the queue polygons plus a margin, resized so the
  smallest person is at least 30–40 px.
* **Low confidence, let the tracker decide.** A missed person is an error of
  one; a false positive is usually a suitcase or a post, and the tracker
  suppresses a transient within a second. Threshold ≈ 0.25 and no post-hoc
  filtering by conf in the counter.

Boxes are always reported back in **full-frame pixel coordinates**, so callers
never have to remember the crop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class RoiCrop:
    x0: int
    y0: int
    x1: int
    y1: int
    scale: float = 1.0

    @classmethod
    def around(cls, boxes: Iterable, frame_shape, margin: int = 60, min_size: int = 320):
        b = np.asarray(list(boxes), dtype=float)
        h, w = frame_shape[:2]
        x0 = max(0, int(np.floor(b[:, 0].min())) - margin)
        y0 = max(0, int(np.floor(b[:, 1].min())) - margin)
        x1 = min(w, int(np.ceil(b[:, 2].max())) + margin)
        y1 = min(h, int(np.ceil(b[:, 3].max())) + margin)
        if x1 - x0 < min_size:
            pad = (min_size - (x1 - x0)) // 2
            x0, x1 = max(0, x0 - pad), min(w, x1 + pad)
        if y1 - y0 < min_size:
            pad = (min_size - (y1 - y0)) // 2
            y0, y1 = max(0, y0 - pad), min(h, y1 + pad)
        return cls(x0, y0, x1, y1)

    @property
    def size(self) -> tuple[int, int]:
        return self.x1 - self.x0, self.y1 - self.y0

    def apply(self, frame, *, target_width: int | None = None):
        """Return (crop, scale) with the crop upscaled to `target_width` if given."""
        c = frame[self.y0 : self.y1, self.x0 : self.x1]
        scale = 1.0
        if target_width and c.shape[1] > 0:
            scale = target_width / c.shape[1]
            if abs(scale - 1.0) > 0.01:
                c = _resize(c, int(round(c.shape[1] * scale)), int(round(c.shape[0] * scale)))
        return c, scale

    def to_frame(self, boxes: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """Map boxes detected on the crop back to full-frame pixels."""
        b = np.asarray(boxes, dtype=float).reshape(-1, 4).copy()
        if len(b) == 0:
            return b
        b /= scale
        b[:, [0, 2]] += self.x0
        b[:, [1, 3]] += self.y0
        return b


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Bilinear resize with numpy only (keeps this module cv2-free)."""
    if img.shape[1] == w and img.shape[0] == h:
        return img
    ys = np.linspace(0, img.shape[0] - 1, h)
    xs = np.linspace(0, img.shape[1] - 1, w)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, img.shape[0] - 1)
    x1 = np.minimum(x0 + 1, img.shape[1] - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    out = top * (1 - wy) + bot * wy
    return np.clip(out, 0, 255).astype(np.uint8)


class Detector:
    """Ultralytics YOLO wrapper with built-in tracking (ByteTrack / BoT-SORT)."""

    def __init__(
        self,
        weights: str = "yolo26n.pt",
        *,
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 960,
        device: str | None = None,
        tracker: str = "bytetrack.yaml",
        person_class: int = 0,
        half: bool = True,
        verbose: bool = False,
    ):
        try:
            from ultralytics import YOLO
        except Exception as e:  # pragma: no cover - requires the GPU runtime
            raise RuntimeError(
                "ultralytics is not installed. On Colab: !pip install -q ultralytics"
            ) from e

        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.tracker = tracker
        self.person_class = person_class
        self.half = half
        self.verbose = verbose
        self._warmed = False

    def warmup(self) -> None:
        if self._warmed:
            return
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.model.predict(dummy, imgsz=self.imgsz, device=self.device, half=self.half, verbose=False)
        self._warmed = True

    def track_crop(self, crop: np.ndarray, crop_spec: RoiCrop, scale: float = 1.0) -> list[dict]:
        """One frame of the ROI: returns [{track_id, box(full-frame), conf}]."""
        res = self.model.track(
            crop,
            persist=True,
            tracker=self.tracker,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            half=self.half,
            classes=[self.person_class],
            verbose=self.verbose,
        )
        out: list[dict] = []
        if not res:
            return out
        r = res[0]
        if r.boxes is None or len(r.boxes) == 0:
            return out
        xyxy = r.boxes.xyxy.detach().cpu().numpy()
        confs = r.boxes.conf.detach().cpu().numpy()
        ids = r.boxes.id.detach().cpu().numpy() if r.boxes.id is not None else None
        boxes = crop_spec.to_frame(xyxy, scale)
        for i, box in enumerate(boxes):
            out.append(
                {
                    "track_id": int(ids[i]) if ids is not None else None,
                    "box": [float(v) for v in box],
                    "conf": float(confs[i]),
                }
            )
        return out

    def step(self, frame, crop_spec: RoiCrop, *, target_width: int = 1280) -> list[dict]:
        """Convenience: crop, upscale, track, map back."""
        crop, scale = crop_spec.apply(frame, target_width=target_width)
        return self.track_crop(crop, crop_spec, scale)


class StubDetector:
    """Scripted detections, for testing the pipeline without torch.

    `script` maps second -> [[x1, y1, x2, y2], ...] in full-frame pixels; ids are
    assigned by matching to the previous frame's boxes (nearest centre), which
    is enough to exercise tracking, dwell and retirement logic.
    """

    def __init__(self, script: dict, *, conf: float = 0.9):
        self.script = {float(k): v for k, v in script.items()}
        self.conf = conf
        self._last: list[list[float]] = []
        self._ids: list[int] = []
        self._next_id = 1
        self._t = 0.0

    def _scripted(self, t: float) -> list[list[float]]:
        keys = sorted(self.script)
        if not keys:
            return []
        usable = [k for k in keys if k <= t + 1e-9]
        return self.script[usable[-1]] if usable else []

    def step(self, frame, crop_spec, *, target_width: int = 1280) -> list[dict]:
        boxes = self._scripted(self._t)
        out = []
        used = set()
        for b in boxes:
            c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            best, best_d = None, 80.0
            for i, prev in enumerate(self._last):
                if i in used:
                    continue
                pc = np.array([(prev[0] + prev[2]) / 2, (prev[1] + prev[3]) / 2])
                d = float(np.linalg.norm(c - pc))
                if d < best_d:
                    best, best_d = i, d
            if best is None:
                tid = self._next_id
                self._next_id += 1
            else:
                used.add(best)
                tid = self._ids[best]
            out.append({"track_id": tid, "box": [float(v) for v in b], "conf": self.conf})
        self._ids = [d["track_id"] for d in out]
        self._last = [d["box"] for d in out]
        return out

    def at(self, t: float) -> "StubDetector":
        self._t = float(t)
        return self
