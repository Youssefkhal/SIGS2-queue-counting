# People inside each polygon — YOLO26n, 1 Hz

Run: Colab T4, 27 Nov 2026. Input: the four H.264 clips in `/content/clips`,
1 frame per second over the full 600 s. Detector: **YOLO26n** (zero-shot),
`imgsz=960`, `conf=0.25`, class "person" only, ROI cropped and upscaled to
1280 px wide. A detection counts when its **foot point** (bottom-centre of the
box) falls inside that camera's polygon from `calib/rois.json` (the four-camera
redraw). No tracking, no smoothing — this is a raw per-frame head-count.

| camera | frames | mean | median | min | max | wall time |
|---|---|---|---|---|---|---|
| ch9 | 600 | **9.19** | 9 | 3 | 14 | 218 s |
| ch10 | 599 | **3.96** | 4 | 0 | 9 | 201 s |
| ch11 | 600 | **3.20** | 3 | 0 | 6 | 198 s |
| ch12 | 600 | **2.63** | 3 | 0 | 6 | 172 s |

Every-30-s counts (one row per camera, 20 samples):

```
ch9   12 10 10 10  9  9  7 10  9 11 10  8  7 11  9  8  8  8  9 10
ch10   2  4  3  3  3  6  4  7  7  6  8  5  2  2  1  6  2  3  5  3
ch11   4  3  2  3  3  6  2  3  4  3  3  3  4  2  1  2  4  2  5  5
ch12   3  4  4  4  4  5  4  1  0  1  2  3  2  2  4  2  4  3  3  3
```

Files on Drive: `MyDrive/SIGS2/reports/polygon_counts4/`
(`counts_ch9.csv` … `counts_ch12.csv`, `summary.json`).

## Read this before using the numbers

- **They are not reconciled across cameras.** The same physical queue reads
  ~9 (ch9), ~4 (ch10), ~3 (ch11), ~2.6 (ch12). That spread is either the
  polygons covering different stretches of the lane, or the small far-end
  people being missed in the oblique views — not a settled count. Fusion (M4)
  is what resolves it, and that needs homographies.
- **Zero-shot, unfiltered.** Staff standing inside a polygon are counted
  (open question Q2). No dwell or hysteresis, so a detection blip is a count.
- **Per-frame, not unique people.** This is "how many are there at time t",
  not "how many passed through".
- Polygon choice matters a lot: the earlier run with the *draft* polygons
  (ch9 224 k px², ch11 176 k px²) gave ch9 mean 12.4 and ch11 5.9 on the same
  detector and clips. The redraw is tighter and moved ch11 to the right lane.
- ch10 has 599 samples (its two 120 ms PTS gaps), as expected.
- Accuracy is **unverified** — no hand counts exist yet (`gt/counts_template.csv`).
