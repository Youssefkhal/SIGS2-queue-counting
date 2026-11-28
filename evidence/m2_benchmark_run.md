# M2 benchmark — measured on Colab T4, 27 Nov 2026

Run: `colab/m2_benchmark_train.ipynb`, T4 runtime, repo at `MyDrive/SIGS2/code`
(unzipped), clips staged in `/content/clips`. ROI crop from `calib/rois.json`,
1280 px wide, 40 frames of ch9, `imgsz=960`.

## Detector throughput (measured, printed by the notebook)

| Detector | ms / frame | fps | persons / frame | licence | headroom vs 2×5 fps |
|---|---|---|---|---|---|
| YOLO26n | 82.54 | 12.1 | 25.25 | AGPL-3.0 | ×1.2 |
| YOLO26s | 51.83 | 19.3 | 20.38 | AGPL-3.0 | ×1.9 |
| RT-DETR-L | 91.14 | 11.0 | 33.33 | Apache-2.0 | ×1.1 |

Caveats:

- **YOLO26n slower than YOLO26s is not plausible** (82.5 vs 51.8 ms). It is the
  first candidate measured, so CUDA/library initialisation is very likely inside
  its timing. Re-run with a longer warmup before treating these as final.
- `persons/frame` is the mean detection count per crop, not an accuracy number.
- These are 40-frame measurements, not the plan's ~200-frame benchmark.

## Zero-shot count sweep

**Did not complete.** The cell ran for ~9 minutes without printing a single
`zero-shot count inside polygon` line and was interrupted. Nothing was written to
`reports/m2_zero_shot_counts.json`, so there are **no zero-shot counts** to
report from this run. Re-running that one cell (after the repo/clips cells) is the
next step; it needs no new setup.

## Consequence for M3

Until the zero-shot sweep finishes, there is no zero-shot baseline for M3 to
beat, and no MAE (the ground-truth CSV is still unfilled — that is the client's
hand-count task).
