# RUNBOOK — what runs where, and what only you can do

This file is the honest split between mechanical work (done, or scripted) and
work that needs a human or a GPU this machine does not have.

## What is already done and verified

| Item | Evidence |
|---|---|
| Container facts (frame counts, fps, PTS gaps) | `reports/container_probe.json`, reproduced from `stts` expansion |
| Time base, ch10 = +1.00 s, no drift | `.work/osd/osd_t010/300/595.png` — OSD read at three seek times |
| PTS reader decodes 5 fps grid, keeps gaps | 3 000 frames / 600 s at 9.2× real time on this 6-core CPU |
| Zone rules (dwell, hysteresis), lifecycle, Hungarian, smoothing, rows, conservation | 40 unit tests, `python -m unittest discover -s tests` |
| End-to-end plumbing on real video | stub-detector run produced a correct rise and fall in `counts.csv` |
| Draft polygons for ch9 and ch11 | `calib/rois.json` + `out/gt/*_sheet_*.png` |
| Ground-truth annotation sheets for 21 timestamps | `out/gt/`, plus `counts_template.csv` to fill |

## What I cannot do, and why

1. **Drive Colab.** There is no browser tool in this session, so I cannot open
   Colab, pick a T4 runtime, or run a cell. Everything GPU-shaped is a notebook
   you run.
2. **Run on a GPU.** This machine has no GPU and no torch/ultralytics, so no
   detector has ever been executed here. The first YOLO inference will be yours.
3. **Count people.** The ground truth is 21 human counts; a machine producing
   its own ground truth is not an evaluation.

Everything else below is either scripted already or a short, specific action.

---

## Step 1 · Put the material on Drive (10 min, one-off)

Create this layout in `MyDrive/SIGS2/`:

```
SIGS2/
  code/            <- this repo folder (src/, configs/, calib/, tools/)
  playable/        <- the four H.264 clips from Playable/
  gt/              <- counts_template.csv after you fill it
  dataset/         <- created by the M2 notebook's bootstrap cell
  weights/         <- created by fine-tuning
```

Upload the repo zipped if the web UI is slow — the notebook copies it to
`/content/sigs2` either way.

## Step 2 · M1 — geometry and time base (15 min)

`colab/m1_setup_geometry.ipynb`, T4 runtime, `Run all`. It re-derives the time
base from the OSD and lets you redraw the polygons. Compare its OSD strip with
`.work/osd/osd_t300.png`: ch10 must read one second ahead.

Stop and check: the polygon preview must cover the whole lane and none of the
neighbouring one.

## Step 3 · M2 — benchmark, first curve (30 min + one hand-counting session)

`colab/m2_benchmark_train.ipynb`.

- cells 6–7 give you fps per detector and a zero-shot count curve;
- without hand counts, the MAE cell prints nothing — that is deliberate.

**Your part:** `out/gt/*_sheet_*.png` hold the 21 frames with the polygon drawn
on. Count the passengers whose feet are inside the green outline, per camera,
and type them into `out/gt/counts_template.csv` (`n_ch9`, `n_ch11` columns;
`adjudicated` when you have a reconciled total). Upload that CSV to
`MyDrive/SIGS2/gt/`. Expect 45–90 minutes for 21 timestamps × 2 cameras.

Send back: the printed benchmark table and the MAE line.

## Step 4 · M3 — the pipeline on real detections

`colab/m3_run_and_evaluate.ipynb`. Runs `src/count.py` over both clips, scores
against your CSV, plots the curve, and writes a 60 s pilot video to Drive.

Watch for `realtime_factor` in the run summary: below 1.0 means the pipeline is
slower than the video, which is the first thing to know about the free tier.

Send back: `reports/evaluation_ch9.md` and the printed summary.

### Per-row counts (now part of the CLI)

Every published second in `counts.csv` and `messages.jsonl` carries `n_total`
and `n_per_row`; `counts_<cam>.json` holds the same series per camera
(`n_per_row_1hz`). The M3 pilot overlay colours each person by row and prints
`r0=… r1=…` beside the total.

- Rows are clusters of the confirmed queue identities along the lane axis; the
  split gap is `rows.gap_m` in `configs/thresholds.yaml` (default 1.2 m).
- The total and the partition come from the same track list, so someone walking
  from one row to another is still counted once.
- Row labels are positional (0 is the back of the lane on the chosen axis) and
  are recomputed each frame; they can shift when a row empties. They are not
  stable physical row identities.
- Until `calib/homographies.json` exists there are no floor metres. In image
  space the code divides each person's along-lane offset by `box height /
  1.65 m` to approximate a local metre scale. Output says `row_units: "m_est"`;
  it is an estimate, not a floor-plane measurement.
- In a multi-camera `--mode single` run, `n` is the per-camera median and
  `n_per_row` is the reference camera (the first `--cams` entry);
  `rows_match_total` says whether they agree. Per-camera rows are in
  `counts_<cam>.json`.

## Step 5 · M4 — floor-plane registration (the blocker for fusion)

Identity fusion needs a homography per camera. This is field work I cannot do
from files alone, because it needs point correspondences you can see:

1. Pick 7–10 control points visible in **both** cameras — barrier post bases,
   floor tile corners, turnstile corners, the yellow decals.
2. For each camera, note the pixel coordinates of those points (zoom with
   `python tools/zoom.py --cam ch9 --crop 600,300,1100,800 --zoom 3 --grid`).
3. Choose a floor plan: metres, origin at the turnstile bank, x along the rail.
4. Fit and check in Python:

```python
from src.geom.homography import calibrate
cal = calibrate("ch9", image_pts, floor_pts)   # raises if RMS >= 8 px
cal.to_dict()
```

5. Save `{"ch9": {...}, "ch11": {...}}` to `calib/homographies.json`. Then
   `python -m src.count --mode fused` becomes available.

Until that file exists, `--mode fused` exits with an explanation instead of
averaging per-camera counts — averaging is the failure mode the plan is built to
avoid.

## Step 6 · Fine-tuning (M2's second half, after Step 3)

In the M2 notebook: run the **bootstrap** cell, download `dataset/images`, and
correct the boxes in CVAT or Label Studio (300–500 frames is the plan's budget).
Re-upload `images/` and `labels/`, then run the **train** cell — 60 epochs at
960 px, batch 8, on the T4. Weights land in `MyDrive/SIGS2/weights/`.

Training on uncorrected bootstrap labels teaches the model its own mistakes; the
cell says so and it is worth repeating to yourself before burning an hour of GPU.

---

## Open questions still blocking sign-off

These are the client's decisions, not engineering defaults (plan §11):

- **Q1** exact extent of the queue — the polygons in `calib/rois.json` are
  **DRAFT** and must be signed off; every number before that is provisional.
- **Q2** do uniformed staff count? (ch11's polygon contains an officer.)
- **Q3** occupancy, throughput, or both — occupancy is implemented.
- **Q4** "real time" = 1 Hz, p95 < 1 s — implemented as 1 Hz output.
- **Q5** production cameras / RTSP — `--source` is files today.
- **Q6** accuracy target — MAE ≤ 3 or ≤ 10 % is the working assumption.
- **Q7** demo vs deployable service.
- **Q8** privacy/retention — counts only, no crops retained.

## Failure modes worth knowing before you start

- **Reading video off Drive during a run** turns minutes into tens of minutes.
  The notebooks copy to `/content/clips` first; keep it that way.
- **A Colab session dies.** State is written to Drive at the end of each stage;
  re-running a stage is cheaper than recovering a lost one.
- **`--max-seconds 60`** exists so you can pilot in a minute instead of ten.
- **Detector weights** default to `yolo26n.pt`; if that name is not yet published
  on the runtime, the first cell fails loudly rather than silently substituting
  a different model.
