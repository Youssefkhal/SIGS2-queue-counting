# SIGS2 — multi-camera queue counting

Count the people standing in one airport queue (the client's blue outline) from
fixed cameras, in real time, without counting the same person twice when two
cameras see them.

**Status:** the measurement layer is built and verified; the GPU layers are
written and ready to run. The counting number itself does not exist yet — it
needs a GPU session and 21 hand counts. Read [RUNBOOK.md](RUNBOOK.md) for the
split between what is done and what needs you.

## Layout

```
configs/      cameras.yaml, thresholds.yaml
calib/        timebase.yaml (verified), rois.json (DRAFT polygons)
src/config.py            YAML loading with a no-dependency fallback
src/io/mp4.py            stts expansion — exact per-sample PTS, gaps
src/io/frames.py         PTS-driven decode, 5 fps grid, gap-preserving
src/geom/zones.py        polygon membership, dwell, hysteresis
src/geom/rows.py         row clustering along the lane, per-row counts
src/geom/homography.py   DLT floor-plane registration + RMS gate
src/track/lifecycle.py   confirmation, time-based retirement, tracklets
src/fuse/associate.py    Hungarian cross-camera association, global IDs
src/fuse/smooth.py       median-of-5 with a dead band
src/fuse/conservation.py entries/exits vs occupancy drift check
src/detect/detector.py   ROI crop + upscale + YOLO/ByteTrack wrapper
src/count.py             CLI entry point
tools/                   probe_mp4, osd_check, roi_tool, zoom, gt_sheet, evaluate
colab/                   notebooks: m1 setup, m2 benchmark+train, m3 run+eval
tests/                   40 unit tests, no GPU required
reports/                 m1_evidence.md (measured facts), per_row_counts.md
out/gt/                  annotation sheets + counts_template.csv
```

## Quickstart

```bash
# unit tests — no GPU, no torch
python -m unittest discover -s tests -v

# container facts for any clip
python tools/probe_mp4.py "B-9-10/*.mp4"

# verify the OSD clock offset (needs ffmpeg)
python tools/osd_check.py --times 10 300 595

# annotation sheets for the 21 evaluation timestamps
python tools/gt_sheet.py --cams ch9 ch11

# local hand-count review page (Pillow required; source images stay local)
python tools/prepare_gt_review.py
# open out/gt/review_local/annotation_review.html and download a draft CSV

# the pipeline (needs a GPU runtime and ultralytics)
python -m src.count --cams ch9 ch11 --fps 5 --out out/run --max-seconds 60
```

`ffmpeg` is not installed system-wide here; the tools fall back to a static
build at `.tools/ffmpeg` (install with
`pip install --target .tools/ffmpeg imageio-ffmpeg`).

## Design in one paragraph

Detection is not counting. Each camera produces tracklets — identities with a
foot point, not per-frame boxes — and those tracklets are projected onto a
shared floor plan where the same person from two views is one identity. A person
counts only if their foot point has been inside the queue polygon for 0.5 s,
with a hysteresis band so someone standing on the painted edge does not flicker.
The published number is a median of the last five seconds with a ±1 dead band,
and a conservation check compares it against entries minus exits as an
independent audit. Counting per camera and averaging is explicitly rejected: the
duplication is systematic, so averaging keeps the bias.

## Licence

Ultralytics YOLO is **AGPL-3.0** — a client decision at M0, not a technical one.
RT-DETR and RTMDet (Apache-2.0) are benchmarked alongside it and are drop-in.
