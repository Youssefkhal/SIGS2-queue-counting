# M1 evidence — what was measured, not assumed

Session date: 27 November 2026. Machine: i5-9500, 6 cores, 7.8 GB RAM, no GPU.
Everything below was produced here; nothing is copied from the plan.

## 1 · Container facts (reproduced independently)

Method: ISO-BMFF `stts` expansion in `tools/probe_mp4.py` (now shared with
`src/io/mp4.py`). No ffprobe, no decode.

| Clip | Codec | Size | Samples | Duration | fps | Gaps |
|---|---|---|---|---|---|---|
| ch9 | hvc1 | 1920×1080 | 15 000 | 600.000 s | 25.0 | — |
| ch10 | hvc1 | 1920×1080 | **14 960** | **598.640 s** | 25.0 | **2 × +120 ms** |
| ch11 | hvc1 | 1920×1080 | 15 000 | 600.000 s | 25.0 | — |
| ch12 | hvc1 | 1920×1080 | 15 000 | 600.000 s | 25.0 | — |

ch10's gaps: after sample 14 885 (**595.40 s**) and after sample 14 909
(**596.48 s**), each a 160 ms frame interval instead of 40 ms.

This reproduces the plan's claim (it said 595.4 s and ~596.5 s; the second is
596.48 s here). The practical consequence is unchanged: **never align ch10 by
frame index** — it is 40 frames short, up to 1.6 s of drift.

The H.264 copies in `Playable/` carry the same sample counts and the same two
gaps, so the review copies are safe to use for timing checks.

## 2 · Time base, read off the burned-in OSD

Method: `tools/osd_check.py` extracts the top-right OSD strip at t = 10, 300 and
595 s from all four clips and stacks them. The images are the evidence:

- `.work/osd/osd_t010.png`
- `.work/osd/osd_t300.png`
- `.work/osd/osd_t595.png`

| Seek | ch9 | ch10 | ch11 | ch12 | ch10 offset |
|---|---|---|---|---|---|
| +10 s | 08:52:59 | **08:53:00** | 08:52:59 | 08:52:59 | +1.00 s |
| +300 s | 08:57:49 | **08:57:50** | 08:57:49 | 08:57:49 | +1.00 s |
| +595 s | 09:02:44 | **09:02:45** | 09:02:44 | 09:02:44 | +1.00 s |

Constant at the start, middle and end: **no drift**, so the offset is a single
number per camera and no clock recovery is needed. Recorded in
`calib/timebase.yaml`.

## 3 · PTS reader throughput

Method: `src/io/frames.py` decodes through ffmpeg's `select` filter so only every
fifth frame is decoded, pairs each with its container PTS, and yields at 5 fps.

| Clip | Grid frames | Wall time | Real-time factor |
|---|---|---|---|
| ch9 (600 s) | 3 000 | 65.0 s | **9.2×** |
| ch10 (598.6 s) | 2 992 | 64.8 s | **9.2×** |

A naive implementation that decoded all 25 fps and discarded four in five took
161 s for the same work — the `select` filter is the whole difference. On the
T4, hardware HEVC decode makes this a non-issue; the number matters because it
is the **software fallback** the plan's performance budget assumes (3–4×).

## 4 · Geometry

Draft polygons drawn on 1080p frames at t = 300 s and checked at t = 60/330 s
across the clip: `calib/rois.json` (status **DRAFT**), previews in
`.work/roi/ch9_draft.png`, `.work/roi/ch11_draft.png`, plus 21-timestamp sheets
in `out/gt/`.

The screenshot frame in `Camera_Assistance.docx` is 1329×683, aspect 1.946; the
video is 1920×1080, aspect 1.778. **They are not the same frame and do not map by
uniform scale** — the plan's screenshot bounding boxes were used only to identify
which lane the client meant, never copied into the pipeline. `tools/roi_tool.py
--box` can project them for comparison, and the result lands on the right lane
but on the wrong people, which is exactly why polygons are drawn on video frames.

## 5 · Code verification

`python -m unittest discover -s tests` → **24 tests, OK**.

Covered: container timing and the 5 fps grid, point-in-polygon, dwell,
hysteresis at the polygon edge, passer-by rejection, track confirmation and
time-based retirement, Hungarian vs greedy assignment, cross-camera association
(gate, time overlap, duplicate rate), median smoothing with a dead band,
conservation crossings and drift, homography recovery of a known projective
map, and the YAML fallback parser.

An end-to-end run with a scripted detector (no GPU) exercised decode → ROI crop
→ tracker → zone rules → 1 Hz CSV: the count rose to 1 while the scripted person
stood inside the polygon and **fell back to 0** after they left. That test caught
a real bug — retired tracks kept counting because zone state was never dropped —
now fixed by `QueueZone.retain()`.

## 6 · What is *not* verified here

| Item | Why | Where it gets verified |
|---|---|---|
| Any detector's accuracy or fps | no GPU, no torch on this machine | `colab/m2_benchmark_train.ipynb` |
| Tracking on real detections | needs the model | M2/M3 notebooks |
| Identity fusion | no homographies yet (M1 field work) | after `calib/homographies.json` |
| Count accuracy | needs the 21 hand counts | after `out/gt/counts_template.csv` |
| Polygon correctness | needs client sign-off (Q1) | pilot review |

Nothing in this file should be read as a claim about counting accuracy. It is a
claim about the data, the clock and the plumbing.
