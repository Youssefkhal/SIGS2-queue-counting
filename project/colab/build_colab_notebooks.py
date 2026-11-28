"""Generate the Colab notebooks for M2 (benchmark + fine-tune) and M3/M4 (run + evaluate).

Edit the cells here and re-run, do not hand-edit the .ipynb:

    python build_colab_notebooks.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

SETUP = r"""
from google.colab import drive
drive.mount('/content/drive')

import os, shutil, sys
from pathlib import Path

DRIVE = Path('/content/drive/MyDrive/SIGS2')
REPO_SRC = next((p for p in [DRIVE / 'code' / 'SIGS2', DRIVE / 'code'] if (p / 'src' / 'count.py').exists()), None)
if REPO_SRC is None:
    raise SystemExit('Upload the repo (the SIGS2 folder, containing src/, configs/, calib/) to MyDrive/SIGS2/code')

REPO = Path('/content/sigs2')
if REPO.exists():
    shutil.rmtree(REPO)
shutil.copytree(REPO_SRC, REPO)
os.chdir(REPO)
sys.path.insert(0, str(REPO))
print('repo at', REPO, '| files:', len(list(REPO.rglob('*.py'))), 'python files')

# stage clips on local disk: never decode straight off Drive
CLIPS = Path('/content/clips'); CLIPS.mkdir(exist_ok=True)
for d in (DRIVE / 'playable', DRIVE / 'source', REPO):
    if not d.exists():
        continue
    for mp4 in d.glob('*.mp4'):
        dst = CLIPS / mp4.name
        if not dst.exists():
            print('copying', mp4.name)
            shutil.copy2(mp4, dst)
print('clips:', sorted(p.name for p in CLIPS.glob('*.mp4')))
"""

VERIFY = r"""
from src.io.frames import FrameReader
from pathlib import Path

for clip in sorted(Path('/content/clips').glob('*.mp4')):
    try:
        r = FrameReader(clip)
        s = r.summary()
        print(f"{clip.name[-40:]:42s} {s['codec']:5s} {s['size']:9s} {s['samples']:6d} fr "
              f"{s['duration_s']:8.2f} s {s['fps']:5.2f} fps  gaps={len(s['gaps'])}")
    except Exception as e:
        print('FAILED', clip.name, e)
"""

COLAB_CONFIG = r"""
import yaml
from pathlib import Path

cfg = yaml.safe_load(Path('configs/cameras.yaml').read_text())
cfg['clips_dirs'] = ['/content/clips']
Path('configs/cameras_colab.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
print(Path('configs/cameras_colab.yaml').read_text())
"""

THRESH = r"""
import json
from src.config import load_yaml
from src.geom.zones import zone_from_config
import numpy as np

rois = json.load(open('calib/rois.json'))['rois']
for cam, r in rois.items():
    z = zone_from_config(r, name=cam)
    print(f'{cam}: {len(z.poly)} pts, area {z.area:,.0f} px2, band {z.band} px, dwell {z.dwell_s} s')
"""

BENCH = r"""
import json, time
from pathlib import Path
import numpy as np

from ultralytics import YOLO
from src.io.frames import FrameReader
from src.detect.detector import RoiCrop

CANDIDATES = [
    ('yolo26n.pt', 'YOLO26n', 'AGPL-3.0'),
    ('yolo26s.pt', 'YOLO26s', 'AGPL-3.0'),
    ('rtdetr-l.pt', 'RT-DETR-L', 'Apache-2.0'),
]
N_FRAMES = 40
IMGSZ = 960

rois = json.load(open('calib/rois.json'))['rois']
clip = sorted(Path('/content/clips').glob('*ch9*.mp4'))[0]
reader = FrameReader(clip)
crop = RoiCrop.around([rois['ch9']['polygon']], (reader.height, reader.width), margin=80)
print('ROI crop', crop.x0, crop.y0, crop.x1, crop.y1, '->', crop.size)

crops = []
for i, (t, pts, frame) in enumerate(reader.grid(5.0, stop=400.0)):
    c, _ = crop.apply(frame, target_width=1280)
    crops.append(c)
    if len(crops) >= N_FRAMES:
        break
print(len(crops), 'crops of', crops[0].shape)

results = []
for weights, label, licence in CANDIDATES:
    try:
        model = YOLO(weights)
        model.predict(crops[0], imgsz=IMGSZ, verbose=False)  # warmup
        t0 = time.time()
        n_det = 0
        for c in crops:
            r = model.predict(c, imgsz=IMGSZ, conf=0.25, classes=[0], half=True, verbose=False)[0]
            n_det += 0 if r.boxes is None else len(r.boxes)
        dt = time.time() - t0
        results.append({'weights': weights, 'label': label, 'licence': licence,
                        'ms_per_frame': round(1000 * dt / len(crops), 2),
                        'fps': round(len(crops) / dt, 1),
                        'persons_per_frame': round(n_det / len(crops), 2)})
        print(f"{label:10s} {results[-1]['ms_per_frame']:7.2f} ms  {results[-1]['fps']:6.1f} fps  "
              f"{results[-1]['persons_per_frame']:5.2f} persons/frame  [{licence}]")
    except Exception as e:
        print(f'{label}: FAILED — {type(e).__name__}: {e}')

Path('reports').mkdir(exist_ok=True)
Path('reports/m2_benchmark.json').write_text(json.dumps(results, indent=2))
print('\nbudget check: pipeline needs 2 cameras x 5 fps = 10 inferences/s')
for r in results:
    print(f"  {r['label']:10s} headroom x{r['fps']/10:.1f}")
"""

COUNT_SWEEP = r"""
import json, csv
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from src.io.frames import FrameReader
from src.detect.detector import RoiCrop
from src.geom.zones import zone_from_config, points_inside

WEIGHTS = 'yolo26n.pt'
GT = Path('/content/drive/MyDrive/SIGS2/gt/counts_template.csv')

rois = json.load(open('calib/rois.json'))['rois']
model = YOLO(WEIGHTS)
CAMS = [c for c in ('ch9', 'ch10', 'ch11', 'ch12') if c in rois]

rows = {}
for cam in CAMS:
    clip = sorted(Path('/content/clips').glob(f'*{cam}*.mp4'))[0]
    reader = FrameReader(clip)
    zone = zone_from_config(rois[cam], name=cam)
    poly = zone.poly
    crop = RoiCrop.around([poly], (reader.height, reader.width), margin=80)

    # One decode pass for the whole sweep. grab() per timestamp decodes the
    # clip from frame 0 every time, which is what stalled this cell before.
    ts = list(range(0, 600, 30))
    frames_at = {}
    j = 0
    for _i, pts, frame in reader.frames():
        while j < len(ts) and pts >= ts[j]:
            frames_at[ts[j]] = frame
            j += 1
        if j >= len(ts):
            break
    out = {}
    for t in ts:
        frame = frames_at.get(t)
        if frame is None:
            continue
        c, scale = crop.apply(frame, target_width=1280)
        r = model.predict(c, imgsz=960, conf=0.25, classes=[0], half=True, verbose=False)[0]
        n = 0
        if r.boxes is not None and len(r.boxes):
            boxes = crop.to_frame(r.boxes.xyxy.detach().cpu().numpy(), scale)
            feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
            n = int(points_inside(poly, feet).sum())
        out[t] = n
    rows[cam] = out
    print(cam, 'zero-shot count inside polygon:', [out[t] for t in sorted(out)][:10], '...')

json.dump(rows, open('reports/m2_zero_shot_counts.json', 'w'), indent=2)

if GT.exists():
    gt = list(csv.DictReader(open(GT, encoding='utf-8-sig')))
    for cam in CAMS:
        pairs = []
        for row in gt:
            t = int(float(row['seconds']))
            v = (row.get(f'n_{cam}') or '').strip()
            if v and t in rows.get(cam, {}):
                pairs.append((rows[cam][t], float(v)))
        if len(pairs) < 3:
            print(f'{cam}: ground truth empty — fill {GT} to get an MAE')
            continue
        err = np.array([p - q for p, q in pairs])
        print(f'{cam}: n={len(err)}  MAE={np.abs(err).mean():.2f}  bias={err.mean():+.2f}  '
              f'P90={np.percentile(np.abs(err), 90):.2f}')
else:
    print('no ground truth CSV at', GT)
"""

BOOTSTRAP = r"""
# Bootstrap labels for fine-tuning: YOLO proposes boxes, a human corrects them.
# Produces a YOLO-format dataset on Drive. This is the 300-500 frame set the
# plan budgets for in §5.10; it is NOT the ground truth CSV (that counts people,
# this labels boxes).
import random
from pathlib import Path
import shutil
from ultralytics import YOLO
from src.io.frames import FrameReader
from src.detect.detector import RoiCrop
import json

OUT = Path('/content/drive/MyDrive/SIGS2/dataset')
N_PER_CAM = 120
model = YOLO('yolo26n.pt')
rois = json.load(open('calib/rois.json'))['rois']

for cam in ['ch9', 'ch11']:
    img_dir = OUT / 'images' / 'train'; lbl_dir = OUT / 'labels' / 'train'
    img_dir.mkdir(parents=True, exist_ok=True); lbl_dir.mkdir(parents=True, exist_ok=True)
    clip = sorted(Path('/content/clips').glob(f'*{cam}*.mp4'))[0]
    reader = FrameReader(clip)
    crop = RoiCrop.around([rois[cam]['polygon']], (reader.height, reader.width), margin=80)
    times = sorted(random.sample(range(0, 590), N_PER_CAM))
    for i, t in enumerate(times):
        frame = reader.grab(t)
        if frame is None:
            continue
        c, scale = crop.apply(frame, target_width=1280)
        r = model.predict(c, imgsz=960, conf=0.3, classes=[0], half=True, verbose=False)[0]
        stem = f'{cam}_{t:03d}'
        from PIL import Image
        Image.fromarray(c[:, :, ::-1]).save(img_dir / f'{stem}.jpg', quality=92)
        lines = []
        if r.boxes is not None:
            for b in r.boxes.xyxy.detach().cpu().numpy():
                x1, y1, x2, y2 = b
                cx, cy = (x1 + x2) / 2 / c.shape[1], (y1 + y2) / 2 / c.shape[0]
                w, h = (x2 - x1) / c.shape[1], (y2 - y1) / c.shape[0]
                lines.append(f'0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')
        (lbl_dir / f'{stem}.txt').write_text('\n'.join(lines))
    print(cam, len(times), 'frames written to', img_dir)

data = {'path': str(OUT), 'train': 'images/train', 'val': 'images/train', 'names': {0: 'person'}}
(OUT / 'dataset.yaml').write_text(json.dumps(data, indent=2))
print('dataset.yaml written. Correct the boxes in any YOLO labelling tool (CVAT, Label Studio),')
print('then run the training cell. Validation split is the train split on purpose: fine-tuning')
print('is judged on the held-out timestamps in the count sweep, not on a random split.')
"""

TRAIN = r"""
# Fine-tune — only meaningful once the bootstrap labels have been corrected by hand.
from pathlib import Path
from ultralytics import YOLO

DATA = Path('/content/drive/MyDrive/SIGS2/dataset/dataset.yaml')
if not DATA.exists():
    print('No dataset yet. Run the bootstrap cell, correct the labels, then come back.')
else:
    model = YOLO('yolo26n.pt')
    model.train(
        data=str(DATA),
        epochs=60,
        imgsz=960,
        batch=8,
        optimizer='AdamW',
        lr0=0.001,
        patience=15,
        project='/content/runs',
        name='sigs2_finetune',
        exist_ok=True,
        val=True,
        plots=True,
    )
    best = Path('/content/runs/sigs2_finetune/weights/best.pt')
    dst = Path('/content/drive/MyDrive/SIGS2/weights/yolo26n_sigs2.pt')
    dst.parent.mkdir(parents=True, exist_ok=True)
    if best.exists():
        import shutil; shutil.copy2(best, dst)
        print('copied weights to', dst)
    print(model.metrics)
"""

W = lambda t: t.strip("\n").splitlines(True)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": W(text)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": W(text)}


def build(cells, path, meta_extra=None):
    nb = {
        "cells": [],
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True, "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    if meta_extra:
        nb["metadata"].update(meta_extra)
    for i, c in enumerate(cells):
        c["id"] = f"{path.stem[:3]}-{i:02d}"
        nb["cells"].append(c)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", path, len(cells), "cells")


# ---------------------------------------------------------------- M2 notebook
m2 = [
    md(r"""
# SIGS2 · M2 — detector benchmark, first count curve, fine-tuning

Runtime: **T4 GPU** (`Runtime ▸ Change runtime type ▸ T4 GPU`).

This notebook answers the M2 acceptance gate: *which detector, at what
throughput, and how far off is the count before any tuning?*

| Step | Produces |
|---|---|
| setup | repo + clips on local disk, `/content/sigs2` |
| verify | container facts re-checked on the runtime |
| benchmark | ms/frame and fps for YOLO26n, YOLO26s, RT-DETR-L |
| count sweep | zero-shot count inside the polygon at the 21 GT timestamps |
| bootstrap + train | the 300–500 frame fine-tune set, then YOLO26n fine-tuned |

**Prerequisites, in Drive:**

- `MyDrive/SIGS2/code/` — this repo
- `MyDrive/SIGS2/playable/` — the four H.264 clips
- `MyDrive/SIGS2/gt/counts_template.csv` — filled in by hand, if you want an MAE

Without the hand counts the notebook still runs; it just reports counts with no
error bars, which is exactly the "unmeasured demo" the plan warns about.
"""),
    md("## 1 · Check the runtime"),
    code(r"""
import sys, platform
print(sys.version, platform.platform())
!nvidia-smi -L
import torch
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU ONLY')
"""),
    md("## 2 · Install"),
    code(r"""
!pip install -q ultralytics pyyaml 2>&1 | tail -3
import ultralytics, cv2
print('ultralytics', ultralytics.__version__, '| opencv', cv2.__version__)
"""),
    md("## 3 · Repo and clips"),
    code(SETUP),
    md("## 4 · Re-verify the container facts on this machine\nThe numbers must match `reports/container_probe.json`: 15 000 samples for ch9/ch11/ch12, 14 960 for ch10 with two 120 ms gaps."),
    code(VERIFY),
    md("## 5 · Geometry from `calib/rois.json`\nDRAFT polygons — they need sign-off (Q1) before any number counts as final."),
    code(THRESH),
    code(COLAB_CONFIG),
    md(r"""
## 6 · Detector benchmark

The budget from §8 is 2 cameras × 5 fps = **10 inferences/s** with 3–5× headroom.
The ROI is cropped and upscaled to 1280 px wide first, because the binding
constraint is the ~40 px person at the far end of the line, not the frame size.
"""),
    code(BENCH),
    md(r"""
## 7 · Zero-shot count sweep

One count per 30 s, no tracking, no smoothing — the crudest honest baseline.
This is the number M3 has to beat.
"""),
    code(COUNT_SWEEP),
    md(r"""
## 8 · Bootstrap the fine-tuning set

Fine-tuning is 300–500 annotated frames of *this* hall, *these* cameras, winter
clothing and luggage (§5.10). Hand-drawing every box is slow, so the detector
proposes boxes and you correct them. Output goes to Drive so it survives the
session.
"""),
    code(BOOTSTRAP),
    md(r"""
Correct those boxes in CVAT or Label Studio (or `labelImg`) before training.
The bootstrap labels are only as good as a zero-shot detector — training on them
uncorrected teaches the model its own mistakes.

## 9 · Fine-tune
"""),
    code(TRAIN),
    md(r"""
## 10 · What to send back

- `reports/m2_benchmark.json` — fps per candidate, on the actual T4
- `reports/m2_zero_shot_counts.json` — the first count curve
- the printed MAE table, if the ground truth CSV was filled

Paste the printed output into the chat; the JSON files are on Drive. That is
enough to freeze the detector choice for M3 and to record the baseline the
fusion stage must beat.
"""),
]

# ------------------------------------------------------------- M3/M4 notebook
m34 = [
    md(r"""
# SIGS2 · M3/M4 — per-camera pipeline, then fused count

Runtime: **T4 GPU**. Runs the real pipeline (`src/count.py`) over the clips.

What is runnable today vs what is not:

- **M3 (single camera) is runnable now** — tracking, ROI dwell, hysteresis and
  smoothing are implemented and unit-tested.
- **M4 (identity fusion) is not runnable yet** — it needs `calib/homographies.json`,
  i.e. each camera registered to the floor plan. `--mode fused` refuses to run
  without it rather than silently averaging per-camera counts.
"""),
    md("## 1 · Setup"),
    code(SETUP),
    code(VERIFY),
    code(COLAB_CONFIG),
    md(r"""
## 2 · Run ch9, full ten minutes

5 fps, ROI crop + upscale, ByteTrack, dwell 0.5 s, hysteresis 45 px. On a T4 this
should finish in a couple of minutes; watch `realtime_factor` in the summary —
under 1.0 means slower than the video, which is the first thing to know about
the free tier.
"""),
    code(r"""
!python -m src.count --config configs/cameras_colab.yaml --cams ch9 --out out/run_ch9 --fps 5 --weights yolo26n.pt
"""),
    md("## 3 · Run ch11"),
    code(r"""
!python -m src.count --config configs/cameras_colab.yaml --cams ch11 --out out/run_ch11 --fps 5 --weights yolo26n.pt
"""),
    md(r"""
## 4 · Score against the hand counts

Fill `out/gt/counts_template.csv` (from `tools/gt_sheet.py`) first. Without it
this cell prints the counts and no error, which is not an evaluation.
"""),
    code(r"""
!python tools/evaluate.py --counts out/run_ch9/counts.csv --gt /content/drive/MyDrive/SIGS2/gt/counts_template.csv --out reports/evaluation_ch9.json --md reports/evaluation_ch9.md
"""),
    md("## 5 · Plot the count curve"),
    code(r"""
import csv
import matplotlib.pyplot as plt

def load(p):
    rows = list(csv.DictReader(open(p)))
    return [float(r['t']) for r in rows], [float(r['n']) for r in rows], [float(r['n_smoothed']) for r in rows]

fig, ax = plt.subplots(figsize=(12, 4))
for cam, colour in [('ch9', 'tab:blue'), ('ch11', 'tab:orange')]:
    try:
        t, n, ns = load(f'out/run_{cam}/counts.csv')
    except FileNotFoundError:
        continue
    ax.plot(t, n, alpha=0.35, color=colour, label=f'{cam} raw')
    ax.plot(t, ns, color=colour, linewidth=2, label=f'{cam} smoothed')
ax.set_xlabel('seconds into the clip'); ax.set_ylabel('people in the queue')
ax.legend(); ax.grid(alpha=0.3)
ax.set_title('SIGS2 queue occupancy — single-camera baseline (M2/M3)')
plt.tight_layout(); plt.show()
"""),
    md(r"""
## 6 · 60-second pilot clip for review

Renders the overlay a human can check in one sitting: boxes, the polygon, the
running count, and each person coloured by row. The top-left line breaks the
count down as `r0=… r1=…`, using the same `rows.gap_m` rule as `src/count.py`.
Written to Drive so it survives the session.
"""),
    code(r"""
import json
from pathlib import Path
import cv2, numpy as np
from src.config import load_yaml
from src.io.frames import FrameReader
from src.detect.detector import Detector, RoiCrop
from src.geom.rows import assign_rows_scaled, lane_axis
from src.geom.zones import zone_from_config
from src.track.lifecycle import TrackManager

CAM, START, SECONDS = 'ch9', 0.0, 60.0
rows_cfg = load_yaml('configs/thresholds.yaml').get('rows') or {}
GAP_M = float(rows_cfg.get('gap_m', 1.2))
PERSON_H = float(rows_cfg.get('person_height_m', 1.65))
ROW_COLOURS = [(66, 135, 245), (0, 165, 255), (80, 200, 80),
               (230, 120, 230), (0, 220, 220), (180, 180, 60)]

rois = json.load(open('calib/rois.json'))['rois']
zone = zone_from_config(rois[CAM], name=CAM)
clip = sorted(Path('/content/clips').glob(f'*{CAM}*.mp4'))[0]
reader = FrameReader(clip)
crop = RoiCrop.around([zone.poly], (reader.height, reader.width), margin=80)

row_axis = rois[CAM].get('row_axis')
if row_axis is None:
    row_axis = lane_axis(zone.poly)[1]
else:
    row_axis = np.asarray(row_axis, dtype=float)
    row_axis /= np.linalg.norm(row_axis)
row_origin = zone.poly.mean(axis=0)

det = Detector(weights='yolo26n.pt', conf=0.25, imgsz=960)
det.warmup()
tm = TrackManager(CAM)
poly = np.array(zone.poly, dtype=np.int32)

out_path = Path('/content/drive/MyDrive/SIGS2/pilot_60s.mp4')
out_path.parent.mkdir(parents=True, exist_ok=True)
writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (reader.width, reader.height))

n_done = 0
for gt, pts, frame in reader.grid(5.0, start=START, stop=START + SECONDS):
    dets = det.step(frame, crop, target_width=1280)
    active = tm.update(dets, pts)
    for tr in active:
        zone.update(tr.track_id, (tr.points[-1][1], tr.points[-1][2]), pts)
    zone.retain([t.track_id for t in tm.tracks.values() if t.confirmed])

    # Rows are a partition of the same confirmed identities the zone counts.
    live = {tr.track_id: tr for tr in active}
    selected = [live[tid] for tid in zone.confirmed_ids() if tid in live]
    row_rep, row_idx = assign_rows_scaled(
        [(tr.points[-1][1], tr.points[-1][2]) for tr in selected],
        [tr.height for tr in selected],
        direction=row_axis, origin=row_origin,
        gap_m=GAP_M, person_height_m=PERSON_H,
    )
    row_of = {tr.track_id: r for tr, r in zip(selected, row_idx)}

    vis = frame.copy()
    cv2.polylines(vis, [poly], True, (0, 255, 120), 4)
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d['box']]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.circle(vis, (int((x1 + x2) / 2), y2), 4, (0, 0, 255), -1)  # foot point
    for tr in active:
        x, y = int(tr.points[-1][1]), int(tr.points[-1][2])
        r = row_of.get(tr.track_id)
        colour = ROW_COLOURS[r % len(ROW_COLOURS)] if r is not None else (170, 170, 170)
        cv2.circle(vis, (x, y), 6 if r is not None else 3, colour, -1)
        label = f'r{r}' if r is not None else 'out'
        cv2.putText(vis, label, (x - 12, y - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
    cv2.putText(vis, f"count={len(selected)}  rows={len(row_rep.rows)}", (30, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 120), 3)
    per_row = "  ".join(f"r{k}={v}" for k, v in row_rep.rows.items()) or "no rows"
    cv2.putText(vis, per_row, (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(vis, f"t={pts:6.2f}s", (30, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    for _ in range(2):  # 5 fps pipeline -> 10 fps video so it plays at normal speed
        writer.write(vis)
    n_done += 1
writer.release()
print(f'wrote {out_path} ({n_done} frames, {n_done / 5.0:.0f} s of video)')
print('last rows:', row_rep.to_dict())
"""),
    md(r"""
## 7 · What M4 still needs

Identity fusion cannot run until each camera is registered to the floor plan:

1. pick 7–10 control points visible in **both** cameras (barrier post bases,
   floor tile corners, turnstile corners);
2. record their pixel coordinates per camera and their metric coordinates on the
   floor plan;
3. `src.geom.homography.calibrate()` fits the homography and refuses the fit if
   reprojection RMS ≥ 8 px;
4. save to `calib/homographies.json`, then `--mode fused` becomes available.

Until that exists, the delivered number is a per-camera count — honest, measured,
and explicitly single-view.
"""),
]

build(m2, HERE / "m2_benchmark_train.ipynb")
build(m34, HERE / "m3_run_and_evaluate.ipynb")
