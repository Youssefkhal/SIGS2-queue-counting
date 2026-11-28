"""Generate colab/m1_setup_geometry.ipynb (M1: environment, time base, geometry).

Edit the CELLS lists below and re-run, do not hand-edit the .ipynb:

    python build_m1_notebook.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(True),
    }


CELLS = []

CELLS.append(md(r"""
# SIGS2 · M1 — environment, time base, geometry

Runs on a **T4 GPU** runtime. Takes ~10 minutes of clicking, ~5 of waiting.
Produces, in `MyDrive/SIGS2/`:

| Output | Purpose |
|---|---|
| `/content/clips/*.mp4` | working copies (never encode off Drive) |
| `calib/timebase.yaml` | per-camera wall-clock offset, verified against the OSD |
| `calib/rois.json` | queue polygons in **1920x1080 video** coordinates |
| `frames/`, `osd/`, `roi_preview/` | evidence images to review |

**Before running:** H.264 clips present in `MyDrive/SIGS2/playable` (or the
zips in `MyDrive/SIGS2/source`). `Runtime > Change runtime type > T4 GPU` first.

Order matters: run cells top to bottom, and **do not skip cell 8** — it is the
one that needs your eyes on the image.
"""))

CELLS.append(md(r"""
## 1 · What am I running on?

If `cuda True` and a `T4` is shown, continue. A CPU runtime still runs
everything here but M2 (the detector benchmark) will be meaningless.
"""))

CELLS.append(code(r"""
import sys, platform
print(sys.version)
print(platform.platform())
!nvidia-smi -L
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
"""))

CELLS.append(md(r"""
## 2 · Dependencies

`ultralytics` (YOLO26 detector) and `boxmot` (tracking, needed from M3 on).
~90 s. A pip dependency-resolver warning about `numpy`/`torch` versions is
normal on Colab; only stop if the import in the next cell fails.
"""))

CELLS.append(code(r"""
!pip install -q ultralytics boxmot 2>&1 | tail -5
import ultralytics, cv2, numpy
print("ultralytics", ultralytics.__version__, "| opencv", cv2.__version__, "| numpy", numpy.__version__)
"""))

CELLS.append(md(r"""
## 3 · Mount Drive and find the clips

Accepts either layout: `SIGS2/playable/*.mp4` (the H.264 copies, preferred)
or `SIGS2/source/*.mp4`. If you only uploaded the zips, unzip them once here.
"""))

CELLS.append(code(r"""
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import zipfile

ROOT = Path('/content/drive/MyDrive/SIGS2')
PLAY, SRC = ROOT / 'playable', ROOT / 'source'
ROOT.mkdir(parents=True, exist_ok=True)

for z in sorted(SRC.glob('*.zip')) if SRC.exists() else []:
    print('unzipping', z.name)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(SRC)

clips = sorted(list(PLAY.glob('*.mp4'))) or sorted(SRC.glob('*.mp4'))
print(f'ROOT exists={ROOT.exists()}  playable={PLAY.exists()}  source={SRC.exists()}')
for p in clips:
    print(f'  {p.name}  {p.stat().st_size / 1e6:8.1f} MB')
assert clips, 'No .mp4 found — upload the clips to MyDrive/SIGS2/playable first.'
"""))

CELLS.append(md(r"""
## 4 · Copy to `/content` and verify what they actually are

The handoff says HEVC 1920x1080 25 fps 10 min. Trust nothing: this prints the
real codec, size, fps and duration of each file and warns if a clip is HEVC
(the H.264 `Playable` copies are the ones you want here).
"""))

CELLS.append(code(r"""
import json, re, shutil, subprocess

CLIPS = Path('/content/clips'); CLIPS.mkdir(exist_ok=True)
CH = re.compile(r'ch(?:annel)?[_-]?(\d{1,2})')

def probe(path):
    out = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
         'stream=codec_name,width,height,r_frame_rate,nb_frames:format=duration',
         '-of', 'json', str(path)],
        capture_output=True, text=True).stdout
    d = json.loads(out)
    s = d['streams'][0]
    num, den = (s['r_frame_rate'].split('/') + ['1'])[:2]
    return dict(codec=s['codec_name'], w=s['width'], h=s['height'],
                fps=round(float(num) / float(den), 3),
                dur=round(float(d['format']['duration']), 2))

found = {}
for p in clips:
    m = CH.search(p.name)
    cam = f'ch{int(m.group(1))}' if m else p.stem
    dst = CLIPS / f'{cam}.mp4'
    if not dst.exists():
        shutil.copy2(p, dst)
    info = probe(dst)
    found[cam] = info
    flag = '  <-- HEVC! use the H.264 copy' if info['codec'] == 'hevc' else ''
    print(f"{cam}: {info['codec']:6s} {info['w']}x{info['h']} {info['fps']:g}fps "
          f"{info['dur']:7.2f}s{flag}")

print('\ncameras:', sorted(found))
require = {'ch9', 'ch10', 'ch11', 'ch12'}
missing = require - set(found)
print('MISSING:', missing if missing else 'none')
"""))

CELLS.append(md(r"""
## 5 · Extract review frames

Six timestamps spanning the ten minutes, per camera, as PNG at full 1080p.
These are the frames the ROI polygons must be drawn on — **not** the
1329x683 screenshots from `Camera_Assistance.docx`.
"""))

CELLS.append(code(r"""
import cv2

FRAMES = Path('/content/frames'); FRAMES.mkdir(exist_ok=True)
TIMES = [0, 60, 150, 300, 450, 590]

def grab(path, t):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None

for cam in sorted(found):
    for t in TIMES:
        fr = grab(CLIPS / f'{cam}.mp4', t)
        if fr is None:
            print(f'{cam} @ {t}s: read failed'); continue
        cv2.imwrite(str(FRAMES / f'{cam}_{t:04d}s.png'), fr)
    print(cam, 'done', fr.shape if fr is not None else '')

print(sorted(p.name for p in FRAMES.glob('*.png'))[:6], '...')
"""))

CELLS.append(md(r"""
## 6 · Verify the time base against the burned-in OSD clock

The handoff claims **ch10 is +1.00 s** and the other three share a start of
08:52:49.0, with two dropped 120 ms gaps in ch10 near 595 s. Verify rather than
trust: this crops the OSD region (top-right) at the same *seek* time for all
four cameras and stacks them into one image so you can read the four clocks.

Expected: ch9/ch11/ch12 identical, ch10 exactly one second ahead.
"""))

CELLS.append(code(r"""
import numpy as np
import cv2
import matplotlib.pyplot as plt

OSD = Path('/content/osd'); OSD.mkdir(exist_ok=True)
VERIFY_T = [60, 300, 590]          # avoid the two dropped-frame gaps near 600 s

def osd_crop(path, t, box=(1500, 0, 1920, 90)):
    fr = grab(path, t)
    if fr is None:
        return None
    x0, y0, x1, y1 = box
    c = fr[y0:y1, x0:x1]
    return cv2.resize(c, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)

cams = sorted(found)
fig, axes = plt.subplots(len(VERIFY_T), 1, figsize=(11, 1.05 * len(VERIFY_T) * len(cams)))
axes = np.atleast_1d(axes)
rows = []
for t in VERIFY_T:
    tiles = []
    for cam in cams:
        c = osd_crop(CLIPS / f'{cam}.mp4', t)
        if c is None:
            continue
        c = cv2.copyMakeBorder(c, 26, 4, 4, 4, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(c, f'{cam} @ +{t}s', (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 1, cv2.LINE_AA)
        tiles.append(c)
    if tiles:
        w = min(t.shape[1] for t in tiles)
        tiles = [t[:, :w] for t in tiles]
        rows.append(np.hstack(tiles))

if rows:
    w = min(r.shape[1] for r in rows)
    grid = np.vstack([r[:, :w] for r in rows])
    cv2.imwrite(str(OSD / 'osd_check.png'), grid)
    plt.figure(figsize=(14, 2.2 * len(VERIFY_T)))
    plt.imshow(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB)); plt.axis('off')
    plt.title('OSD clocks, same seek time, left to right: ' + ', '.join(cams))
    plt.tight_layout(); plt.show()
    print('saved', OSD / 'osd_check.png')
else:
    print('no OSD crops — check the box= argument against your frame layout')
"""))

CELLS.append(md(r"""
Read the image above. If ch10's clock is one second ahead of the others at
every timestamp, the handoff value stands and the next cell is already correct.
If not, edit `OFFSETS` with the seconds each camera is **ahead** of ch9.
"""))

CELLS.append(code(r"""
OFFSETS = {'ch9': 0.0, 'ch10': 1.0, 'ch11': 0.0, 'ch12': 0.0}

TB = ROOT / 'calib'; TB.mkdir(parents=True, exist_ok=True)
lines = ['# SIGS2 time base. offset_s = seconds this camera is AHEAD of ch9.',
         '# Verified against the burned-in OSD in osd/osd_check.png.',
         '# Never align by frame index: ch10 drops ~40 frames near 595.4 s and 596.5 s.',
         'reference: ch9',
         'offset_s:']
for cam in sorted(OFFSETS):
    lines.append(f'  {cam}: {OFFSETS[cam]:+.2f}')
lines += ['note: ch10 has two 120 ms PTS gaps near 595.4 s and 596.5 s; resample, do not reindex.']
(TB / 'timebase.yaml').write_text('\n'.join(lines) + '\n')
print((TB / 'timebase.yaml').read_text())
"""))

CELLS.append(md(r"""
## 7 · Look at a real video frame before drawing anything

The queue recedes: a person is ~40 px tall at the far end of ch12 and
120–150 px in the near field. The polygon below is where the *count* happens,
so it needs one point per change of direction along the blue line, on the
1080p frame.

The image gets a 100 px grid and labelled axes — read the coordinates of the
queue outline straight off it, in the zoomed panels underneath.
"""))

CELLS.append(code(r"""
def frame_with_grid(cam, t=300, step=100):
    fr = grab(CLIPS / f'{cam}.mp4', t)
    if fr is None:
        raise RuntimeError(f'no frame at {cam} {t}s')
    img = fr.copy()
    h, w = img.shape[:2]
    for x in range(0, w, step):
        cv2.line(img, (x, 0), (x, h), (0, 200, 255), 1)
        cv2.putText(img, str(x), (x + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w, y), (0, 200, 255), 1)
        cv2.putText(img, str(y), (3, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
    return img

GRID = Path('/content/grid'); GRID.mkdir(exist_ok=True)
for cam in ['ch9', 'ch11']:
    img = frame_with_grid(cam, 300)
    cv2.imwrite(str(GRID / f'{cam}_grid.png'), img)
    plt.figure(figsize=(15, 8.5))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); plt.axis('off')
    plt.title(f'{cam} @ +300 s — 1920x1080 with 100 px grid'); plt.tight_layout(); plt.show()
print('saved grid frames to', GRID)
"""))

CELLS.append(md(r"""
## 8 · Define the queue polygons — **needs your eyes**

Fill in one polygon per camera: 6–12 points, clockwise, in **1920x1080 video
coordinates** (the numbers on the grid image). Rules of thumb from the brief:

- enclose the whole lane the blue line wraps, including the receding far end;
- do **not** include neighbouring lanes or the walkway in front;
- uniformed officers standing inside the lane still fall inside the polygon —
  excluding staff is a separate rule (open question Q2), not a geometry one.

Start from the screenshot bounds as a *hint only* — they are in the 1329x683
screenshot frame and will not line up. Multiply by 1920/1329 ≈ 1.445 on x and
1080/683 ≈ 1.581 on y to get a rough first guess, then correct it against the
grid image.
"""))

CELLS.append(code(r"""
# Edit these. (x, y) in 1920x1080 video pixels. Clockwise.
# Seeded from the checked-in draft (calib/rois.json, status DRAFT pending Q1).
# Redrawn by the client on 1080p frames; ch10 and ch12 were added after the first pass.
POLYS = {
    'ch9':  [(589, 62), (751, 61), (890, 90), (633, 542), (312, 519), (359, 329)],
    'ch10': [(1069, 72), (1189, 154), (1501, 517), (1049, 535), (888, 303), (820, 102), (913, 77)],
    'ch11': [(1159, 90), (1394, 96), (1597, 197), (1875, 355), (1919, 440), (1919, 522),
             (1660, 562), (1558, 483), (1389, 334), (1243, 212), (1148, 135)],
    'ch12': [(1416, 80), (1536, 97), (1904, 286), (1919, 427), (1903, 561), (1777, 541), (1354, 132)],
}

ROIS = Path('/content/roi_preview'); ROIS.mkdir(exist_ok=True)
saved = {}

for cam, pts in POLYS.items():
    fr = grab(CLIPS / f'{cam}.mp4', 300)
    if fr is None:
        print(cam, 'no frame'); continue
    h, w = fr.shape[:2]
    poly = np.array(pts, dtype=np.int32)
    if poly.min() < 0 or poly[:, 0].max() >= w or poly[:, 1].max() >= h:
        print(f'{cam}: points outside {w}x{h} — fix POLYS'); continue
    if cv2.contourArea(poly) < 5000:
        print(f'{cam}: polygon area only {cv2.contourArea(poly):.0f} px — probably wrong'); continue

    vis = fr.copy()
    overlay = fr.copy()
    cv2.fillPoly(overlay, [poly], (255, 128, 0))
    vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)
    cv2.polylines(vis, [poly], True, (0, 140, 255), 3)
    for i, (x, y) in enumerate(pts):
        cv2.circle(vis, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(vis, str(i), (x + 7, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

    crop = vis[max(0, poly[:, 1].min() - 40):poly[:, 1].max() + 40,
               max(0, poly[:, 0].min() - 40):poly[:, 0].max() + 40]
    cv2.imwrite(str(ROIS / f'{cam}_roi.png'), vis)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    ax[0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); ax[0].set_title(f'{cam} — polygon in context'); ax[0].axis('off')
    ax[1].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)); ax[1].set_title(f'{cam} — ROI crop (the detector input)'); ax[1].axis('off')
    plt.tight_layout(); plt.show()
    saved[cam] = pts
    print(f'{cam}: {len(pts)} pts, area {cv2.contourArea(poly):.0f} px, bbox {poly[:,0].min()},{poly[:,1].min()} - {poly[:,0].max()},{poly[:,1].max()}')

(TB / 'rois.json').write_text(json.dumps({
    'frame': '1920x1080 video frame (NOT the 1329x683 screenshot)',
    'note': 'queue polygons drawn on 1080p frames at t=300 s',
    'rois': saved}, indent=2) + '\n')
print('\nwrote', TB / 'rois.json')
"""))

CELLS.append(md(r"""
## 9 · Check the ROI against other timestamps

A polygon that fits at +300 s may clip the queue at +0 s if the lane layout
shifted. Reuse the extracted frames and confirm the same polygon still holds.
"""))

CELLS.append(code(r"""
for cam in saved:
    tiles = []
    for t in TIMES:
        fr = grab(CLIPS / f'{cam}.mp4', t)
        if fr is None:
            continue
        v = fr.copy()
        cv2.polylines(v, [np.array(saved[cam], np.int32)], True, (0, 140, 255), 4)
        v = cv2.resize(v, (640, 360))
        cv2.putText(v, f'+{t}s', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
        tiles.append(v)
    if tiles:
        grid = np.hstack(tiles[:3])
        if len(tiles) > 3:
            grid = np.vstack([grid, np.hstack(tiles[3:6])])
        cv2.imwrite(str(ROIS / f'{cam}_roi_timeline.png'), grid)
        plt.figure(figsize=(15, 6)); plt.imshow(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB))
        plt.title(f'{cam} — same polygon across the ten minutes'); plt.axis('off'); plt.tight_layout(); plt.show()
    print(cam, 'timeline saved')
"""))

CELLS.append(md(r"""
## 10 · What M1 must have produced before M2 starts

- [ ] `calib/timebase.yaml` — offsets confirmed on `osd/osd_check.png`
- [ ] `calib/rois.json` — ch9 + ch11 polygons that look right at every timestamp
- [ ] `roi_preview/*.png` — the crop the detector will see (it must contain the
      whole lane and nothing of the neighbouring one)

**Stop here and look at the preview images.** A wrong polygon silently ruins
every count downstream, and no amount of tuning in M2 will reveal it.

Then M2: `pip install ultralytics`, benchmark YOLO26n/s and RT-DETR-L on ~200
frames from these ROIs — recall at ~40 px person height and T4 fps — and
produce the first ch9 count curve plus a 60 s pilot clip.
"""))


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

for i, c in enumerate(CELLS):
    c["id"] = f"m1-{i:02d}"
    if c["cell_type"] == "code":
        c["metadata"] = {"id": f"m1-{i:02d}"}
    nb["cells"].append(c)

out = HERE / "m1_setup_geometry.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, len(CELLS), "cells")
