# Annotated videos — second run, client polygons, 5 fps

Run: Colab T4 (second account), 27 Nov 2026, YOLO26n zero-shot, `imgsz=960`,
`conf=0.25`, ByteTrack. Output 960 px wide, 5 fps, ~600 s per clip.
Polygons: client redraw (draft-4), clamped to 1920×1080.
Written to the second account's Drive: `MyDrive/SIGS2data/videos`.

| camera | frames | unique IDs | peak in queue | render |
|---|---|---|---|---|
| ch9 | 3000 | 459 | 19 | 1537 s |
| ch10 | 2992 | 142 | 6 | 836 s |
| ch11 | 3000 | 149 | 7 | 1075 s |
| ch12 | 3000 | 81 | 6 | 981 s |

Total render ≈ 74 min.

## Delivered files (MyDrive/SIGS2data/videos)

- `ch9_numbered.mp4` — 246.8 MB
- `ch10_numbered.mp4` — 794.7 MB
- `ch12_numbered.mp4` — 207.3 MB
- `summary.json` — the table above
- `yolo26n.pt` — weights

**`ch11_numbered.mp4` is missing.** The summary records ch11 as rendered
(3000 frames, 149 ids, 1075 s), but the file is not in the folder — the
DriveFS write/upload for that one did not land. Re-render just ch11 to fix.

## Why not 25 fps

The binding constraint is not the GPU, it is the **upload**: Colab writes the
mp4 straight to Drive at roughly 0.5–0.7 MB/s, so a 25 fps/1080p-class file
(~1.8 GB each) needs ~45 min per camera of pure upload — four cameras cannot
fit any free window. 20 fps was tried and abandoned for the same reason
(after 54 min ch9 had still not closed), then the run was restarted at 5 fps,
which fits. Measured render rate at 5 fps/960: 25.6 min for ch9 on the first
pass (cold), 14–18 min for the others.

## Caveats

- `unique_ids` counts ByteTrack ids, not distinct people — fragmentation on
  occlusion/re-entry inflates it badly (ch9: 459).
- The ch9 polygon is very wide (x 54–899, y 61–765) and includes floor and
  turnstile area outside the lane; its count (peak 19, vs 13 with the old
  polygon) is therefore inflated by passers-by.
- Staff inside the lane are counted (Q2 still open).
- No ground truth → no accuracy claim.
- ch10's file is 794.7 MB, about 4× the size of the other two at the same
  settings — unexplained; worth checking the file plays correctly before use.
