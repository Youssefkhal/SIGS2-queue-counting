# SIGS2 — multi-camera queue counting

Handoff notes for a fresh session. Read this first; it replaces re-deriving the context.

## The job

Count **how many people are standing in one specific airport queue** ("the blue line"), in **real time**, from **four fixed cameras that all look at the same queue**. The hard part is not detecting people — it is (a) counting only the people inside the queue, and (b) not counting the same person twice when two cameras see them.

## Ground truth about the material

- Videos: `B-9-10\` and `B-11-12\` — 4 clips, **HEVC/H.265**, 1920×1080, 25 fps, 10 min each, ~316 MB.
- Camera map: **ch9 = T2B-05, ch10 = T2B-06, ch11 = T2B-07, ch12 = T2B-08**. One hall, one queue, four viewpoints.
- Timing (measured): ch9/ch11/ch12 start 08:52:49.0; **ch10 is exactly +1.00 s**, no drift over the ten minutes. ch10 is missing 40 frames (two 120 ms PTS gaps near 595.4 s and 596.5 s). **Align by PTS and wall clock, never by frame index.**
- `Playable\` holds **H.264 copies of all four clips**, verified (codec, duration, full decode pass). Use them for review; the HEVC originals are the pipeline input. Windows cannot play H.265 without the paid codec pack — that is why the copies exist.
- **The blue line is not in the videos.** It is a pen annotation on three screenshots inside `Camera_Assistance.docx`. It has been detected and isolated: `blue_line\out\blue_1..3.jpg` (original | isolated pixels).
  - It is a closed loop around the queue lane: count only passengers inside it, ignore staff, passers-by and neighbouring lanes.
  - Bounding boxes in the **1329×683 screenshot** frame — ch9 (324,14)–(584,297), ch10 (600,0)–(881,332), ch11 (771,24)–(1260,410). The screenshot frame is **not** the 1920×1080 video frame: never copy these into the pipeline; redraw ROIs on the video frames.

## What already exists

| Path | What it is |
|---|---|
| `SIGS2_Queue_Counting_Plan_v1.1.docx` | The deliverable plan: 16 pages, requirements R1–R10, data audit, approach, camera experiment, evaluation protocol, Colab performance budget, 7 milestones (18 working days), deliverables, open questions, risks, appendices |
| `colab\transcode_hevc_to_h264.ipynb` | Tested Colab notebook: HEVC → H.264, verifies output, writes back to Drive |
| `Playable\` | 4 H.264 clips + `README.txt` with the recipe |
| `blue_line\` | Blue-line detector (`detect_blue.py`) + annotated results |
| `plan_build\` | Generator for the DOCX (`build_plan_docx.py`) and its figures — regenerate with the bundled Python, do not hand-edit the .docx |

## Decisions already made — do not relitigate

- **Compute host = a Google Colab GPU runtime (T4)**, not the user's laptop. The laptop is an i5-9500, 6 cores, 7.8 GB RAM, no GPU.
- **Detector candidate: YOLO26** (Ultralytics; NMS-free, ~30–40 % faster on CPU than YOLO11). But YOLO26 is only the *eyes*: it finds people in a frame. Counting = detection + tracking + ROI membership + cross-camera de-duplication on a shared floor plane. Do not present YOLO26 alone as a counter.
- **Licence:** Ultralytics is **AGPL-3.0** — decide at M0 whether that is acceptable. Apache-2.0 fallbacks: RT-DETR, RTMDet, YOLOX.
- **Default camera set: ch9 + ch11** (the brief's "every other camera" hint); four cameras is the redundancy configuration. Confirm with the C1–C5 comparison in plan §6, do not assume.
- Local H.264 conversions were made at CRF 22–23, 1080p25, `+faststart`, full→limited range conversion.

## Next steps — apply the plan on Colab's GPU

### Step 0 · Get the material into Colab
1. Upload `B-9-10.zip` + `B-11-12.zip` (or the four MP4s) to **`MyDrive/SIGS2/source`** (~1.2 GB).
2. Open `colab\transcode_hevc_to_h264.ipynb`, `Runtime ▸ Change runtime type ▸ T4 GPU`, `Run all`. It writes `MyDrive/SIGS2/playable`.
   - Shortcut: the H.264 files already exist locally in `Playable\`; upload those and the transcode step is unnecessary.

### Step 1 · M1 — environment, time base, geometry
- In Colab: `pip install ultralytics boxmot`; mount Drive; copy clips to `/content` (never encode or train off Drive directly).
- Build `calib/timebase.yaml` from the OSD clocks (expected: ch10 `+1.00 s`, the rest `0`), then verify against plan §5.2 before trusting it.
- Draw **ROI polygons on 1080p frames** for ch9 and ch11 (plan §5.6). Convert at least the source frames to PNG first so the polygons are drawn on the real video geometry, not the screenshots.

### Step 2 · M2 — detector benchmark + baseline
- Compare YOLO26n/s and RT-DETR-L on ~200 annotated frames: fps on the T4, and recall at ~40 px person height.
- Produce the first count curve for ch9, and a **60-second pilot clip** for the user to review.

### Step 3 · M3–M6 — per plan §9
Tracking and ROI dwell/hysteresis → smoothing → floor-plane homography → cross-camera association and fusion → conservation self-check → 1 Hz JSON output + dashboard → evaluation over 21 timestamps → report.

## Gotchas paid for already

- The queue recedes: at the far end of ch12 a person is **~40 px tall**, near field 120–150 px. Crop the ROI and upscale; do not feed full frames to a detector.
- Uniformed officers stand *inside* the lane and passengers walk past it. Counting rules (staff excluded?) are open question **Q2**.
- The OSD timestamp is burned into the top-right of every frame; mask it if it interferes.
- Colab sessions die (12 h cap, idle disconnect). Every stage must be resumable and write state to Drive.
- The local machine cannot do 4 cameras in real time; treat it as an editor/verifier, not as the compute host.

## Open questions still awaiting the user (block M3 sign-off)

**Q1** exact extent of the queue · **Q2** staff/children/groups counting rules · **Q3** occupancy vs throughput · **Q4** "real time" = 1 Hz, p95 < 1 s (proposed) · **Q5** production cameras / RTSP · **Q6** accuracy target (proposed MAE ≤ 3 people or ≤ 10 %) · **Q7** demo vs deployable service · **Q8** privacy/retention.

## Notes for the agent in this workspace

- The DSH file policy changes between sessions (read-only ↔ full access). Check before assuming a write will land.
- **There is no browser tool in the agent toolset here.** You cannot drive the user's browser or their Colab tab. Hand them a URL or a two-click instruction instead. The `browser-use` plugin packages exist in the DSH catalogue but are **not installed** in this profile.
- `ffmpeg` is not installed system-wide. Previous runs used `imageio-ffmpeg`'s static build fetched ad hoc and deleted afterwards; expect to re-fetch it.
- Do not re-do finished work: the plan, the four H.264 copies and the blue-line detection are done. Start at "Next steps".
