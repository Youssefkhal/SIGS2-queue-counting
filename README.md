# Start here - SIGS2 submission candidate

## What this package contains

- `project/`: project source, configuration, calibration drafts, notebooks, and runbook.
- `evidence/`: measured data and benchmark/run notes.
- `prototype_head_counts/`: the 10-minute, two-camera head-detection prototype outputs and Colab notebook.
- `REQUIREMENT_MATRIX.md`: status of the seven requirements in the original brief.

This is a candidate handoff using the alternating Channels 9 and 11. The preview videos demonstrate a prototype; accuracy and cross-camera duplicate reconciliation remain unvalidated.

## Compute note

I ran the head-based video processing in Google Colab because my local computer does not have a GPU. The run used my free Colab GPU quota, so further GPU-heavy validation will have to wait until the quota resets or another GPU is available.

## Run the two-camera prototype in Colab

1. Open [the notebook in Colab](https://colab.research.google.com/github/Youssefkhal/SIGS2-queue-counting/blob/main/prototype_head_counts/Area_B_Queue_Counter.ipynb).
2. Select Runtime > Change runtime type > T4 GPU, then run the setup cells.
3. When prompted, upload `selected_views.zip` containing the two original MP4 clips. Their filenames inside the ZIP must include `_ch9_` and `_ch11_`, respectively. The original clips are not in this public repo; the preview videos are outputs and cannot be used as source input.
4. Run the remaining cells. The notebook downloads the pinned detector and writes counts, detections, and short previews. Download results before the Colab session expires.

## What real time means here

The recorded 10-minute replay processed at 1.352x real-time speed on a Colab T4, so the clip finished faster than its duration. This is not a live camera/RTSP service or a validated real-time latency guarantee: the maximum recorded processing latency was 1.027 s, p95 latency was not measured, and cross-view de-duplication is not implemented in this head-only prototype.

## Run with live camera video

Live camera input is **not supported by the current code**. The Colab notebook asks for a completed `selected_views.zip` of MP4 recordings, and `project/src/count.py` searches configured folders for MP4 files. There is no RTSP URL or webcam option, so do not try to pass a live URL to these commands.

To make a live run possible, the project first needs a streaming input path for both cameras, timestamp buffering and alignment, reconnect handling, and a service loop that publishes updated counts while frames arrive. Cross-camera duplicate reconciliation also needs to be completed before combining overlapping views. After that implementation is added, the live setup will require reachable camera stream URLs and a GPU host on the same network; keep RTSP credentials in environment secrets and out of GitHub. The real-time claim must then be verified with sustained live runs and p95 end-to-end latency measurements.

For now, collaborators can run the recorded-video replay in Colab using the steps above. The 1.352x replay speed shows that one measured T4 run processed those recordings faster than playback; it does not show that live streams can currently be connected or counted.

## Review

Read `REQUIREMENT_MATRIX.md` before using counts as results. Confirm the polygons, review manual counts, and validate camera reconciliation and timing. The original source clips and ROI stills are excluded. The requested preview MP4s and derived detections/counts are included.
