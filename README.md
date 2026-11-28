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

## Review

Read `REQUIREMENT_MATRIX.md` before using counts as results. Confirm the polygons, review manual counts, and validate camera reconciliation and timing. The original source clips and ROI stills are excluded. The requested preview MP4s and derived detections/counts are included.
