# Start here — SIGS2 submission candidate

## What this package contains

- `project/`: reproducible project source, configuration, calibration drafts, Colab notebooks, and runbook.
- `evidence/`: measured data and benchmark/run notes.
- `prototype_head_counts/`: the latest 10-minute, two-camera head-detection prototype outputs and its Colab notebook.
- `REQUIREMENT_MATRIX.md`: status of all ten requirements and the remaining evidence needed.

This is a **candidate handoff**. It follows the eight requirements in the supplied brief and uses two alternating views, Channels 9 and 11. The requested head-count preview videos are included. See the matrix for the exact limits: the previews demonstrate the prototype, while accuracy and cross-camera duplicate reconciliation remain unvalidated.

## Compute note

I ran the head-based video processing in Google Colab because my local computer does not have a GPU. The run used my free Colab GPU quota, so further GPU-heavy validation will have to wait until the quota resets or another GPU is available.

## Privacy and included data

The package includes the two requested preview MP4s, which show people in the station. It excludes the original source videos and ROI stills. It also includes count tables and detections. No face recognition is used in the prototype.

## Suggested order for review

1. Read `REQUIREMENT_MATRIX.md`.
2. Read `project/RUNBOOK.md` for the Colab workflow and human actions.
3. Inspect `prototype_head_counts/run_summary.json` and the evidence notes.
4. Do not present prototype counts as accurate until the queue polygons are confirmed, manual counts are reviewed, and the count evaluation and camera reconciliation are demonstrated.

## Running later

The main four-camera project notebooks are in `project/colab/`. The head-count prototype notebook is in `prototype_head_counts/`. The latter requires a GPU runtime and the selected videos to be available to Colab. The included Colab note explains why GPU reruns are currently blocked by the exhausted free quota.

## Local hand-count review on the source project

On the original local project, run `python tools/prepare_gt_review.py` and open `out/gt/review_local/annotation_review.html`. This creates a private review set from the local contact sheets; those identifiable images are deliberately not in this share ZIP.
