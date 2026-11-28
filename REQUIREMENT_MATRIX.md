# Requirement-to-evidence matrix

This matrix follows the seven requirements in the supplied brief. The implementation uses two views, Channels 9 and 11, as permitted by the brief; it does not claim that all four views are required. The selected pair is an alternating-channel pair.

| # | Requirement from the brief | Status | Evidence in this package | Remaining work for a supported claim |
|---|---|---|---|---|
| 1 | Count people in the queue, focusing only on the blue-outlined line. | **Prototype shown; boundary needs confirmation** | `prototype_head_counts/preview_ch9.mp4`, `preview_ch11.mp4`; ROI draft data and counts. | Confirm that the displayed polygons cover the intended blue-outlined line for both views and correct any boundary errors. The prototype detects heads and uses head-box centers for polygon membership. |
| 2 | Choose which of the four available camera views to use; initial review suggests every other camera may be clearer. | **Two views selected** | Channels 9 and 11 are used in the included preview videos and count outputs. | No all-four-camera run is required by the brief. Confirm this alternating pair is the desired view selection after reviewing the clips. |
| 3 | Use multiple views to count as accurately as possible. | **Prototype only; accuracy unverified** | `camera_counts.csv` and `fused_counts.csv` show the two-camera outputs; `run_summary.json` describes the processing. | Validate against manually reviewed counts and establish that the two-view result is more accurate than either single view. The current `disjoint_sum` is not identity-based duplicate correction. |
| 4 | Reconcile counts across cameras. | **Not demonstrated yet** | `alignment.json` and per-camera count CSVs; `fused_counts.csv` is a simple addition of views. | Add cross-view person matching or another justified reconciliation method, then verify that people visible in both cameras are not double-counted. |
| 5 | Account for people moving and output a corrected count in real time. | **Prototype runs at 1 Hz; real-time acceptance unverified** | `live_counts.csv`; `run_summary.json` reports processing for the ten-minute clips at 1.352× real time, with maximum recorded processing latency 1.027 s. | Validate count stability during movement and occlusion. Measure latency using the required operational definition; the current maximum exceeds one second, and p95 was not measured. |
| 6 | Use video from the selected multiple viewpoints and align the timestamps. | **Partial** | `alignment.json`, `project/calib/timebase.yaml`, and `evidence/m1_evidence.md`. | Verify alignment for Channels 9 and 11 with an independent residual measurement. Existing one-second OSD checks do not prove sub-frame alignment. |
| 7 | Investigate and test people-counting models available on GitHub. | **One model tested in the included head-count run** | `run_summary.json` records the CrowdHuman YOLO26n head checkpoint and pinned revision; `evidence/m2_benchmark_run.md` records earlier detector throughput measurements. | Compare suitable models on the selected views using reviewed counts; report accuracy and speed before recommending one. Earlier detector measurements used only 40 frames and are not an accuracy comparison. |

## Current submission contents

The two head-count preview videos are included because they are the requested visual demonstration. They show a prototype, not validated accuracy or completed cross-camera duplicate correction. The package also includes per-camera and fused CSV outputs, run metadata, code, and the source brief text.

## Compute note

I ran the head-based video processing in Google Colab because my local computer does not have a GPU. The run used my free Colab GPU quota, so further GPU-heavy validation will have to wait until the quota resets or another GPU is available.
