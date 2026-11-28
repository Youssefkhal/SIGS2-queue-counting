# Per-row counts — implementation evidence

Date: 27 November 2026. Machine: i5-9500, no GPU, no torch/cv2. Everything
below was run here; nothing is a Colab result.

## What changed

| File | Change |
|---|---|
| `src/geom/rows.py` | Added `scaled_along()` and `assign_rows_scaled()`: rows in approximate metres using each person's box height as the local scale. `RowReport` now carries gap, units and method. |
| `src/track/lifecycle.py` | `Track` keeps recent box heights (`Track.height`, median of last five). |
| `src/count.py` | Per-frame row partition of the same confirmed identities the zone counts; `n_total` and `n_per_row` in `counts.csv` and `messages.jsonl`; per-camera series in `counts_<cam>.json`; `--row-gap` / `--person-height`. |
| `calib/rois.json` | Added `row_axis` per camera (ch9 `[0.0995, 0.995]`, ch11 `[0.3846, 0.9231]`). The polygon's principal axis is wrong for a wide queue polygon (ch9's PCA came out diagonal). |
| `configs/thresholds.yaml` | `rows.gap_m: 1.2`, `rows.person_height_m: 1.65`. |
| `colab/build_colab_notebooks.py` | M3 pilot overlay colours each person by row, prints `r0=… r1=…`, and prints the last row report. Regenerated `m3_run_and_evaluate.ipynb`. |
| `src/config.py` | Fallback YAML parser now strips unquoted inline `# comments`, matching PyYAML. This fixes the one pre-existing failing test. |
| `tests/` | 9 new tests (rows, height scaling, fallback, total preservation, track height). |

## Measured runs (stub detector, real ch9 HEVC clip)

Command shape:

```
python -m src.count --cams ch9 --fps 5 --max-seconds <n> \
    --detector stub --stub-script <script> --out <dir>
```

1. **Five people in two rows** (`out/stub_rows`, 4 s): `n_total=5`,
   `n_per_row={"0":3,"1":2}` from t=1 s onward. Rows split at the 1.2 m
   default gap.
2. **One person crosses rows** (`out/stub_rows_move`, 6 s): `n_total` stayed
   **4** at every published second while `n_per_row` went
   `{"0":3,"1":1}` → `{"0":2,"1":1,"2":1}` → `{"0":2,"1":2}`. The person was
   counted once throughout; only row membership changed.
3. **Gap override** (`--row-gap 10` on the five-person script): one row,
   `{"0":5}` — the config plumb works.

These are stub detections on real frames, not detector results. They exercise
decode → tracking → zone dwell → row partition → 1 Hz publication.

## Tests

`python -m unittest discover -s tests` → **40 tests, OK**.

The session started with 31 tests and one failure:
`test_minimal_yaml_matches_pyyaml` failed because `thresholds.yaml` has inline
comments (`conf: 0.25  # low on purpose…`) and the no-PyYAML fallback kept the
comment as part of the value. Fixed in `_strip_inline_comment()`.

## What is not verified

| Item | Why |
|---|---|
| Rows on real detections | no detector/GPU here |
| Overlay rendering | the pilot cell uses cv2 + ultralytics; the notebook passes the structural/syntax validator only |
| Floor-metre row gaps | `calib/homographies.json` does not exist; output is `row_units: "m_est"`, scaled per person by box height / 1.65 m |
| Row-count accuracy | needs the 21 hand counts and a real detector |

## Rule assessment

The 1.2 m clustering rule is a reasonable default, but it is a heuristic, not a
definition:

- In image space it cannot be exact; the per-person height scaling is a
  first-order correction, not a homography.
- A missed detection or someone stepping aside creates a gap and splits a row;
  a sparse row becomes several rows. The rule counts *occupancy gaps*, not
  physical rows.
- Row labels are positional and re-derived each frame; they shift when a row
  empties. Total people are stable; row identity is not.
- If the client's rows are marked by fixed belt posts, fixed row polygons would
  be more stable and auditable than free clustering.

The default should be validated against the 21 hand-count sheets before it is
presented as "the rows"; `rows.gap_m` is configurable for that comparison.
