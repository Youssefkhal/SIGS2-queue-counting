"""Score a run against hand counts (§7.2).

Reads the pipeline's per-second CSV and the annotation template, joins on the
21 timestamps, and reports the acceptance metrics: MAE, P90 error, bias,
stability, and the fusion gain when a fused column exists.

    python tools/evaluate.py --counts out/run/counts.csv --gt out/gt/counts_template.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return [r for r in csv.DictReader(fh)]


def _num(v):
    try:
        if v is None or str(v).strip() == "":
            return None
        return float(v)
    except ValueError:
        return None


def score(pred: list[float], truth: list[float]) -> dict:
    p = np.asarray(pred, dtype=float)
    t = np.asarray(truth, dtype=float)
    err = p - t
    return {
        "n": int(len(err)),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "p90": float(np.percentile(np.abs(err), 90)) if len(err) else 0.0,
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mean_truth": float(np.mean(t)) if len(t) else 0.0,
        "mae_pct": float(100 * np.mean(np.abs(err)) / np.mean(t)) if len(t) and np.mean(t) else None,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default="out/run/counts.csv")
    ap.add_argument("--gt", default="out/gt/counts_template.csv")
    ap.add_argument("--out", default="reports/evaluation.json")
    ap.add_argument("--md", default="reports/evaluation.md")
    ap.add_argument("--cameras", nargs="+", default=None)
    args = ap.parse_args(argv)

    counts = _read(ROOT / args.counts)
    gt = _read(ROOT / args.gt)
    by_t = {int(float(r["t"])): r for r in counts}

    cams = args.cameras or [
        c[2:] for c in gt[0].keys() if c.startswith("n_") and c != "n_adjudicated"
    ] if gt else []

    results: dict = {"per_camera": {}, "fused": None, "timestamps": []}
    for cam in cams:
        preds, truths, ts = [], [], []
        for row in gt:
            t = int(float(row["seconds"]))
            truth = _num(row.get(f"n_{cam}"))
            if truth is None or t not in by_t:
                continue
            p = _num(by_t[t].get(f"n_{cam}")) or _num(by_t[t].get("n"))
            if p is None:
                continue
            preds.append(p)
            truths.append(truth)
            ts.append(t)
        if preds:
            results["per_camera"][cam] = score(preds, truths)
            results["timestamps"] = ts

    # fused column, if the run produced one
    fp, ft = [], []
    for row in gt:
        t = int(float(row["seconds"]))
        truth = _num(row.get("adjudicated"))
        if truth is None or t not in by_t:
            continue
        p = _num(by_t[t].get("n_smoothed")) or _num(by_t[t].get("n"))
        if p is None:
            continue
        fp.append(p)
        ft.append(truth)
    if fp:
        results["fused"] = score(fp, ft)
        best_single = min(
            (v["mae"] for v in results["per_camera"].values()), default=None
        )
        if best_single is not None:
            results["fused"]["fusion_gain"] = best_single - results["fused"]["mae"]

    targets = {
        "mae": 3.0,
        "p90": 5.0,
        "abs_bias": 1.0,
        "stability": 1.5,
    }
    results["targets"] = targets

    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    lines = ["# Evaluation", ""]
    if not results["per_camera"] and results["fused"] is None:
        lines.append("No overlapping timestamps between the run and the ground truth.")
        lines.append("")
        lines.append("Fill `out/gt/counts_template.csv` first — without hand counts there is nothing to score.")
    for cam, s in results["per_camera"].items():
        lines.append(f"## {cam}")
        lines.append("")
        lines.append(f"- MAE {s['mae']:.2f} (target ≤ {targets['mae']})")
        lines.append(f"- bias {s['bias']:+.2f} (target |bias| ≤ {targets['abs_bias']})")
        lines.append(f"- P90 {s['p90']:.2f} (target ≤ {targets['p90']})")
        if s["mae_pct"] is not None:
            lines.append(f"- MAE {s['mae_pct']:.1f} % of mean count")
        lines.append(f"- n = {s['n']} timestamps")
        lines.append("")
    if results["fused"]:
        s = results["fused"]
        lines.append("## fused")
        lines.append("")
        lines.append(f"- MAE {s['mae']:.2f}, bias {s['bias']:+.2f}, P90 {s['p90']:.2f}")
        if "fusion_gain" in s:
            lines.append(f"- fusion gain over best single camera: {s['fusion_gain']:+.2f}")
        lines.append("")
    (ROOT / args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
