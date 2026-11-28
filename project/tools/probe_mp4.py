"""Report frame counts, timing and PTS gaps for MP4 clips.

Thin CLI over `src.io.mp4.read_timing` — the same code the pipeline uses, so the
numbers printed here and the timestamps used at runtime cannot drift apart.

    python tools/probe_mp4.py "B-9-10/*.mp4" "B-11-12/*.mp4"

Writes reports/container_probe.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from src.io.mp4 import read_timing  # noqa: E402


def summarise(path: Path) -> dict:
    t = read_timing(path)
    gaps = t.gaps()
    return {
        "file": path.name,
        "codec": t.fourcc,
        "size": f"{t.width}x{t.height}",
        "timescale": t.timescale,
        "samples": t.sample_count,
        "duration_s": round(t.duration, 3),
        "fps": round(t.fps, 3),
        "stts_entries": len(t.deltas_ticks),
        "irregular_deltas": len(gaps),
        "gaps": [
            {
                "after_sample": g["after_index"],
                "at_s": round(g["at_s"], 3),
                "delta_ms": round(g["gap_s"] * 1000, 1),
                "extra_ms": round(g["extra_s"] * 1000, 1),
            }
            for g in gaps
        ],
    }


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    paths: list[Path] = []
    for arg in argv:
        p = Path(arg)
        paths.extend(sorted(p.parent.glob(p.name)))
    if not paths:
        print("usage: probe_mp4.py <file-or-glob> [...]")
        return 2

    out = []
    for p in paths:
        try:
            out.append(summarise(p))
        except Exception as e:
            print(f"{p.name}: FAILED {type(e).__name__}: {e}")

    for r in out:
        note = f"  GAPS: {len(r['gaps'])}" if r["gaps"] else ""
        print(
            f"{r['file'][-46:]:46s} {r['codec']:6s} {r['size']:9s} "
            f"{r['samples']:6d} fr {r['duration_s']:8.3f} s {r['fps']:6.3f} fps{note}"
        )
        for g in r["gaps"]:
            print(
                f"    after sample {g['after_sample']:6d} ({g['at_s']:8.3f} s): "
                f"{g['delta_ms']:.1f} ms frame (+{g['extra_ms']:.1f} ms vs nominal)"
            )

    rep = ROOT / "reports"
    rep.mkdir(exist_ok=True)
    (rep / "container_probe.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\nwrote reports/container_probe.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
