"""Unit tests for everything that does not need a GPU.

Run:  python -m unittest discover -s tests -v

The detector, tracker and fusion-on-real-video paths need the Colab runtime;
everything here runs on a bare Python with numpy.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fuse.associate import Tracklet, associate, duplicate_rate, hungarian  # noqa: E402
from src.fuse.conservation import ConservationCheck, crossings_for_track, side_of_line  # noqa: E402
from src.fuse.smooth import Smoother  # noqa: E402
from src.geom.homography import (  # noqa: E402
    apply_homography,
    estimate_homography,
    foot_points,
    reprojection_error,
)
from src.geom.zones import QueueZone, points_inside  # noqa: E402
from src.track.lifecycle import TrackManager  # noqa: E402


class TestConfigFallback(unittest.TestCase):
    def test_minimal_yaml_matches_pyyaml(self):
        import src.config as cfg

        path = ROOT / "configs" / "thresholds.yaml"
        real = cfg.load_yaml(path)
        saved = cfg._yaml
        try:
            cfg._yaml = None  # force the fallback parser
            mini = cfg.load_yaml(path)
        finally:
            cfg._yaml = saved
        self.assertEqual(real["detector"]["conf"], mini["detector"]["conf"])
        self.assertEqual(real["zone"]["band_m"], mini["zone"]["band_m"])
        self.assertEqual(real["output"]["smooth_window"], mini["output"]["smooth_window"])
        self.assertEqual(real["tracker"]["retire_after_s"], mini["tracker"]["retire_after_s"])
        self.assertEqual(real["detector"]["weights"], mini["detector"]["weights"])

    def test_inline_and_nested_lists(self):
        import src.config as cfg

        saved = cfg._yaml
        try:
            cfg._yaml = None
            data = cfg._mini_yaml("a: [1, 2, 3]\nb:\n  - 4\n  - 5\nc:\n  d: 1.5\n")
        finally:
            cfg._yaml = saved
        self.assertEqual(data["a"], [1, 2, 3])
        self.assertEqual(data["b"], [4, 5])
        self.assertAlmostEqual(data["c"]["d"], 1.5)

    def test_timebase_parses(self):
        from src.config import load_yaml

        tb = load_yaml(ROOT / "calib" / "timebase.yaml")
        self.assertEqual(tb["offset_s"]["ch10"], 1.0)
        self.assertEqual(tb["offset_s"]["ch9"], 0.0)
        self.assertEqual(tb["samples"]["ch10"], 14960)
        self.assertEqual(len(tb["gaps_s"]["ch10"]), 2)


class TestZones(unittest.TestCase):
    SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]

    def test_point_in_polygon(self):
        poly = np.asarray(self.SQUARE, dtype=float)
        got = points_inside(poly, np.array([[5, 5], [15, 5], [5, 15], [0.1, 9.9]]))
        self.assertEqual(list(got), [True, False, False, True])

    def test_dwell_before_counting(self):
        z = QueueZone("q", self.SQUARE, band=1.0, dwell_s=0.5)
        z.update(1, (5, 5), 0.0)
        self.assertEqual(z.count(), 0, "counts immediately — dwell rule broken")
        z.update(1, (5, 5), 0.4)
        self.assertEqual(z.count(), 0)
        z.update(1, (5, 5), 0.6)
        self.assertEqual(z.count(), 1)

    def test_hysteresis_holds_through_edge_wobble(self):
        z = QueueZone("q", self.SQUARE, band=1.0, dwell_s=0.5)
        for t in (0.0, 0.3, 0.6):
            z.update(1, (5, 5), t)
        self.assertEqual(z.count(), 1)
        # 0.5 units outside the edge: still inside the band, must stay counted
        z.update(1, (10.5, 5), 0.9)
        self.assertEqual(z.count(), 1, "flickered off at the polygon edge")
        # now well outside: leaves
        z.update(1, (13.0, 5), 1.2)
        self.assertEqual(z.count(), 0)

    def test_passer_by_never_confirms(self):
        z = QueueZone("q", self.SQUARE, band=1.0, dwell_s=0.5)
        z.update(9, (5, 5), 0.0)
        z.update(9, (12, 5), 0.3)  # straight back out
        self.assertEqual(z.count(), 0)


class TestHomography(unittest.TestCase):
    def test_recovers_known_projective_map(self):
        # a genuine projective transform, not just an affine one
        src = np.array([[0, 0], [100, 0], [100, 100], [0, 100], [50, 50]], dtype=float)
        H_true = np.array([[1.2, 0.15, 5.0], [-0.1, 0.9, 3.0], [0.0008, 0.0004, 1.0]])
        dst = apply_homography(H_true, src)
        H = estimate_homography(src[:4], dst[:4])
        err = reprojection_error(H, src, dst)
        self.assertLess(err["max_px"], 1e-6)

    def test_rejects_too_few_points(self):
        with self.assertRaises(ValueError):
            estimate_homography(np.zeros((3, 2)), np.zeros((3, 2)))

    def test_foot_point_is_bottom_centre(self):
        boxes = np.array([[10, 20, 30, 60], [0, 0, 4, 8]], dtype=float)
        fp = foot_points(boxes)
        np.testing.assert_allclose(fp, [[20, 60], [2, 8]])


class TestSmoother(unittest.TestCase):
    def test_median_and_dead_band(self):
        s = Smoother(window=5, dead_band=1.0)
        for v in (20, 21, 22):
            s.push(v)
        self.assertEqual(s.value, 21)
        # +0.4 does not move the published number
        s.push(21.4)
        self.assertEqual(s.value, 21)
        # a real step does
        s.push(26)
        self.assertGreaterEqual(s.value, 21)

    def test_first_value_publishes(self):
        s = Smoother()
        self.assertEqual(s.push(7), 7)


class TestHungarian(unittest.TestCase):
    def test_global_assignment_beats_greedy(self):
        # greedy row 0 -> col 0 (cost 1) then row 1 -> col 1 (cost 3) = 4.0
        # optimal is the cross assignment = 3.5
        cost = np.array([[1.0, 2.0], [1.5, 3.0]])
        rows, cols = hungarian(cost)
        got = sorted(zip(rows, cols))
        self.assertEqual(got, [(0, 1), (1, 0)])

    def test_rectangular(self):
        cost = np.array([[4.0, 1.0, 9.0], [2.0, 8.0, 3.0]])
        rows, cols = hungarian(cost)
        self.assertEqual(len(rows), 2)
        # optimal: row0 -> col1 (1.0), row1 -> col0 (2.0); the third column is unused
        self.assertEqual(sum(cost[r, c] for r, c in zip(rows, cols)), 3.0)
        self.assertIn((0, 1), list(zip(rows, cols)))
        self.assertIn((1, 0), list(zip(rows, cols)))


def _tracklet(cam, tid, t0, t1, x, y, step=1.0):
    pts = []
    t = t0
    while t <= t1 + 1e-9:
        pts.append((t, x, y))
        t += step
    return Tracklet(camera=cam, track_id=tid, t0=t0, t1=t1, points=pts)


class TestAssociation(unittest.TestCase):
    def test_same_person_in_two_views_becomes_one_identity(self):
        a = _tracklet("ch9", 1, 0, 10, 2.0, 3.0)
        b = _tracklet("ch11", 7, 0, 10, 2.3, 3.2)
        other = _tracklet("ch11", 8, 0, 10, 9.0, 9.0)
        ids = associate([a, b, other], gate_m=0.8, min_overlap_s=0.5)
        self.assertEqual(len(ids), 2)
        self.assertEqual(sorted(i.n_views for i in ids), [1, 2])
        stats = duplicate_rate([a, b, other], ids)
        self.assertEqual(stats["tracklets_absorbed"], 1)
        self.assertAlmostEqual(stats["duplicate_rate"], 1 / 3, places=6)

    def test_far_apart_tracklets_stay_separate(self):
        a = _tracklet("ch9", 1, 0, 10, 0.0, 0.0)
        b = _tracklet("ch11", 7, 0, 10, 3.0, 3.0)
        ids = associate([a, b], gate_m=0.8, min_overlap_s=0.5)
        self.assertEqual(len(ids), 2)

    def test_no_time_overlap_means_no_match(self):
        a = _tracklet("ch9", 1, 0, 4, 1.0, 1.0)
        b = _tracklet("ch11", 7, 20, 24, 1.0, 1.0)
        ids = associate([a, b], gate_m=0.8, min_overlap_s=0.5)
        self.assertEqual(len(ids), 2)


class TestConservation(unittest.TestCase):
    def test_side_of_line_sign(self):
        self.assertGreater(side_of_line((0, 1), (0, 0), (1, 0)), 0)
        self.assertLess(side_of_line((0, -1), (0, 0), (1, 0)), 0)

    def test_counts_one_crossing_per_path(self):
        path = [(0, 1, -1), (1, 2, -1), (2, 3, -1)]  # stays on the same side
        self.assertEqual(crossings_for_track(path, (0, 0), (1, 0)), [])
        crossing_path = [(0, 0, -1), (1, 0, 1)]
        got = crossings_for_track(crossing_path, (0, 0), (1, 0))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].direction, 1)

    def test_drift_is_flagged(self):
        c = ConservationCheck((0, 0), (1, 0), n0=10, t0=0)
        c.entries, c.exits = 5, 2
        for t in range(0, 61, 10):
            c.observe(t, 13 if t < 60 else 20)  # last sample jumps
        self.assertGreater(c.drift_per_min(), 2.0)
        self.assertIn(c.status(), ("warn", "fail"))


class TestTrackLifecycle(unittest.TestCase):
    def det(self, tid, x=100, y=200):
        return {"track_id": tid, "box": [x - 10, y - 50, x + 10, y], "conf": 0.9}

    def test_confirms_after_three_hits(self):
        tm = TrackManager("ch9")
        tm.update([self.det(1)], 0.0)
        tm.update([self.det(1)], 0.2)
        self.assertEqual(len(tm.active()), 0)
        tm.update([self.det(1)], 0.4)
        self.assertEqual(len(tm.active()), 1)

    def test_retires_on_time_not_frames(self):
        tm = TrackManager("ch9", retire_after_s=2.0)
        for t in (0.0, 0.2, 0.4):
            tm.update([self.det(1)], t)
        self.assertEqual(len(tm.tracks), 1)
        tm.update([], 2.2)  # 1.8 s since last seen: still alive
        self.assertEqual(len(tm.tracks), 1)
        tm.update([], 2.6)  # now beyond the buffer
        self.assertEqual(len(tm.tracks), 0)
        self.assertEqual(len(tm.retired), 1)

    def test_track_keeps_box_height_for_row_scale(self):
        tm = TrackManager("ch9")
        for i, h in enumerate((100, 110, 105, 120, 115)):
            tm.update([{"track_id": 1, "box": [0, 0, 10, h], "conf": 0.9}], i * 0.2)
        self.assertAlmostEqual(tm.tracks[1].height, 110.0)


class TestContainerTiming(unittest.TestCase):
    def setUp(self):
        clips = list((ROOT / "B-9-10").glob("*ch10*.mp4"))
        if not clips:
            self.skipTest("clips not present")
        self.ch10 = clips[0]

    def test_ch10_has_14960_samples_and_two_120ms_gaps(self):
        from src.io.mp4 import read_timing

        tm = read_timing(self.ch10)
        self.assertEqual(tm.sample_count, 14960)
        self.assertEqual(tm.width, 1920)
        self.assertAlmostEqual(tm.fps, 25.0, places=3)
        gaps = tm.gaps()
        self.assertEqual(len(gaps), 2)
        for g in gaps:
            self.assertAlmostEqual(g["extra_s"], 0.120, places=3)
        self.assertAlmostEqual(gaps[0]["at_s"], 595.40, places=2)

    def test_grid_is_uniform_at_5fps(self):
        from src.io.mp4 import read_timing

        tm = read_timing(self.ch10)
        grid = tm.grid(5.0)
        self.assertGreater(len(grid), 2900)
        ts = [g[0] for g in grid]
        deltas = np.diff(ts)
        np.testing.assert_allclose(deltas, 0.2, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
