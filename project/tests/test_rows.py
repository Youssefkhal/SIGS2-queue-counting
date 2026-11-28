"""Tests for the row model: rows are clusters along the lane, not belt gaps."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.geom.rows import (  # noqa: E402
    RowModel,
    assign_rows_scaled,
    count_rows,
    count_rows_scaled,
    estimate_gap,
    lane_axis,
)


def line_of(n, start, step, y=0.0):
    return [(start + i * step, y) for i in range(n)]


class TestRowModel(unittest.TestCase):
    def test_three_rows_separated_by_gaps(self):
        pts = line_of(4, 0.0, 0.6) + line_of(5, 6.0, 0.6) + line_of(3, 12.0, 0.6)
        model = RowModel(origin=(0, 0), direction=(1, 0), gap=1.2)
        counts = model.counts(pts)
        self.assertEqual(list(counts.values()), [4, 5, 3])
        self.assertEqual(sum(counts.values()), 12)

    def test_dense_row_is_not_split(self):
        pts = line_of(10, 0.0, 0.55)
        model = RowModel(origin=(0, 0), direction=(1, 0), gap=1.2)
        self.assertEqual(len(model.counts(pts)), 1)

    def test_rows_are_ordered_along_the_lane(self):
        pts = [(5, 0), (0, 0), (12, 0)]
        model = RowModel(origin=(0, 0), direction=(1, 0), gap=1.2)
        idx = model.assign(pts)
        # the point at x=0 is row 0, x=5 row 1, x=12 row 2
        self.assertEqual(idx, [1, 0, 2])

    def test_axis_found_by_pca(self):
        pts = [(0, 0), (1, 0.1), (2, -0.1), (3, 0.0)]
        c, d = lane_axis(pts)
        self.assertGreater(abs(d[0]), 0.9)

    def test_estimates_gap_from_spacing(self):
        pts = line_of(8, 0.0, 0.6)
        gap = estimate_gap(pts)
        self.assertAlmostEqual(gap, 0.6 * 1.9, places=3)

    def test_empty_input(self):
        rep = count_rows([])
        self.assertEqual(rep.total, 0)
        self.assertEqual(rep.to_dict()["rows_detected"], 0)

    def test_single_row_of_five(self):
        rep = count_rows(line_of(5, 0.0, 0.6))
        self.assertEqual(rep.total, 5)
        self.assertEqual(len(rep.rows), 1)


class TestScaledRows(unittest.TestCase):
    """Image-space rows, using box height as the local metre scale."""

    def test_gap_is_metric_not_pixel(self):
        # 100 px per person-height of 1 m -> 1.2 m = 120 px. Row A spans 0..100,
        # row B starts 300 px later, so the empty gap is 200 px = 2 m.
        pts = [(0, 0), (50, 0), (100, 0), (400, 0), (450, 0)]
        heights = [100] * 5
        rep = count_rows_scaled(
            pts, heights, direction=(1, 0), gap_m=1.2, person_height_m=1.0
        )
        self.assertEqual(rep.total, 5)
        self.assertEqual(list(rep.rows.values()), [3, 2])
        self.assertEqual(sum(rep.rows.values()), rep.total)
        self.assertEqual(rep.units, "m_est")

    def test_gap_equal_to_threshold_splits(self):
        # exactly 1.2 m apart, per the stated "gaps >= 1.2 m" rule
        rep = count_rows_scaled(
            [(0, 0), (120, 0)],
            [100, 100],
            direction=(1, 0),
            gap_m=1.2,
            person_height_m=1.0,
        )
        self.assertEqual(list(rep.rows.values()), [1, 1])

    def test_height_normalisation_removes_perspective(self):
        # the far person is half as tall, so 240 px is the same 1.2 m as 120 px
        # for the near person; both must land on the same metric offset.
        rep = count_rows_scaled(
            [(0, 0), (240, 0)],
            [100, 200],
            direction=(1, 0),
            gap_m=1.2,
            person_height_m=1.0,
        )
        self.assertEqual(list(rep.rows.values()), [1, 1])
        self.assertAlmostEqual(rep.gap, 1.2)

    def test_falls_back_to_pixel_gap_without_heights(self):
        pts = [(0, 0), (60, 0), (120, 0), (300, 0)]
        rep = count_rows_scaled(pts, [0, 0, 0, 0], direction=(1, 0), gap_m=1.2)
        self.assertEqual(rep.total, 4)
        self.assertEqual(sum(rep.rows.values()), 4)
        self.assertEqual(rep.units, "px")
        self.assertEqual(rep.method, "pixel_fallback")

    def test_assignment_preserves_input_order(self):
        pts = [(400, 0), (0, 0), (450, 0), (50, 0)]
        rep, idx = assign_rows_scaled(
            pts, [100] * 4, direction=(1, 0), gap_m=1.2, person_height_m=1.0
        )
        # sorted positions: 0, 50 -> row 0; 400, 450 -> row 1
        self.assertEqual(idx, [1, 0, 1, 0])
        self.assertEqual(rep.rows, {0: 2, 1: 2})

    def test_empty_input(self):
        rep = count_rows_scaled([], [], direction=(1, 0))
        self.assertEqual(rep.total, 0)
        self.assertEqual(rep.to_dict()["n_total"], 0)
        self.assertEqual(rep.to_dict()["n_per_row"], {})

    def test_report_dict_carries_total_and_rows(self):
        rep = count_rows_scaled(
            [(0, 0), (60, 0), (300, 0)],
            [100] * 3,
            direction=(1, 0),
            gap_m=1.2,
            person_height_m=1.0,
        )
        d = rep.to_dict()
        self.assertEqual(d["n_total"], 3)
        self.assertEqual(d["n_per_row"], {0: 2, 1: 1})
        self.assertEqual(d["rows_detected"], 2)

    def test_moving_between_rows_keeps_the_total(self):
        # one of three people in the back row walks forward into the front row:
        # the partition changes, the number of people does not.
        before = [(0, 0), (50, 0), (100, 0), (400, 0)]
        after = [(0, 0), (50, 0), (400, 0), (450, 0)]
        kw = dict(direction=(1, 0), gap_m=1.2, person_height_m=1.0)
        a = count_rows_scaled(before, [100] * 4, **kw)
        b = count_rows_scaled(after, [100] * 4, **kw)
        self.assertEqual(a.total, 4)
        self.assertEqual(b.total, 4)
        self.assertEqual(sum(a.rows.values()), 4)
        self.assertEqual(sum(b.rows.values()), 4)
        self.assertNotEqual(a.rows, b.rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
