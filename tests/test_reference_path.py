import math

import pytest

from robot_sim.tracking.reference_path import (
    ReferencePath,
    chaikin_smooth,
    circle_path,
    figure_eight_path,
    lane_change_path,
    straight_path,
)


def test_rejects_fewer_than_two_distinct_points():
    with pytest.raises(ValueError):
        ReferencePath.from_polyline([(0.0, 0.0), (0.0, 0.0)])


def test_rejects_non_positive_resolution():
    with pytest.raises(ValueError):
        ReferencePath.from_polyline([(0.0, 0.0), (1.0, 0.0)], resolution=0.0)


def test_straight_path_length_heading_and_zero_curvature():
    path = straight_path(length=2.0, heading=math.pi / 2)
    assert path.length == pytest.approx(2.0)
    x, y, heading = path.point_at(1.0)
    assert (x, y) == pytest.approx((0.0, 1.0), abs=1e-9)
    assert heading == pytest.approx(math.pi / 2)
    assert path.curvature_at(1.0) == pytest.approx(0.0, abs=1e-9)


def test_point_at_clamps_outside_the_path():
    path = straight_path(length=1.0)
    assert path.point_at(-5.0)[:2] == pytest.approx((0.0, 0.0))
    assert path.point_at(5.0)[:2] == pytest.approx((1.0, 0.0))


def test_circle_length_and_curvature():
    radius = 1.5
    path = circle_path(radius=radius)
    assert path.length == pytest.approx(2 * math.pi * radius, rel=1e-3)
    # Counter-clockwise circle: positive curvature 1/R away from the seam.
    assert path.curvature_at(path.length / 3) == pytest.approx(1 / radius, rel=2e-2)


def test_projection_gives_signed_lateral_error_left_positive():
    path = straight_path(length=4.0)  # along +x
    left = path.project(1.0, 0.25)
    right = path.project(2.0, -0.4)
    assert left.s == pytest.approx(1.0)
    assert left.lateral_error == pytest.approx(0.25)
    assert right.lateral_error == pytest.approx(-0.4)
    assert left.heading == pytest.approx(0.0)


def test_projection_with_hint_does_not_jump_across_self_intersection():
    path = figure_eight_path(size=1.5)
    # Walk along the path; with the hint the projected arc length must never jump backwards.
    hint = None
    last_s = 0.0
    for i in range(1, 200):
        s = path.length * i / 200
        x, y, _ = path.point_at(s)
        proj = path.project(x, y, hint=hint)
        assert proj.s >= last_s - 1e-6
        last_s, hint = proj.s, proj.segment
    assert last_s == pytest.approx(path.length * 199 / 200, rel=1e-3)


def test_lane_change_ends_offset_by_requested_width():
    path = lane_change_path(length=6.0, offset=1.0)
    start = path.point_at(0.0)
    end = path.point_at(path.length)
    assert end[1] - start[1] == pytest.approx(1.0, abs=1e-6)
    assert end[2] == pytest.approx(0.0, abs=1e-3)  # straight again at the end


def test_chaikin_keeps_endpoints_and_cuts_corners():
    corner = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
    smooth = chaikin_smooth(corner, iterations=3)
    assert smooth[0] == (0.0, 0.0)
    assert smooth[-1] == (1.0, 1.0)
    assert (1.0, 0.0) not in smooth
    assert len(smooth) > len(corner)


def test_constructor_rejects_non_uniform_or_degenerate_samples():
    with pytest.raises(ValueError):
        ReferencePath([(0.0, 0.0)])
    with pytest.raises(ValueError):
        ReferencePath([(0.0, 0.0), (0.0, 0.0), (1.0, 0.0)])
    with pytest.raises(ValueError):
        ReferencePath([(0.0, 0.0), (0.1, 0.0), (1.0, 0.0)])  # use from_polyline instead
