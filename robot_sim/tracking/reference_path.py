"""Arc-length parameterised reference paths for path-tracking controllers.

A :class:`ReferencePath` is a densely, uniformly resampled polyline. For every
vertex it stores the arc length ``s``, the tangent heading and the signed
curvature (positive = turning left / counter-clockwise), so controllers can
query ``point_at(s)``, ``curvature_at(s)`` and project the robot onto the path.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass

from robot_sim.kinematics import normalize_angle

Point = tuple[float, float]

DEFAULT_RESOLUTION = 0.02  # metres between resampled vertices
# Arc length searched behind / ahead of the previous projection when a hint is given.
_SEARCH_BACK = 0.3
_SEARCH_AHEAD = 1.0
_UNIFORMITY_TOLERANCE = 1.5  # max / min segment length accepted by the constructor
_CURVATURE_WINDOW = 3  # vertices on each side used to estimate curvature


@dataclass(frozen=True)
class Projection:
    """Closest point on the path to a query point.

    Attributes:
        s: Arc length of the closest point (m).
        x, y: World coordinates of the closest point (m).
        heading: Path tangent heading at that point (rad).
        lateral_error: Signed distance from the path, positive when the query
            point lies to the LEFT of the path direction (m).
        segment: Index of the path segment containing the closest point; pass
            it back as ``hint`` on the next call for a local, monotone search.
    """

    s: float
    x: float
    y: float
    heading: float
    lateral_error: float
    segment: int


def _resample(points: Sequence[Point], resolution: float) -> list[Point]:
    """Resample a polyline at (almost) uniform arc-length spacing."""
    cleaned: list[Point] = [points[0]]
    for p in points[1:]:
        if math.dist(p, cleaned[-1]) > 1e-12:
            cleaned.append(p)
    if len(cleaned) < 2:
        raise ValueError("a path needs at least two distinct points")

    cumulative = [0.0]
    for a, b in zip(cleaned, cleaned[1:], strict=False):
        cumulative.append(cumulative[-1] + math.dist(a, b))
    total = cumulative[-1]
    count = max(2, math.ceil(total / resolution) + 1)

    resampled: list[Point] = []
    for i in range(count):
        s = total * i / (count - 1)
        k = min(bisect.bisect_right(cumulative, s) - 1, len(cleaned) - 2)
        span = cumulative[k + 1] - cumulative[k]
        u = 0.0 if span == 0 else (s - cumulative[k]) / span
        (ax, ay), (bx, by) = cleaned[k], cleaned[k + 1]
        resampled.append((ax + u * (bx - ax), ay + u * (by - ay)))
    return resampled


class ReferencePath:
    """Immutable, uniformly sampled planar path."""

    def __init__(self, points: Sequence[Point]) -> None:
        """Wrap already uniformly sampled points; use :meth:`from_polyline` for raw input."""
        self._points: tuple[Point, ...] = tuple(points)
        n = len(self._points)
        if n < 2:
            raise ValueError("a path needs at least two distinct points")
        steps = [math.dist(a, b) for a, b in zip(self._points, self._points[1:], strict=False)]
        if min(steps) <= 0 or max(steps) > _UNIFORMITY_TOLERANCE * min(steps):
            raise ValueError("points must be distinct and uniformly spaced; use ReferencePath.from_polyline")
        cumulative = [0.0]
        for step in steps:
            cumulative.append(cumulative[-1] + step)
        self._s: tuple[float, ...] = tuple(cumulative)
        self._segment_heading: tuple[float, ...] = tuple(
            math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(self._points, self._points[1:], strict=False)
        )
        self._curvature: tuple[float, ...] = tuple(self._estimate_curvature(i) for i in range(n))

    @classmethod
    def from_polyline(cls, points: Sequence[Point], resolution: float = DEFAULT_RESOLUTION) -> ReferencePath:
        if resolution <= 0:
            raise ValueError("resolution must be positive")
        if len(points) < 2:
            raise ValueError("a path needs at least two distinct points")
        return cls(_resample([(float(x), float(y)) for x, y in points], resolution))

    # ------------------------------------------------------------------ queries
    @property
    def length(self) -> float:
        return self._s[-1]

    @property
    def points(self) -> tuple[Point, ...]:
        return self._points

    def _segment_at(self, s: float) -> tuple[int, float]:
        """Segment index and interpolation fraction for a clamped arc length."""
        s = min(max(s, 0.0), self.length)
        k = min(bisect.bisect_right(self._s, s) - 1, len(self._points) - 2)
        span = self._s[k + 1] - self._s[k]
        return k, (0.0 if span == 0 else (s - self._s[k]) / span)

    def point_at(self, s: float) -> tuple[float, float, float]:
        """Return ``(x, y, heading)`` at arc length ``s`` (clamped to the path)."""
        k, u = self._segment_at(s)
        (ax, ay), (bx, by) = self._points[k], self._points[k + 1]
        return ax + u * (bx - ax), ay + u * (by - ay), self._segment_heading[k]

    def curvature_at(self, s: float) -> float:
        """Signed curvature (1/m) at arc length ``s``, linearly interpolated."""
        k, u = self._segment_at(s)
        return (1 - u) * self._curvature[k] + u * self._curvature[k + 1]

    def project(self, x: float, y: float, hint: int | None = None) -> Projection:
        """Closest point on the path to ``(x, y)``.

        Without ``hint`` the whole path is searched. With ``hint`` only a window
        of arc length around the previous segment is searched, which keeps the
        projection from jumping to another branch where the path crosses itself.
        """
        last_segment = len(self._points) - 2
        if hint is None:
            first, last = 0, last_segment
        else:
            step = self._s[1] - self._s[0]
            first = max(0, hint - math.ceil(_SEARCH_BACK / step))
            last = min(last_segment, hint + math.ceil(_SEARCH_AHEAD / step))

        best: tuple[float, int, float] | None = None
        for k in range(first, last + 1):
            (ax, ay), (bx, by) = self._points[k], self._points[k + 1]
            dx, dy = bx - ax, by - ay
            seg_sq = dx * dx + dy * dy
            u = 0.0 if seg_sq == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / seg_sq))
            dist_sq = (x - ax - u * dx) ** 2 + (y - ay - u * dy) ** 2
            if best is None or dist_sq < best[0]:
                best = (dist_sq, k, u)

        assert best is not None  # the window always contains at least one segment
        _, k, u = best
        (ax, ay), (bx, by) = self._points[k], self._points[k + 1]
        px, py = ax + u * (bx - ax), ay + u * (by - ay)
        heading = self._segment_heading[k]
        # Cross product of the tangent with (query - projection): positive on the left.
        lateral = math.cos(heading) * (y - py) - math.sin(heading) * (x - px)
        s = self._s[k] + u * (self._s[k + 1] - self._s[k])
        return Projection(s=s, x=px, y=py, heading=heading, lateral_error=lateral, segment=k)

    # ---------------------------------------------------------------- internals
    def _estimate_curvature(self, i: int) -> float:
        """Heading change over arc length across a small symmetric window."""
        last_segment = len(self._points) - 2
        lo = max(0, i - _CURVATURE_WINDOW)
        hi = min(last_segment, i + _CURVATURE_WINDOW - 1)
        if hi <= lo:
            return 0.0
        d_heading = normalize_angle(self._segment_heading[hi] - self._segment_heading[lo])
        d_s = 0.5 * (self._s[hi] + self._s[hi + 1]) - 0.5 * (self._s[lo] + self._s[lo + 1])
        return 0.0 if d_s == 0 else d_heading / d_s


# ---------------------------------------------------------------------- factories
def straight_path(length: float, heading: float = 0.0, start: Point = (0.0, 0.0)) -> ReferencePath:
    end = (start[0] + length * math.cos(heading), start[1] + length * math.sin(heading))
    return ReferencePath.from_polyline([start, end])


def circle_path(radius: float, center: Point = (0.0, 0.0), samples: int = 720) -> ReferencePath:
    """Full counter-clockwise circle starting at the bottom (heading +x)."""
    cx, cy = center
    points = [
        (cx + radius * math.sin(2 * math.pi * i / samples), cy - radius * math.cos(2 * math.pi * i / samples))
        for i in range(samples + 1)
    ]
    return ReferencePath.from_polyline(points)


def lane_change_path(length: float, offset: float, samples: int = 400) -> ReferencePath:
    """Straight -> smooth (cosine) lateral shift of ``offset`` -> straight, along +x."""
    third = length / 3
    points = []
    for i in range(samples + 1):
        x = length * i / samples
        u = min(max((x - third) / third, 0.0), 1.0)
        points.append((x, offset * (1 - math.cos(math.pi * u)) / 2))
    return ReferencePath.from_polyline(points)


def figure_eight_path(size: float, samples: int = 800) -> ReferencePath:
    """Lemniscate of Gerono scaled to half-width ``size``; it crosses itself at the origin."""
    points = [
        (size * math.sin(t), size * math.sin(t) * math.cos(t))
        for t in (2 * math.pi * i / samples for i in range(samples + 1))
    ]
    return ReferencePath.from_polyline(points)


def chaikin_smooth(points: Sequence[Point], iterations: int = 3) -> list[Point]:
    """Chaikin corner cutting; keeps the first and last point fixed."""
    result = [(float(x), float(y)) for x, y in points]
    for _ in range(iterations):
        if len(result) < 3:
            return result
        last = len(result) - 2
        refined = [result[0]]
        for idx, ((ax, ay), (bx, by)) in enumerate(zip(result, result[1:], strict=False)):
            if idx > 0:  # the 1/4 point of the first segment would hug the fixed start
                refined.append((0.75 * ax + 0.25 * bx, 0.75 * ay + 0.25 * by))
            if idx < last:  # the 3/4 point of the last segment would hug the fixed end
                refined.append((0.25 * ax + 0.75 * bx, 0.25 * ay + 0.75 * by))
        refined.append(result[-1])
        result = refined
    return result
