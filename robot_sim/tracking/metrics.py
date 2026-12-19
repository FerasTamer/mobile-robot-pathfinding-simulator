"""Performance metrics for path-tracking runs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

SETTLING_BAND = 0.05  # m: cross-track error considered "on the path"


@dataclass(frozen=True)
class TrackingMetrics:
    """Summary of one tracking run.

    Attributes:
        rms_cross_track: Root-mean-square cross-track error over the run (m).
        max_cross_track: Largest absolute cross-track error (m).
        settling_time: First time after which |cross-track error| stays inside
            :data:`SETTLING_BAND` for the rest of the run (s); ``inf`` if never.
        completion_time: Time to reach the goal (s); ``inf`` if it was not reached.
        final_position_error: Distance from the final pose to the path's end point (m).
        control_effort: Integral of omega^2 over the run (rad^2/s).
    """

    rms_cross_track: float
    max_cross_track: float
    settling_time: float
    completion_time: float
    final_position_error: float
    control_effort: float


def settling_time(time: Sequence[float], error: Sequence[float], band: float = SETTLING_BAND) -> float:
    """First time after which ``|error| <= band`` holds until the end of the series."""
    if len(time) != len(error):
        raise ValueError("time and error must have the same length")
    last_outside = None
    for i, e in enumerate(error):
        if abs(e) > band:
            last_outside = i
    if last_outside is None:
        return time[0] if time else 0.0
    if last_outside == len(error) - 1:
        return math.inf
    return time[last_outside + 1]


def compute_metrics(
    time: Sequence[float],
    cross_track: Sequence[float],
    omega: Sequence[float],
    reached_goal: bool,
    final_position_error: float,
) -> TrackingMetrics:
    if not time:
        raise ValueError("cannot compute metrics of an empty run")
    count = len(cross_track)
    rms = math.sqrt(sum(e * e for e in cross_track) / count)
    effort = sum(w * w * (t1 - t0) for w, t0, t1 in zip(omega[1:], time, time[1:], strict=False))
    return TrackingMetrics(
        rms_cross_track=rms,
        max_cross_track=max(abs(e) for e in cross_track),
        settling_time=settling_time(time, cross_track),
        completion_time=time[-1] if reached_goal else math.inf,
        final_position_error=final_position_error,
        control_effort=effort,
    )
