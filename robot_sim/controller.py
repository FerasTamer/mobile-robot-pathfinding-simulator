"""Waypoint-following controller for a differential-drive robot.

The controller is a simple proportional "go-to-point" law:

* heading error   e_theta = wrap(atan2(dy, dx) - theta)          in [-pi, pi]
* angular command omega   = clamp(K_theta * e_theta, +/- omega_max)
* linear command  v       = v_max * max(0, cos(e_theta))

The ``cos`` term makes the robot slow down while it is badly aligned and turn
in place when the target is behind it. On the final waypoint the linear speed
is additionally limited by ``K_d * distance`` so the robot decelerates smoothly.

The commanded twist is converted to wheel speeds with the differential-drive
inverse kinematics and saturated to the wheel speed limit.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from robot_sim.kinematics import (
    Pose,
    RobotParams,
    WheelSpeeds,
    normalize_angle,
    saturate_wheel_speeds,
    wheel_speeds_from_twist,
)

Point = tuple[float, float]


@dataclass(frozen=True)
class ControllerConfig:
    """Tuning parameters for :class:`WaypointFollower`.

    Attributes:
        max_linear_speed: Upper bound on the commanded forward speed (m/s).
        max_angular_speed: Upper bound on the commanded turn rate (rad/s).
        heading_gain: Proportional gain K_theta on the heading error (1/s).
        distance_gain: Proportional gain K_d used to slow down at the goal (1/s).
        waypoint_tolerance: Distance at which an intermediate waypoint counts as reached (m).
        goal_tolerance: Distance at which the final waypoint counts as reached (m).
    """

    max_linear_speed: float = 0.6
    max_angular_speed: float = 2.5
    heading_gain: float = 4.0
    distance_gain: float = 1.5
    waypoint_tolerance: float = 0.08
    goal_tolerance: float = 0.03

    def __post_init__(self) -> None:
        for name in (
            "max_linear_speed",
            "max_angular_speed",
            "heading_gain",
            "distance_gain",
            "waypoint_tolerance",
            "goal_tolerance",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def go_to_point(pose: Pose, target: Point, config: ControllerConfig, is_final: bool) -> tuple[float, float]:
    """Return the twist (v, omega) that drives ``pose`` towards ``target``."""
    dx = target[0] - pose.x
    dy = target[1] - pose.y
    distance = math.hypot(dx, dy)
    heading_error = normalize_angle(math.atan2(dy, dx) - pose.theta)

    omega = _clamp(config.heading_gain * heading_error, config.max_angular_speed)
    v = config.max_linear_speed * max(0.0, math.cos(heading_error))
    if is_final:
        v = min(v, config.distance_gain * distance)
    return v, omega


class WaypointFollower:
    """Tracks an ordered list of waypoints and produces wheel-speed commands."""

    def __init__(
        self,
        waypoints: Sequence[Point],
        robot: RobotParams,
        config: ControllerConfig | None = None,
    ) -> None:
        if not waypoints:
            raise ValueError("WaypointFollower needs at least one waypoint")
        self._waypoints: tuple[Point, ...] = tuple((float(x), float(y)) for x, y in waypoints)
        self._robot = robot
        self._config = config or ControllerConfig()
        self._index = 0

    @property
    def waypoints(self) -> tuple[Point, ...]:
        return self._waypoints

    @property
    def index(self) -> int:
        """Index of the waypoint currently being tracked."""
        return self._index

    @property
    def is_finished(self) -> bool:
        return self._index >= len(self._waypoints)

    @property
    def current_target(self) -> Point | None:
        return None if self.is_finished else self._waypoints[self._index]

    def _tolerance_for(self, index: int) -> float:
        is_final = index == len(self._waypoints) - 1
        return self._config.goal_tolerance if is_final else self._config.waypoint_tolerance

    def _advance_reached_waypoints(self, pose: Pose) -> None:
        """Skip every waypoint whose tolerance circle already contains the robot."""
        while not self.is_finished:
            target_x, target_y = self._waypoints[self._index]
            distance = math.hypot(target_x - pose.x, target_y - pose.y)
            if distance > self._tolerance_for(self._index):
                return
            self._index += 1

    def compute_command(self, pose: Pose) -> WheelSpeeds:
        """Update the active waypoint and return saturated wheel-speed commands."""
        self._advance_reached_waypoints(pose)
        if self.is_finished:
            return WheelSpeeds(0.0, 0.0)

        is_final = self._index == len(self._waypoints) - 1
        v, omega = go_to_point(pose, self._waypoints[self._index], self._config, is_final)
        wheels = wheel_speeds_from_twist(v, omega, self._robot.wheelbase)
        return saturate_wheel_speeds(wheels, self._robot.max_wheel_speed)
