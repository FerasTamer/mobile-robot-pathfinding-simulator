"""Differential-drive kinematics for a planar mobile robot.

World frame convention (right-handed, as in most robotics textbooks):

* ``x`` points right, ``y`` points up, units are metres.
* ``theta`` is the heading, measured counter-clockwise from the +x axis, in radians.
* A positive angular velocity ``omega`` turns the robot counter-clockwise (to its left).

The model is purely kinematic: wheels roll without slipping and there are no
masses, forces, friction or motor dynamics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Below this angular velocity (rad/s) the arc integration is numerically
# ill-conditioned, so straight-line motion is used instead.
_STRAIGHT_LINE_OMEGA_EPS = 1e-9


@dataclass(frozen=True)
class Pose:
    """Planar robot pose in the world frame."""

    x: float
    y: float
    theta: float


@dataclass(frozen=True)
class WheelSpeeds:
    """Linear (rim) speeds of the left and right wheels in m/s."""

    left: float
    right: float


@dataclass(frozen=True)
class RobotParams:
    """Geometric and actuator limits of the differential-drive robot.

    Attributes:
        wheelbase: Distance ``L`` between the left and right wheel contact points (m).
        max_wheel_speed: Maximum absolute linear speed of a single wheel (m/s).
    """

    wheelbase: float = 0.30
    max_wheel_speed: float = 0.80

    def __post_init__(self) -> None:
        if self.wheelbase <= 0:
            raise ValueError("wheelbase must be positive")
        if self.max_wheel_speed <= 0:
            raise ValueError("max_wheel_speed must be positive")


def normalize_angle(angle: float) -> float:
    """Wrap an angle to the interval [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def wheel_speeds_from_twist(v: float, omega: float, wheelbase: float) -> WheelSpeeds:
    """Inverse kinematics: body twist (v, omega) -> wheel speeds.

    v_left  = v - omega * L / 2
    v_right = v + omega * L / 2
    """
    half_difference = omega * wheelbase / 2.0
    return WheelSpeeds(left=v - half_difference, right=v + half_difference)


def twist_from_wheel_speeds(wheels: WheelSpeeds, wheelbase: float) -> tuple[float, float]:
    """Forward kinematics: wheel speeds -> body twist (v, omega).

    v     = (v_right + v_left) / 2
    omega = (v_right - v_left) / L
    """
    v = (wheels.right + wheels.left) / 2.0
    omega = (wheels.right - wheels.left) / wheelbase
    return v, omega


def saturate_wheel_speeds(wheels: WheelSpeeds, max_speed: float) -> WheelSpeeds:
    """Scale both wheel speeds by the same factor so neither exceeds ``max_speed``.

    Scaling both wheels equally preserves the path curvature (omega / v), so the
    robot follows the same arc, only more slowly.
    """
    largest = max(abs(wheels.left), abs(wheels.right))
    if largest <= max_speed:
        return wheels
    scale = max_speed / largest
    return WheelSpeeds(left=wheels.left * scale, right=wheels.right * scale)


def integrate_pose(pose: Pose, wheels: WheelSpeeds, wheelbase: float, dt: float) -> Pose:
    """Advance the pose by ``dt`` seconds with constant wheel speeds.

    With constant wheel speeds the robot moves on a circular arc, so the update
    is solved exactly instead of with a forward-Euler step:

        x'     = x + (v / omega) * (sin(theta + omega*dt) - sin(theta))
        y'     = y - (v / omega) * (cos(theta + omega*dt) - cos(theta))
        theta' = theta + omega * dt

    When omega is (almost) zero this reduces to straight-line motion.
    """
    if dt < 0:
        raise ValueError("dt must be non-negative")

    v, omega = twist_from_wheel_speeds(wheels, wheelbase)
    theta_next = pose.theta + omega * dt

    if abs(omega) < _STRAIGHT_LINE_OMEGA_EPS:
        x_next = pose.x + v * math.cos(pose.theta) * dt
        y_next = pose.y + v * math.sin(pose.theta) * dt
    else:
        radius = v / omega
        x_next = pose.x + radius * (math.sin(theta_next) - math.sin(pose.theta))
        y_next = pose.y - radius * (math.cos(theta_next) - math.cos(pose.theta))

    return Pose(x=x_next, y=y_next, theta=normalize_angle(theta_next))
