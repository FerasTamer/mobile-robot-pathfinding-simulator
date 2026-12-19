"""Path-tracking controllers for a differential-drive (unicycle) robot.

All controllers share one interface: ``command(pose, time) -> (v, omega)``.
The commanded twist is turned into wheel speeds (and saturated) by the caller.

* :class:`PurePursuitController` -- geometric path following: steer along the
  circular arc through a look-ahead point on the path.
* :class:`StanleyController` -- path following that corrects heading error plus
  ``atan(k e / v)`` of cross-track error. Stanley was designed for car-like
  robots (front axle); here it is adapted to a unicycle by commanding the yaw
  rate ``omega = kappa v + K_h * delta`` instead of a steering angle.
* :class:`KanayamaController` -- trajectory tracking of a virtual reference
  robot moving along the path (Kanayama et al., 1990). Its asymptotic stability
  follows from a Lyapunov function, which :attr:`KanayamaController.lyapunov`
  exposes so experiments can check it numerically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

from robot_sim.kinematics import Pose, normalize_angle
from robot_sim.tracking.reference_path import Projection, ReferencePath


def _require_positive(obj: object) -> None:
    for f in fields(obj):  # type: ignore[arg-type]
        if getattr(obj, f.name) <= 0:
            raise ValueError(f"{f.name} must be positive")


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


@dataclass(frozen=True)
class TrackingConfig:
    """Settings shared by every tracking controller.

    Attributes:
        reference_speed: Cruise speed along the path (m/s).
        max_angular_speed: Limit on the commanded yaw rate (rad/s).
        stop_gain: Near the end, speed is limited to ``stop_gain * remaining`` (1/s).
        min_final_speed: Lower bound on that limit so the goal is actually reached (m/s).
    """

    reference_speed: float = 0.4
    max_angular_speed: float = 4.0
    stop_gain: float = 1.2
    min_final_speed: float = 0.03

    def __post_init__(self) -> None:
        _require_positive(self)

    def speed_for_remaining(self, remaining: float) -> float:
        """Cruise speed, ramped down linearly over the last part of the path."""
        if remaining <= 0:
            return 0.0
        return min(self.reference_speed, max(self.min_final_speed, self.stop_gain * remaining))


@dataclass(frozen=True)
class PurePursuitGains:
    lookahead_time: float = 0.8  # look-ahead distance = lookahead_time * reference_speed (s)
    min_lookahead: float = 0.25  # m

    def __post_init__(self) -> None:
        _require_positive(self)


@dataclass(frozen=True)
class StanleyGains:
    cross_track_gain: float = 2.0  # k in atan(k e / v) (1/s)
    heading_gain: float = 3.0  # K_h converting the steering correction to yaw rate (1/s)
    softening_speed: float = 0.1  # added to v so the correction stays finite at low speed (m/s)

    def __post_init__(self) -> None:
        _require_positive(self)


@dataclass(frozen=True)
class KanayamaGains:
    k_x: float = 2.0  # along-track gain (1/s)
    k_y: float = 25.0  # cross-track gain (1/m^2)
    k_theta: float = 10.0  # heading gain (1/m); 2*sqrt(k_y) gives critical damping

    def __post_init__(self) -> None:
        _require_positive(self)


class _PathFollowerBase:
    """Tracks the robot's progress along the path with a local projection."""

    name = "base"

    def __init__(self, path: ReferencePath, config: TrackingConfig | None = None) -> None:
        self.path = path
        self.config = config or TrackingConfig()
        # Tracking starts at the beginning of the path. Starting the local search at
        # segment 0 (instead of a global search) matters for paths that pass through
        # their own start point, e.g. a figure eight or a closed loop.
        self._hint: int | None = 0
        self._progress_s = 0.0

    @property
    def lyapunov(self) -> float | None:
        """Value of the controller's Lyapunov function at the last command, if it has one."""
        return None

    @property
    def progress(self) -> float:
        """Arc length of the robot's projection at the last command (m)."""
        return self._progress_s

    def _progress(self, pose: Pose) -> Projection:
        projection = self.path.project(pose.x, pose.y, hint=self._hint)
        self._hint = projection.segment
        self._progress_s = projection.s
        return projection

    def _remaining(self, pose: Pose, projection: Projection) -> float:
        """Distance left to drive: arc length to the end, or the straight-line distance to the
        end point if larger, so a robot that reaches the end beside the path keeps moving."""
        end_x, end_y, _ = self.path.point_at(self.path.length)
        return max(self.path.length - projection.s, math.hypot(end_x - pose.x, end_y - pose.y))

    def command(self, pose: Pose, time: float) -> tuple[float, float]:
        raise NotImplementedError


class PurePursuitController(_PathFollowerBase):
    name = "Pure Pursuit"

    def __init__(
        self,
        path: ReferencePath,
        config: TrackingConfig | None = None,
        gains: PurePursuitGains | None = None,
    ) -> None:
        super().__init__(path, config)
        self.gains = gains or PurePursuitGains()

    def command(self, pose: Pose, time: float) -> tuple[float, float]:
        projection = self._progress(pose)
        v = self.config.speed_for_remaining(self._remaining(pose, projection))
        lookahead = max(self.gains.min_lookahead, self.gains.lookahead_time * self.config.reference_speed)
        tx, ty, _ = self.path.point_at(projection.s + lookahead)
        distance = math.hypot(tx - pose.x, ty - pose.y)
        if distance < 1e-9:
            return v, 0.0
        alpha = normalize_angle(math.atan2(ty - pose.y, tx - pose.x) - pose.theta)
        curvature = 2.0 * math.sin(alpha) / distance
        return v, _clamp(v * curvature, self.config.max_angular_speed)


class StanleyController(_PathFollowerBase):
    name = "Stanley"

    def __init__(
        self,
        path: ReferencePath,
        config: TrackingConfig | None = None,
        gains: StanleyGains | None = None,
    ) -> None:
        super().__init__(path, config)
        self.gains = gains or StanleyGains()

    def command(self, pose: Pose, time: float) -> tuple[float, float]:
        projection = self._progress(pose)
        v = self.config.speed_for_remaining(self._remaining(pose, projection))
        heading_error = normalize_angle(projection.heading - pose.theta)
        correction = math.atan2(
            -self.gains.cross_track_gain * projection.lateral_error, v + self.gains.softening_speed
        )
        delta = normalize_angle(heading_error + correction)
        feedforward = self.path.curvature_at(projection.s) * v
        omega = feedforward + self.gains.heading_gain * delta
        return v, _clamp(omega, self.config.max_angular_speed)


class KanayamaController(_PathFollowerBase):
    """Lyapunov-based trajectory tracking of a reference robot moving along the path.

    The reference advances with ``s_r' = v_r`` (cruise speed, ramped down at the
    end) and has yaw rate ``omega_r = kappa(s_r) v_r``. With the tracking error
    expressed in the robot frame,

        e_x =  cos(theta) (x_r - x) + sin(theta) (y_r - y)
        e_y = -sin(theta) (x_r - x) + cos(theta) (y_r - y)
        e_theta = theta_r - theta

    the control law is

        v     = v_r cos(e_theta) + k_x e_x
        omega = omega_r + v_r (k_y e_y + k_theta sin(e_theta))

    and V = (e_x^2 + e_y^2) / 2 + (1 - cos(e_theta)) / k_y satisfies
    dV/dt = -k_x e_x^2 - (v_r k_theta / k_y) sin^2(e_theta) <= 0.
    """

    name = "Kanayama (Lyapunov)"

    def __init__(
        self,
        path: ReferencePath,
        config: TrackingConfig | None = None,
        gains: KanayamaGains | None = None,
    ) -> None:
        super().__init__(path, config)
        self.gains = gains or KanayamaGains()
        self._reference_s = 0.0
        self._last_time: float | None = None
        self._lyapunov: float | None = None

    @property
    def lyapunov(self) -> float | None:
        return self._lyapunov

    @property
    def reference_s(self) -> float:
        return self._reference_s

    def _advance_reference(self, time: float) -> float:
        """Move the reference along the path to ``time``; return its current speed."""
        if self._last_time is not None and time > self._last_time:
            speed = self.config.speed_for_remaining(self.path.length - self._reference_s)
            self._reference_s = min(self.path.length, self._reference_s + speed * (time - self._last_time))
        self._last_time = time
        return self.config.speed_for_remaining(self.path.length - self._reference_s)

    def command(self, pose: Pose, time: float) -> tuple[float, float]:
        self._progress(pose)  # keep the shared progress estimate up to date
        v_r = self._advance_reference(time)
        x_r, y_r, theta_r = self.path.point_at(self._reference_s)
        omega_r = self.path.curvature_at(self._reference_s) * v_r

        dx, dy = x_r - pose.x, y_r - pose.y
        cos_t, sin_t = math.cos(pose.theta), math.sin(pose.theta)
        e_x = cos_t * dx + sin_t * dy
        e_y = -sin_t * dx + cos_t * dy
        e_theta = normalize_angle(theta_r - pose.theta)

        g = self.gains
        self._lyapunov = 0.5 * (e_x * e_x + e_y * e_y) + (1.0 - math.cos(e_theta)) / g.k_y
        v = v_r * math.cos(e_theta) + g.k_x * e_x
        omega = omega_r + v_r * (g.k_y * e_y + g.k_theta * math.sin(e_theta))
        return v, _clamp(omega, self.config.max_angular_speed)
