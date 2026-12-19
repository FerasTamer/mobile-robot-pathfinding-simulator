"""Headless closed-loop simulation of a tracking controller on a reference path."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Protocol

from robot_sim.kinematics import (
    Pose,
    RobotParams,
    WheelSpeeds,
    integrate_pose,
    normalize_angle,
    saturate_wheel_speeds,
    twist_from_wheel_speeds,
    wheel_speeds_from_twist,
)
from robot_sim.tracking.metrics import TrackingMetrics, compute_metrics
from robot_sim.tracking.reference_path import ReferencePath

# A run is declared stalled when the commanded twist stays below these limits for this long.
STALL_SPEED = 1e-3  # m/s and rad/s
STALL_TIME = 1.0  # s


class TrackingController(Protocol):
    name: str

    @property
    def lyapunov(self) -> float | None: ...

    def command(self, pose: Pose, time: float) -> tuple[float, float]: ...


@dataclass(frozen=True)
class TrackingSimulationConfig:
    """Simulation settings.

    Attributes:
        time_step: Fixed integration / control period (s).
        max_time: The run stops after this simulated time (s).
        goal_tolerance: The goal counts as reached within this distance of the path end (m).
        actuator_time_constant: First-order lag of the wheel-speed loop (s); 0 = ideal motors.
        position_noise_std: Std. dev. of zero-mean Gaussian noise added to the x and y
            the controller sees (m); models localisation error. 0 = perfect pose.
        heading_noise_std: Std. dev. of the noise added to the measured heading (rad).
        seed: Seed of the noise generator, so noisy runs are reproducible.
    """

    time_step: float = 1.0 / 120.0
    max_time: float = 60.0
    goal_tolerance: float = 0.05
    actuator_time_constant: float = 0.0
    position_noise_std: float = 0.0
    heading_noise_std: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.time_step <= 0 or self.max_time <= 0 or self.goal_tolerance <= 0:
            raise ValueError("time_step, max_time and goal_tolerance must be positive")
        if min(self.actuator_time_constant, self.position_noise_std, self.heading_noise_std) < 0:
            raise ValueError("actuator lag and noise levels must be non-negative")


@dataclass
class TrackingResult:
    """Time series of one run (index 0 is the initial state) plus summary metrics."""

    controller: str
    time: list[float] = field(default_factory=list)
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    theta: list[float] = field(default_factory=list)
    cross_track: list[float] = field(default_factory=list)
    speed: list[float] = field(default_factory=list)
    omega: list[float] = field(default_factory=list)
    lyapunov: list[float] = field(default_factory=list)
    reached_goal: bool = False
    stalled: bool = False
    metrics: TrackingMetrics | None = None


def _apply_actuator_lag(actual: WheelSpeeds, command: WheelSpeeds, alpha: float) -> WheelSpeeds:
    """Exact discrete first-order lag: actual += alpha * (command - actual)."""
    return WheelSpeeds(
        left=actual.left + alpha * (command.left - actual.left),
        right=actual.right + alpha * (command.right - actual.right),
    )


def _is_idle(v: float, omega: float) -> bool:
    return abs(v) < STALL_SPEED and abs(omega) < STALL_SPEED


def _measure(pose: Pose, config: TrackingSimulationConfig, rng: random.Random) -> Pose:
    """Pose as seen by the controller: the true pose plus Gaussian localisation noise."""
    if config.position_noise_std == 0 and config.heading_noise_std == 0:
        return pose
    return Pose(
        x=pose.x + rng.gauss(0.0, config.position_noise_std),
        y=pose.y + rng.gauss(0.0, config.position_noise_std),
        theta=normalize_angle(pose.theta + rng.gauss(0.0, config.heading_noise_std)),
    )


def run_tracking(
    path: ReferencePath,
    controller: TrackingController,
    start_pose: Pose,
    robot: RobotParams | None = None,
    config: TrackingSimulationConfig | None = None,
) -> TrackingResult:
    """Simulate ``controller`` following ``path`` from ``start_pose``."""
    robot = robot or RobotParams()
    config = config or TrackingSimulationConfig()
    tau = config.actuator_time_constant
    alpha = 1.0 if tau == 0 else 1.0 - math.exp(-config.time_step / tau)
    end_x, end_y, _ = path.point_at(path.length)

    result = TrackingResult(controller=controller.name)
    pose, wheels, time = start_pose, WheelSpeeds(0.0, 0.0), 0.0
    projection = path.project(pose.x, pose.y, hint=0)  # progress starts at the path start

    def record() -> None:
        v, omega = twist_from_wheel_speeds(wheels, robot.wheelbase)
        result.time.append(time)
        result.x.append(pose.x)
        result.y.append(pose.y)
        result.theta.append(pose.theta)
        result.cross_track.append(projection.lateral_error)
        result.speed.append(v)
        result.omega.append(omega)

    record()
    rng = random.Random(config.seed)
    idle_time = 0.0
    steps = round(config.max_time / config.time_step)
    for step in range(1, steps + 1):
        v_cmd, omega_cmd = controller.command(_measure(pose, config, rng), time)
        idle_time = idle_time + config.time_step if _is_idle(v_cmd, omega_cmd) else 0.0
        if idle_time >= STALL_TIME:
            result.stalled = True  # the controller gave up before reaching the goal
            break
        if controller.lyapunov is not None:
            result.lyapunov.append(controller.lyapunov)
        command = saturate_wheel_speeds(
            wheel_speeds_from_twist(v_cmd, omega_cmd, robot.wheelbase), robot.max_wheel_speed
        )
        wheels = _apply_actuator_lag(wheels, command, alpha)
        pose = integrate_pose(pose, wheels, robot.wheelbase, config.time_step)
        time = step * config.time_step
        projection = path.project(pose.x, pose.y, hint=projection.segment)
        record()
        near_end = path.length - projection.s <= config.goal_tolerance
        if near_end and math.hypot(end_x - pose.x, end_y - pose.y) <= config.goal_tolerance:
            result.reached_goal = True
            break

    result.metrics = compute_metrics(
        result.time,
        result.cross_track,
        result.omega,
        result.reached_goal,
        math.hypot(end_x - pose.x, end_y - pose.y),
    )
    return result
